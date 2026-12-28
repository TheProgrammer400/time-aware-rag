"""How long one answer takes, from the question to the written sentence.

Run: uv run python -m timerag.evaluate.speed      (about 4 minutes, nothing else may use Ollama)
Dev questions only. The notices are read and embedded beforehand, as in a real system. Saved
replies to earlier questions are not used, because they would make the times look too good.

A small graphics card holds one model at a time, and switching takes seconds. So all searches
are timed first, then everything llama does. The cost of switching is measured on its own.
"""

import json
import random
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles

from timerag.answer.methods import System
from timerag.answer.write import write_answer
from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.compare import git
from timerag.evaluate.risk_coverage import save_table
from timerag.extract.llm import LLM
from timerag.generate.questions import Question
from timerag.models import read_csv
from timerag.resolve.date_rule import Result

QUESTIONS = 20
METHODS = ("M1", "M2", "M3", "Ours")


def main() -> None:
    config = load_config()
    system = System(config, "dev", config["llm"]["run_id"])
    questions = read_csv(folder(config, "generated") / "dev" / "questions.csv", Question)
    chosen = random.Random(config["generate"]["seed"]).sample(questions, QUESTIONS)
    system.embedder.embed_documents([notice.text for notice in system.notices])

    rows, searching = [], {}
    embedder, label = system.embedder, system.embedder.settings["question_label"]
    with tempfile.TemporaryDirectory() as empty:
        embedder.cache_folder = Path(empty) / "embeddings"  # starts with no saved questions
        start = time.perf_counter()
        embedder.embed_question("wake up")
        load_embedder = time.perf_counter() - start
        for q in chosen:
            for method in METHODS:
                system.hits = {key: hits for key, hits in system.hits.items() if key[1] != q.text}
                embedder.loaded.pop(label + q.text, None)
                shutil.rmtree(embedder.cache_folder)
                start = time.perf_counter()
                system.search(method, q.text, q.known_at)
                searching[method, q.question_id] = time.perf_counter() - start
        for q in chosen:  # keep both searches ready for the second half
            for method in METHODS:
                system.search(method, q.text, q.known_at)

        system.llm = LLM(config["llm"], Path(empty) / "wake up")
        start = time.perf_counter()
        write_answer("Is it on?", Result("answer", "yes", system.notices[0].doc_id),
                     system.notices, system.llm)  # fmt: skip
        load_llama = time.perf_counter() - start
        for method in METHODS:
            system.llm = LLM(config["llm"], Path(empty) / method)  # starts with no saved replies
            for q in chosen:
                start = time.perf_counter()
                result, _ = system.answer(method, q.text, q.valid_at, q.known_at, q.who)
                chosen_at = time.perf_counter()
                if result.status == "answer":
                    write_answer(q.text, result, system.notices, system.llm)
                end = time.perf_counter()
                search = searching[method, q.question_id]
                rows.append({"method": method, "question_id": q.question_id,
                             "status": result.status, "seconds_to_search": search,
                             "seconds_to_choose": search + chosen_at - start,
                             "seconds_in_all": search + end - start})  # fmt: skip
            print(f"{method} timed", flush=True)

    lines = [f"Seconds per answer, {QUESTIONS} dev questions, one at a time",
             f"{'':<8}{'choose: median':<18}{'95th pct':<12}{'in all: median':<18}95th pct"]
    for method in METHODS:
        cells = []
        for name in ("seconds_to_choose", "seconds_in_all"):
            times = [row[name] for row in rows if row["method"] == method]
            cells += [median(times), quantiles(times, n=20, method="inclusive")[-1]]
        widths = zip(cells, (18, 12, 18, 0), strict=True)
        lines.append(f"{method:<8}" + "".join(f"{cell:<{width}.2f}" for cell, width in widths))
    lines.append(f"Not included: starting the search model took {load_embedder:.1f} s and llama "
                 f"{load_llama:.1f} s. If both do not fit, every question pays this.")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_speed_dev"
    save_table(run_folder / "times.csv", rows)
    shutil.copy(CONFIG_FILE, run_folder)
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")


if __name__ == "__main__":
    main()

"""Runs one extractor over all clauses and saves its rows.

Run: uv run python -m timerag.extract.run regex
     uv run python -m timerag.extract.run llama
"""

import argparse
import json

from timerag.config import folder, load_config
from timerag.extract import llama_extractor, regex_extractor
from timerag.extract.llm import LLM
from timerag.ingest.split import is_commencement
from timerag.models import Amendment, Clause, Document, read_csv, write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("extractor", choices=["regex", "llama"])
    choice = parser.parse_args().extractor

    config = load_config()
    processed = folder(config, "processed")
    documents = read_csv(processed / "documents.csv", Document)
    published = {document.doc_id: document.published_on for document in documents}
    clauses = read_csv(processed / "clauses.csv", Clause)
    # A clause that only sets the start date is not an amendment, so neither extractor sees it.
    clauses = [clause for clause in clauses if not is_commencement(clause.text)]

    llm = LLM(config["llm"], processed / "llm_cache")
    run_id = regex_extractor.RUN_ID if choice == "regex" else config["llm"]["run_id"]
    rows, failures = [], []
    for number, clause in enumerate(clauses, start=1):
        day = published[clause.doc_id]
        if choice == "regex":
            rows += regex_extractor.extract(clause, day)
            continue
        print(f"[{number}/{len(clauses)}] {clause.clause_id}", flush=True)
        try:
            rows += llama_extractor.extract(clause, day, llm, run_id)
        except (ValueError, TimeoutError) as error:  # bad or cut-off reply, or no reply
            failures.append({"clause_id": clause.clause_id, "error": str(error)})

    output = processed / "extracted"
    write_csv(output / f"{run_id}.csv", Amendment, rows)
    (output / f"{run_id}.failures.json").write_text(json.dumps(failures, indent=1))
    print(f"{run_id}: {len(rows)} rows from {len(clauses)} clauses, {len(failures)} failed")


if __name__ == "__main__":
    main()

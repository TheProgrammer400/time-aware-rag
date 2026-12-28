"""Runs a reader over all generated notices and saves its rows and possible links.

Run: uv run python -m timerag.extract.read_notices regex
     uv run python -m timerag.extract.read_notices llama
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from timerag.config import folder, load_config
from timerag.extract.links import link_choices, named_target
from timerag.extract.llm import LLM
from timerag.extract.notices import (
    Notice,
    Reading,
    keep_copied,
    llm_reading,
    regex_reading,
    to_amendment,
)
from timerag.ingest.split import slug
from timerag.models import Amendment, Document, LinkChoice, read_csv, write_csv


def load_notices(config: dict, split: str) -> list[Notice]:
    """All notices of a split, oldest first. "da" means the real orders (ingest/orders.py)."""
    source = folder(config, "processed" if split == "da" else "generated") / split
    documents = read_csv(source / "documents.csv", Document)
    documents.sort(key=lambda document: (document.published_on, document.doc_id))
    return [
        Notice(
            doc_id=document.doc_id,
            number=document.number,
            provision=slug(document.title),
            published_on=document.published_on,
            text=(source / "notices" / document.filename).read_text(encoding="utf-8"),
        )
        for document in documents
    ]


def build_rows(
    notices: list[Notice], readings: dict[str, Reading], samples: dict[str, list[Reading]], run_id
) -> tuple[list[Amendment], list[LinkChoice]]:
    """`readings` may miss a notice whose reply failed. `samples` is empty for regex."""
    rows, links = [], []
    for notice in notices:
        reading = readings.get(notice.doc_id)
        if reading is None:
            continue
        # Only OLDER notices about the same rule that set a value can be acted on.
        same_rule = [
            old
            for old in notices
            if old.provision == notice.provision and old.published_on < notice.published_on
        ]
        earlier = [
            old
            for old in same_rule
            if old.doc_id in readings and readings[old.doc_id].kind == "sets"
        ]
        row = to_amendment(notice, reading, run_id, is_first=not same_rule)
        rows.append(row)

        target = named_target(notice, reading.earlier_notice, earlier)
        checks_agree = True
        if samples:
            votes = [
                named_target(notice, s.earlier_notice, earlier) for s in samples[notice.doc_id]
            ]
            regex = named_target(notice, regex_reading(notice).earlier_notice, earlier)
            checks_agree = votes.count(target) >= 4 and regex == target
        links += link_choices(
            notice, reading.earlier_notice, row.relation, earlier, run_id, checks_agree
        )
    return rows, links


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reader", choices=["regex", "llama"])
    parser.add_argument("--split", choices=["dev", "test", "da"], default="dev")
    parser.add_argument("--limit", type=int, help="only the first N notices, for a quick try")
    arguments = parser.parse_args()

    config = load_config()
    settings = config["llm"]
    notices = load_notices(config, arguments.split)[: arguments.limit]
    readings, samples, failures, invented = {}, {}, [], 0

    if arguments.reader == "regex":
        run_id = "regex"
        readings = {notice.doc_id: regex_reading(notice) for notice in notices}
    else:
        run_id = settings["run_id"]
        llm = LLM(settings, folder(config, "processed") / "llm_cache")

        def ask(job):
            notice, options = job
            try:
                return llm_reading(notice, llm, **options)
            except (ValueError, TimeoutError) as error:
                return str(error)

        extra = [
            {"temperature": settings["sample_temperature"], "seed": seed}
            for seed in range(1, settings["samples"] + 1)
        ]
        jobs = [(notice, options) for notice in notices for options in [{}, *extra]]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for number, ((notice, options), reply) in enumerate(
                zip(jobs, pool.map(ask, jobs), strict=True), start=1
            ):
                if number % 60 == 0:
                    print(f"{number}/{len(jobs)} replies", flush=True)
                if isinstance(reply, str):
                    failures.append({"doc_id": notice.doc_id, "options": options, "error": reply})
                    continue
                reply, count = keep_copied(reply, notice.text)
                if options:
                    samples.setdefault(notice.doc_id, []).append(reply)
                else:
                    invented += count
                    readings[notice.doc_id] = reply
        for notice in notices:
            samples.setdefault(notice.doc_id, [])

    rows, links = build_rows(notices, readings, samples, run_id)
    output = folder(config, "processed") / "notices" / arguments.split
    write_csv(output / f"{run_id}_amendments.csv", Amendment, rows)
    write_csv(output / f"{run_id}_links.csv", LinkChoice, links)
    notes = {"failed_replies": failures, "invented_phrases_removed": invented}
    (output / f"{run_id}_notes.json").write_text(json.dumps(notes, indent=1))
    print(f"{run_id}: {len(rows)} of {len(notices)} notices read, {len(failures)} failed replies, "
          f"{invented} invented phrases removed")  # fmt: skip


if __name__ == "__main__":
    main()

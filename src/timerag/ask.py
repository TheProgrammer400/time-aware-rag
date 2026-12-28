"""Answers one question from start to finish.

Run: uv run python -m timerag.ask "Going by the notices published up to 3 June 2022, what was
     the travel allowance at Harbour Transport Office for trainees on 21 September 2021?"
"""

import argparse
from datetime import date
from urllib.error import URLError

from timerag.answer.methods import System
from timerag.answer.question import read_question
from timerag.answer.write import write_answer
from timerag.config import load_config


def run(system: System, question: str, method: str) -> None:
    try:
        asked = read_question(question, system.llm, date.today())
    except ValueError as error:
        raise SystemExit(f"I could not read the question: {error}") from error
    print(f"Day asked about: {asked.valid_at}   Using notices up to: {asked.known_at}   "
          f"For: {asked.who}\n")  # fmt: skip
    result, confidence = system.answer(method, question, asked.valid_at, asked.known_at, asked.who)
    print(write_answer(question, result, system.notices, system.llm))
    if confidence is not None:
        meaning = {"M3": "Chance that every link behind this is right",
                   "Ours": "Chance of the histories behind the likeliest answer"}  # fmt: skip
        print(f"{meaning[method]}: {confidence:.0%}")


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--method", choices=["M1", "M2", "M3", "Ours"], default="M3")
    parser.add_argument("--reader", choices=["regex", config["llm"]["run_id"]],
                        default=config["llm"]["run_id"])  # fmt: skip
    arguments = parser.parse_args()

    try:
        run(System(config, "dev", arguments.reader), arguments.question, arguments.method)
    except (TimeoutError, URLError) as error:
        raise SystemExit("Ollama did not answer in time. Is it running, or busy?") from error


if __name__ == "__main__":
    main()

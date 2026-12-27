"""Puts the chosen rule into a sentence. llama words it, Python checks it and adds the source."""

import json
import re

from pydantic import BaseModel

from timerag.extract.llm import LLM
from timerag.extract.notices import Notice
from timerag.resolve.date_rule import Result


class Sentence(BaseModel):
    sentence: str


PROMPT = """Write one short, simple sentence that answers the question with the given answer.
Do not change the answer and do not add any other fact.

Question: {question}
Answer: {value}

Reply with JSON that fits this schema:
{schema}"""


def _says_only(sentence: str, value: str, question: str) -> bool:
    """The value must be there, and every number must come from the value or the question."""
    pattern = rf"(?<!\w){re.escape(value.lower())}(?!\w)"
    known = set(re.findall(r"\d+", f"{value} {question}"))
    return bool(re.search(pattern, sentence.lower())) and (
        set(re.findall(r"\d+", sentence)) <= known
    )


def write_answer(question: str, result: Result, notices: list[Notice], llm: LLM | None) -> str:
    if result.status == "not_sure":
        return f"Not sure: {result.reason}."
    if result.status == "no_rule":
        return f"No rule applied: {result.reason}."
    value = result.value or ""
    schema = json.dumps(Sentence.model_json_schema())
    try:
        prompt = PROMPT.format(question=question, value=value, schema=schema)
        sentence = llm.ask(prompt, Sentence).sentence
    except ValueError:  # a reply that does not fit the schema
        sentence = ""
    if not _says_only(sentence, value, question):
        sentence = f"The answer is: {value}."
    source = next(notice for notice in notices if notice.doc_id == result.amendment_id)
    day = source.published_on
    return (
        f"{sentence}\nSource: Notice No. {source.number} dated {day.day} {day:%B %Y} "
        f"({source.doc_id})"
    )

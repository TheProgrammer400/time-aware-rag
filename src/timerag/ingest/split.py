"""Reads amending PDFs and splits each one into its smallest numbered instructions.

Run: uv run python -m timerag.ingest.split
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from timerag.config import folder, load_config
from timerag.extract.dates import find_dates
from timerag.ingest.quotes import QuoteTracker, clean, hide_quotes
from timerag.models import Clause, Document, write_csv

DOC_NUMBER = re.compile(
    r"\bNo\.?\s*(\d+)\s*/\s*(\d{4})\s*[-–—]\s*([A-Za-z]+(?: [A-Za-z]+)?(?: ?\(Rate\))?)", re.I
)
KINDS = ["corrigendum", "notification", "circular", "order", "act"]
FOOTER = re.compile(r"^\[?\s*F\.?\s*No|^Note\s*:-?\s*The principal", re.I)
OPERATION = re.compile(r"\b(insert|substitut|omit|delet|add|read|rescind|supersed|exempt)", re.I)
COMMENCEMENT = re.compile(r"\bcomes?\s+into\s+(force|effect)\b", re.I)

ROMAN = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx".split()
LETTERS = list("abcdefghijklmnopqrstuvwxyz")
# Every numbering style. A label continues a list only if it is the next item in its style.
STYLES = [
    [str(n) for n in range(1, 100)],
    ROMAN,
    [r.upper() for r in ROMAN],
    LETTERS,
    [x.upper() for x in LETTERS],
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def number_id(match: re.Match) -> str:
    """No. 07/2023 – Central Tax -> 7-2023-central-tax"""
    return slug(f"{int(match[1])} {match[2]} {match[3]}")


@dataclass
class Node:
    """One numbered item and the items nested under it."""

    label: str
    page: int
    style: list[str] = field(default_factory=list)  # numbering style of this item
    position: int = 0  # place in that style
    lines: list[str] = field(default_factory=list)
    children: list["Node"] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _find_level(path: list[Node], mark: str) -> tuple[int, list[str], int] | None:
    """Decide where "(mark)" belongs. Returns (depth, style, position) or None."""
    for depth in range(len(path) - 1, 0, -1):  # next item of an open list, deepest first
        node = path[depth]
        following = node.position + 1
        if following < len(node.style) and node.style[following] == mark:
            return depth, node.style, following
    for style in STYLES:  # otherwise it must start a new list
        if style[0] == mark:
            return len(path), style, 0
    return None


def _build_tree(lines: list[tuple[int, str]]) -> list[Node]:
    tops: list[Node] = []
    path: list[Node] = []  # open items, from the top clause down to the deepest
    quotes = QuoteTracker()
    for page, line in lines:
        top = re.match(r"(\d+)\. ?(?=\D)", line)
        if top:
            is_next = int(top[1]) == (int(tops[-1].label) + 1 if tops else 1)
            # A missing closing quote must not swallow the rest of the document.
            if is_next and re.match(r"\d+\. ?In the ", line):
                quotes = QuoteTracker()
            if is_next and not quotes.inside:
                path = [Node(top[1], page)]
                tops.append(path[0])
        if not tops:  # the first paragraph has no number: call it clause 1
            path = [Node("1", page)]
            tops.append(path[0])

        mark = re.match(r"\(([A-Za-z]{1,5}|\d{1,2})\)", line)
        level = _find_level(path, mark[1]) if mark and not quotes.inside else None
        if level:
            depth, style, position = level
            parent = path[depth - 1]
            node = Node(f"{parent.label}({mark[1]})", page, style, position)
            parent.children.append(node)
            path = [*path[:depth], node]

        path[-1].lines.append(line)
        quotes.feed_line(line)
    return tops


def _merge_incomplete_lists(node: Node) -> None:
    """If some items have no instruction word, the list is one instruction: join it."""
    for child in node.children:
        _merge_incomplete_lists(child)
    has_grandchildren = any(child.children for child in node.children)
    if node.children and not has_grandchildren:
        if not all(OPERATION.search(hide_quotes(child.text)) for child in node.children):
            for child in node.children:
                node.lines += child.lines
            node.children = []


def _leaves(node: Node, parents: tuple[str, ...] = ()) -> list[tuple[Node, str]]:
    """The deepest items, each with the opening text of its parents."""
    if not node.children:
        return [(node, "\n".join(parents))]
    return [leaf for child in node.children for leaf in _leaves(child, (*parents, node.text))]


def is_commencement(text: str) -> bool:
    outside = hide_quotes(text)
    return bool(COMMENCEMENT.search(outside)) and not OPERATION.search(outside)


def split_lines(doc_id: str, lines: list[tuple[int, str]]) -> list[Clause]:
    """Split cleaned (page, line) pairs into clauses."""
    # The header ends at the line carrying the document's date.
    start = next((i + 1 for i, (_, line) in enumerate(lines) if find_dates(line)), 0)
    body = lines[start:]
    end = next((i for i, (_, line) in enumerate(body) if FOOTER.search(line)), len(body))
    body = body[:end]

    # The opening paragraph runs up to "namely:" (or ":" in a corrigendum).
    preamble = ""
    for i, (_, line) in enumerate(body):
        if re.match(r"1\. ", line):
            break
        if re.search(r"(namely\s*[:;,]?|,\s*:)[\s:–—-]*$", line, re.I):
            preamble = "\n".join(text for _, text in body[: i + 1])
            body = body[i + 1 :]
            break

    tops = _build_tree(body)
    for top in tops:
        _merge_incomplete_lists(top)
    commencement = "\n".join(
        node.text for top in tops for node, _ in _leaves(top) if is_commencement(node.text)
    )
    return [
        Clause(
            clause_id=f"{doc_id}#{node.label}",
            doc_id=doc_id,
            label=node.label,
            page=node.page,
            text=node.text,
            preamble=preamble,
            context=context,
            commencement=commencement,
        )
        for top in tops
        for node, context in _leaves(top)
    ]


def read_pdf(path: Path) -> tuple[Document, list[Clause]]:
    with pymupdf.open(path) as pdf:
        pages = [page.get_text(sort=True) for page in pdf]
    # Clean the whole document at once, because the quote style is decided per document.
    cleaned = clean("\n\f\n".join(pages).replace("\f", "PAGE-BREAK"))
    lines, page_number = [], 1
    for line in cleaned.splitlines():
        if line == "PAGE-BREAK":
            page_number += 1
        else:
            lines.append((page_number, line))
    if not lines:
        raise ValueError(f"{path.name}: no text found (is it a scan?)")

    dated_line = next((i for i, (_, line) in enumerate(lines) if find_dates(line)), None)
    published_on = find_dates(lines[dated_line][1])[0] if dated_line is not None else None
    header = "\n".join(line for _, line in lines[: dated_line or 0])
    full_text = " ".join(line for _, line in lines)
    kind = next((k for k in KINDS if re.search(rf"^{k}\b", header, re.I | re.M)), "other")

    number = DOC_NUMBER.search(header)
    if number:
        doc_id = number_id(number)
    elif kind == "corrigendum" and (corrected := DOC_NUMBER.search(full_text)):
        # A corrigendum has no number of its own, so name it after what it corrects.
        doc_id = f"corrigendum-{number_id(corrected)}-{published_on}"
    else:
        doc_id = slug(path.stem)

    document = Document(
        doc_id=doc_id,
        number=number[0] if number else None,
        kind=kind,
        published_on=published_on,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        filename=path.name,
    )
    return document, split_lines(doc_id, lines)


def main() -> None:
    config = load_config()
    documents, clauses = [], []
    for path in sorted(folder(config, "raw").glob("*.pdf")):
        document, found = read_pdf(path)
        if any(document.doc_id == other.doc_id for other in documents):
            raise SystemExit(f"{path.name}: another PDF already has the id {document.doc_id}")
        documents.append(document)
        clauses += found
        print(f"{path.name}: {document.doc_id}, {document.published_on}, {len(found)} clauses")
    processed = folder(config, "processed")
    write_csv(processed / "documents.csv", Document, documents)
    write_csv(processed / "clauses.csv", Clause, clauses)
    print(f"Saved {len(clauses)} clauses to {processed / 'clauses.csv'}")


if __name__ == "__main__":
    main()

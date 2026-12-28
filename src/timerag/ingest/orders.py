"""Turns the real orders (PDF) into the same kind of files as the generated notices.

Run: uv run python -m timerag.ingest.orders
Scanned PDFs need a text copy first, made with ocrmypdf in data/processed/ocr. The originals
are only read. Which page to use, the number and the date come from config.toml.
"""

import hashlib
import re
from pathlib import Path

import pymupdf

from timerag.config import folder, load_config
from timerag.extract.dates import MONTHS
from timerag.extract.links import NUMBER
from timerag.models import Document, write_csv

# OCR often reads the small "st" in "1st July" as a symbol, like "1* July".
BROKEN_DAY = re.compile(rf"\b(\d{{1,2}})[^\w\s,.]+ (?=(?:{'|'.join(MONTHS)})\b)", re.IGNORECASE)


def clean(text: str) -> str:
    return BROKEN_DAY.sub(r"\1 ", text)


def short_number(number: str) -> str:
    """"1/4/2021-E-II (B)" becomes "4/2021", the form in which the system looks for numbers.

    A number like "1/4(i)/2025" has no such form and stays whole, so it is never recognised.
    """
    found = NUMBER.findall(number)
    return found[0] if found else number


def page_text(path: Path, page: int) -> str:
    """The text blocks of one page, with an empty line between them. `page` counts from 1."""
    with pymupdf.open(path) as document:
        blocks = document[page - 1].get_text("blocks", sort=True)
    return "\n\n".join(block[4].strip() for block in blocks if block[4].strip())


def main() -> None:
    config = load_config()
    raw, processed = folder(config, "raw"), folder(config, "processed")
    output = processed / "da"
    (output / "notices").mkdir(parents=True, exist_ok=True)
    documents = []
    for order in config["orders"]["files"]:
        original, copy = raw / order["file"], processed / "ocr" / order["file"]
        text = clean(page_text(copy if copy.exists() else original, order["page"]))
        if not text:
            raise SystemExit(f"{original.name} has no text. Make a text copy with ocrmypdf first.")
        doc_id = f"da-{order['published_on']}"
        (output / "notices" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        documents.append(
            Document(
                doc_id=doc_id,
                number=short_number(order["number"]),
                kind="order",
                title=config["orders"]["title"],
                published_on=order["published_on"],
                sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                filename=f"{doc_id}.txt",
            )
        )
    write_csv(output / "documents.csv", Document, documents)
    print(f"{len(documents)} orders written to {output}")


if __name__ == "__main__":
    main()

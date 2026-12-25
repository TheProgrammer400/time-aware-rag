"""Cleans PDF text and finds quoted passages.

Quoted passages hold the NEW wording of a rule. Numbers and dates inside them must
not be mistaken for the instructions of the amending document itself.
"""

import re

# Some PDFs use a font whose quote marks come out as other characters.
QUOTE_FIXES = str.maketrans({"―": "“", "‖": "”", "‗": "‘"})


def clean(text: str) -> str:
    """Repair quote marks and spacing, keeping line breaks."""
    if "‗" in text:
        text = text.replace("‘", "’")  # in these PDFs ‘ is really the closing mark
    text = text.translate(QUOTE_FIXES)
    lines = (re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


class QuoteTracker:
    """Reads text one character at a time and knows whether it is inside a quote."""

    def __init__(self):
        self.double = 0
        self.single = 0

    @property
    def inside(self) -> bool:
        return self.double > 0 or self.single > 0

    def feed(self, char: str, next_char: str) -> None:
        if char == "“":
            self.double += 1
        elif char == "”":
            self.double = max(0, self.double - 1)
        elif char == "‘":
            self.single += 1
        elif char == "’" and not next_char.isalpha():  # skip the apostrophe in bank’s
            self.single = max(0, self.single - 1)

    def feed_line(self, line: str) -> None:
        for char, next_char in zip(line, line[1:] + " ", strict=True):
            self.feed(char, next_char)


def quoted_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each outermost quoted passage, quote marks included."""
    tracker = QuoteTracker()
    spans = []
    start = 0
    for position, char in enumerate(text):
        was_inside = tracker.inside
        tracker.feed(char, text[position + 1 : position + 2])
        if tracker.inside and not was_inside:
            start = position
        elif was_inside and not tracker.inside:
            spans.append((start, position + 1))
    if tracker.inside:  # the closing mark is missing
        spans.append((start, len(text)))
    return spans


def hide_quotes(text: str) -> str:
    """The text with every quoted passage replaced by an empty pair of quotes."""
    result = ""
    position = 0
    for start, end in quoted_spans(text):
        result += text[position:start] + "“”"
        position = end
    return result + text[position:]

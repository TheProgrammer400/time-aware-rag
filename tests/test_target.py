import pytest

from timerag.extract.target import instrument_id, target_ids

PREAMBLE = (
    "The Board hereby makes the following rules to amend the Student Hostel Rules, 2017, namely:-"
)


@pytest.mark.parametrize(
    ("preamble", "expected"),
    [
        (PREAMBLE, "sh-rules"),
        ("amendment in the notification No. 07/2023 – Central Tax, dated", "7-2023-central-tax"),
        ("nothing named here", None),
    ],
)
def test_instrument(preamble, expected):
    assert instrument_id(preamble, "") == expected


@pytest.mark.parametrize(
    ("context", "text", "relation", "expected"),
    [
        # Changing words: the target is the provision that holds the words.
        ("in rule 96, -\n(b) in sub-rule (4), -",
         "(i) in clause (b), for the word “x” the word “y”",
         "substitute", ["sh-rules/rule-96/sub-rule-4/clause-b"]),
        # Inserting a provision: the target is the new provision, not its neighbour.
        ("", "in rule 46, after clause (r), the following clause shall be inserted: “(s) a”",
         "insert", ["sh-rules/rule-46/clause-s"]),
        ("", "in Explanation 1 to rule 43, after clause (c), the following clause: “(d) a”",
         "insert", ["sh-rules/rule-43/explanation-1/clause-d"]),
        ("", "after rule 88A, the following rule shall be inserted: “88B. Manner.-(1) x”",
         "insert", ["sh-rules/rule-88b"]),
        ("", "in rule 5, after the third proviso, the following proviso shall be inserted: “P”",
         "insert", ["sh-rules/rule-5/proviso-4"]),
        # Several provisions: one target each.
        ("in rule 96", "sub-rule (6) and sub-rule (7) shall be omitted", "omit",
         ["sh-rules/rule-96/sub-rule-6", "sh-rules/rule-96/sub-rule-7"]),
        ("in rule 96", "after sub-rule (5), the following sub-rules: “(5A) x\n(a) y\n(5B) z”",
         "insert", ["sh-rules/rule-96/sub-rule-5a", "sh-rules/rule-96/sub-rule-5b"]),
        ("", "at page 5, in line 33, for “x”, read “y”", "correct", ["sh-rules/page-5/line-33"]),
    ],
)  # fmt: skip
def test_targets(context, text, relation, expected):
    assert target_ids(PREAMBLE, context, text, relation) == expected

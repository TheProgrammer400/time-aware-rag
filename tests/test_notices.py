"""Reading notices and choosing links, on made-up notices. No Ollama needed."""

from datetime import date

import pytest

from timerag.extract.links import link_choices, weigh
from timerag.extract.notices import Notice, Reading, keep_copied, regex_reading, to_amendment
from timerag.models import FROM_THE_START, LinkChoice

HEAD = "NORTHFIELD COLLEGE\n{kind}\nNo. {number}\nDated: 1 March 2022\nSubject: Library fine\n\n"


def notice(body, kind="NOTICE", number="9/2022", published=date(2022, 3, 1), doc_id=None):
    return Notice(
        doc_id=doc_id or f"n-{number.replace('/', '-')}", number=number, provision="n/library-fine",
        published_on=published, text=HEAD.format(kind=kind, number=number) + body,
    )  # fmt: skip


def read(body, kind="NOTICE"):
    this = notice(body, kind)
    return to_amendment(this, regex_reading(this), "regex", is_first=False)


def test_change_with_a_clear_link():
    body = (
        "1. With reference to Notice No. 4/2021 dated 7 July 2021, the library fine is "
        "fixed at Rs 6 per day.\n2. This shall apply with effect from 1 February 2022.\n"
    )
    row = read(body)
    assert (row.relation, row.new_text) == ("substitute", "Rs 6 per day")
    assert (row.in_force_on, row.applies_from) == (None, date(2022, 2, 1))
    assert "4/2021" in regex_reading(notice(body)).earlier_notice


def test_temporary_change_ends_the_day_after_its_last_day():
    row = read("1. The library fine shall be Rs 4 per day.\n"
               "2. This comes into force on 5 March 2022.\n"
               "3. This is temporary and applies up to and including 31 May 2022.\n")  # fmt: skip
    assert (row.applies_from, row.applies_until) == (date(2022, 3, 5), date(2022, 6, 1))


def test_exception_names_the_group():
    for body in [
        "1. Trainees are exempt from the library fine.\n",
        "1. With reference to the notice issued previously, trainees are exempt from it.\n",
    ]:
        row = read(body)
        assert (row.relation, row.scope.lower(), row.new_text) == ("exempt", "trainees", None)


def test_corrections_of_a_date_and_of_a_value():
    row = read("1. The date of effect shall be read as 1 January 2022.\n", "CORRIGENDUM")
    assert (row.relation, row.new_text, row.applies_from) == ("correct", None, date(2022, 1, 1))
    row = read("1. The library fine shall be read as Rs 8 per day.\n", "CORRIGENDUM")
    assert (row.relation, row.new_text, row.applies_from) == ("correct", "Rs 8 per day", None)


def test_withdrawal_dates():
    published = date(2022, 3, 1)
    for ending, in_force_on, applies_from in [
        ("", published, published),  # no date given: from its publication
        (" with effect from 1 April 2022", date(2022, 4, 1), date(2022, 4, 1)),
        (" with effect from 1 February 2022", None, date(2022, 2, 1)),
        (" from the start", None, FROM_THE_START),
        (" and shall be treated as never issued", None, FROM_THE_START),
    ]:
        row = read(f"1. The earlier notice on this subject is withdrawn{ending}.\n")
        assert (row.relation, row.new_text) == ("withdraw", None)
        assert (row.in_force_on, row.applies_from) == (in_force_on, applies_from), ending


def test_withdrawal_with_an_unreadable_date_stays_unknown():
    this = notice("1. Notice No. 4/2021 is withdrawn from next term.\n")
    reading = regex_reading(this).model_copy(update={"from_date": "from next term"})
    assert to_amendment(this, reading, "regex", is_first=False).applies_from is None


def test_words_that_are_not_in_the_notice_are_thrown_away():
    reading = Reading(
        kind="sets",
        value="Rs 99 per day",
        group="",
        from_date="from 5 MARCH 2022",
        end_phrase="",
        earlier_notice="",
    )
    kept, rejected = keep_copied(reading, "The fine is Rs 4 per day from\n5 March 2022.")
    assert (kept.value, kept.from_date, rejected) == ("", "from 5 MARCH 2022", 1)


def test_words_from_the_letterhead_are_thrown_away():
    this = notice("1. The library fine shall be read as Rs 8 per day.\n", "CORRIGENDUM")
    reading = regex_reading(this).model_copy(update={"from_date": "1 March 2022"})  # "Dated:"
    kept, rejected = keep_copied(reading, this.text)
    assert (kept.value, kept.from_date, rejected) == ("Rs 8 per day", "", 1)


def test_a_corrected_date_is_not_also_a_value():
    this = notice("1. The date of effect shall be read as 5 May 2022.\n", "CORRIGENDUM")
    reading = regex_reading(this).model_copy(
        update={"value": "5 May 2022", "from_date": "5 May 2022"}
    )
    row = to_amendment(this, reading, "llama", is_first=False)
    assert (row.new_text, row.applies_from) == (None, date(2022, 5, 5))


# --- links -------------------------------------------------------------------------------

OLD = notice("", number="1/2021", published=date(2021, 1, 1))
MIDDLE = notice("", number="4/2021", published=date(2021, 7, 7))
THIS = notice("", number="9/2022")
EARLIER = [OLD, MIDDLE]


def bases(reference, **more):
    choices = link_choices(THIS, reference, "substitute", EARLIER, "regex", **more)
    return {choice.target_id: choice.basis for choice in choices}


def test_a_number_names_one_notice_and_keeps_the_alternatives():
    assert bases("Notice No. 1/2021 dated 1 January 2021") == {
        "n-1-2021": "named", "n-4-2021": "not named", None: "not named",
    }  # fmt: skip


def test_vague_or_missing_reference_keeps_every_earlier_notice():
    expected = {"n-1-2021": "older", "n-4-2021": "latest", None: "no link"}
    assert bases("the earlier notice on this subject") == expected
    assert bases("") == expected


def test_its_own_number_or_an_unknown_number_names_nothing():
    assert bases("Notice No. 9/2022")["n-4-2021"] == "latest"
    assert bases("Notice No. 77/2021")["n-4-2021"] == "latest"


def test_doubt_is_recorded_when_the_checks_disagree():
    reference = "Notice No. 1/2021"
    assert bases(reference, checks_agree=False)["n-1-2021"] == "named, doubtful"


def test_first_notice_has_only_no_link():
    [choice] = link_choices(OLD, "", "insert", [], "regex")
    assert (choice.target_id, choice.basis) == (None, "first")


def test_a_correction_uses_its_own_confidence_group():
    choices = link_choices(THIS, "", "correct", EARLIER, "regex")
    assert {choice.group for choice in choices} == {"correction"}
    choices = link_choices(THIS, "", "withdraw", EARLIER, "regex")
    assert {choice.group for choice in choices} == {"withdrawal"}


def test_confidences_add_up_to_one_and_follow_the_table():
    choices = [
        LinkChoice(run_id="r", source_id="x", target_id=target, group="change", basis=basis)
        for target, basis in [("a", "older"), ("b", "latest"), (None, "no link")]
    ]
    table = {"change|older": 0.1, "change|latest": 0.6, "change|no link": 0.1}
    weighed = weigh(choices, table)
    assert [choice.target_id for choice in weighed][0] == "b"
    assert weighed[0].confidence == pytest.approx(0.75)
    assert sum(choice.confidence for choice in weighed) == pytest.approx(1)

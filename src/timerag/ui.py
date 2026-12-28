"""The demo page: ask what a rule was on a day, using only what was known by another day.

Run: uv run streamlit run src/timerag/ui.py
The page only shows things. Search, the date rule and "not sure" come from the same code that
was scored.
"""

from datetime import date
from urllib.error import URLError

import streamlit as st

from timerag.answer.methods import System
from timerag.answer.write import write_answer
from timerag.config import load_config
from timerag.db import load_known
from timerag.models import FROM_THE_START

EXAMPLES = {
    "Practice notices (made by a computer)": {
        "split": "dev",
        "question": "What was the parking charge at Northfield College?",
        "valid_at": date(2021, 11, 7),
        "known_at": date(2022, 5, 29),
    },
    "Real Dearness Allowance orders": {
        "split": "da",
        "question": "What was the dearness allowance for Central Government employees?",
        "valid_at": date(2023, 1, 31),
        "known_at": date(2023, 4, 10),
    },
}
METHODS = {
    "Ours: compares up to 3 possible histories": "Ours",
    "M3: trusts one best guess": "M3",
}
WHAT = {
    "insert": "first rule", "substitute": "changes the rule", "correct": "corrects",
    "withdraw": "withdraws", "exempt": "frees a group", "omit": "removes the rule",
    "supersede": "replaces",
}  # fmt: skip


def use_full_numbers(system: System, config: dict) -> None:
    """Show a real order's number as it is printed. The system itself works with a short form."""
    for order in config["orders"]["files"]:
        system.by_id[f"da-{order['published_on']}"].number = order["number"]


def timeline(system: System, rule: str, known_at: date, chosen: str | None) -> list[dict]:
    """The notices about this rule that were public by known_at, as the system read them."""
    rows, _ = load_known(system.db, system.reader, rule, known_at)
    table = []
    for row in rows:
        starts = str(row.applies_from or "could not read")
        if row.applies_from == FROM_THE_START:
            starts = "from the very start"
        link = system.best[row.amendment_id]
        target = system.by_id[link.target_id].number if link.target_id else ""
        table.append(
            {
                "Used": "➜" if row.amendment_id == chosen else "",
                "Published": str(row.published_on),
                "Notice": system.by_id[row.amendment_id].number,
                "What it does": WHAT[row.relation],
                "New rule": row.new_text or "",
                "Only for": row.scope or "",
                "Starts from": starts,
                "Probably acts on": f"{target} ({link.confidence:.0%})" if target else "",
            }
        )
    return table


def show(system: System, method: str, question: str, valid_at: date, known_at: date, who: str):
    result, _ = system.answer(method, question, valid_at, known_at, who)
    text = write_answer(question, result, system.notices, system.llm)
    if result.status == "answer":
        sentence, source = text.split("\n", 1)
        st.success(sentence)
        st.caption(source)
        with st.expander("Read the notice"):
            st.text(system.by_id[result.amendment_id].text)
    elif result.status == "not_sure":
        st.warning(text)
    else:
        st.info(text)

    rule = system.search(method, question, known_at)
    if rule is None:
        return
    st.subheader("Timeline")
    st.caption(f"Rule: {rule.replace('-', ' ')}. Only notices published by {known_at} are shown.")
    st.dataframe(timeline(system, rule, known_at, result.amendment_id), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Time-Aware RAG", layout="wide")
    st.title("What was the rule on that day?")
    st.write("Rules sometimes change for past days. So the answer depends on two dates.")

    data = st.selectbox("Notices", list(EXAMPLES))
    example = EXAMPLES[data]
    split = example["split"]  # part of every key, so each set of notices keeps its own example
    with st.form("ask"):
        question = st.text_input("Question", example["question"], key=f"question {split}")
        left, right = st.columns(2)
        years = {"min_value": date(2015, 1, 1), "max_value": date(2030, 12, 31)}
        valid_at = left.date_input("Which day do you want to know about?", example["valid_at"],
                                   key=f"valid {split}", **years)  # fmt: skip
        known_at = right.date_input("Use only notices published up to", example["known_at"],
                                    key=f"known {split}", **years)  # fmt: skip
        who = left.text_input("Who is it about?", "everyone", key=f"who {split}")
        method = right.selectbox("Method", list(METHODS))
        asked = st.form_submit_button("Ask", type="primary")
    if not asked:
        return
    if not question.strip():
        st.error("Please write a question.")
        return

    try:
        with st.spinner("Looking..."):
            # Loaded for every question: SQLite may not be shared between Streamlit's threads.
            config = load_config()
            system = System(config, split, config["llm"]["run_id"])
            if split == "da":
                use_full_numbers(system, config)
            show(system, METHODS[method], question, valid_at, known_at, who.strip() or "everyone")
    except (TimeoutError, URLError):
        st.error("Ollama did not answer. Please check that it is running, then ask again.")


if __name__ == "__main__":
    main()

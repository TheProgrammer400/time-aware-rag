# Time-Aware RAG for Retroactive Policy Changes

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Runs locally with Ollama](https://img.shields.io/badge/LLM-local%20(Ollama)-black)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-orange)

A question-answering system for rules that change over time, sometimes **for days that have already
passed**. It answers two kinds of question:

- What was the rule on day X?
- Standing on day Y, what was *believed* to be the rule for day X?

When the documents do not settle the answer, it says **"not sure"** and gives the reason.

This is a B.Tech capstone project. Everything runs on one computer: a small local language model, a
local embedding model and SQLite.

## Contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Results](#results)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Data](#data)
- [Project structure](#project-structure)
- [Development](#development)
- [Limitations](#limitations)

## The problem

A normal RAG system finds similar text and lets a language model answer from it. That breaks when a
later document changes an earlier rule for past dates. Here is the same question, asked from two
different days (real output, generated notices):

| Day asked about | Using notices published up to | Answer | Source |
|---|---|---|---|
| 7 November 2021 | 16 November 2021 | Rs 250 per month | Notice 7/2021, dated 24 September 2021 |
| 7 November 2021 | 29 May 2022 | Rs 400 per month | Notice 10/2021, dated 10 December 2021 |

Both answers are correct. The December notice changed the parking charge for days before it was
published, so the answer depends on two dates:

| Name in the code | Meaning |
|---|---|
| `valid_at` | The day the question is about |
| `known_at` | The day we stand on. Only documents published by then may be used |

It gets harder when a notice says only "the earlier notice on this subject is withdrawn", or names
no earlier notice at all. The **research question** is:

> When the links between amendments are vague, missing or read wrongly, how much do the answers
> suffer, and can the system tell when not to answer?

## How it works

```mermaid
flowchart LR
    N[Notices] --> R["Read each notice<br/>(llama3.2 or regex)"]
    R --> A[Values, dates, scope]
    R --> L["Possible links<br/>with confidences"]
    Q["Question, valid_at,<br/>known_at, who"] --> F["Keep only notices<br/>published by known_at"]
    F --> S["Find the rule<br/>(BM25 + embeddings)"]
    S --> H["Up to 3 possible<br/>histories"]
    A --> H
    L --> H
    H --> D["Date rule<br/>(plain Python)"]
    D -->|enough agreement| W["Answer with source"]
    D -->|too much doubt| X["Not sure, with reason"]
```

**The language model only copies and words. Python decides.** The model copies phrases out of a
notice and writes the final sentence. Python turns phrases into dates, chooses the rule and decides
when to refuse. Copied words that do not occur in the notice are thrown away, and a final sentence
that changes the value or adds a number is replaced by a plain one.

### The four methods

| Method | What it does |
|---|---|
| **M1** | Normal RAG. BM25 and embedding search are combined, and the model picks an answer from the top 5 notices. Ignores `known_at` |
| **M2** | M1, but notices published after `known_at` are removed *before* the search |
| **M3** | One history: takes the most likely link of every notice, then applies the date rule. Refuses when its confidence is low |
| **Ours** | Works out the 3 most likely histories and answers only when enough of the probability agrees |

### The date rule

A notice counts for a question only if all of these hold:

```text
published_on <= known_at
in_force_on  <= max(known_at, valid_at)     (published_on is used if in_force_on is unknown)
applies_from <= valid_at < applies_until    (no upper limit if applies_until is unknown)
its scope matches the person asked about
```

If several notices count, the links decide: a notice beats every notice it acts on, directly or
through a chain. The newest notice does not win automatically.

- A **correction** replaces the notice it corrects, for every day, once it has been published.
- A **withdrawal** ends a notice on the day it takes effect, and the previous rule returns. It can
  also cancel a notice "from the start".
- The answer is **"not sure"** when links form a loop, when no link settles the matter, or when a
  date that could decide the answer cannot be read.

This rule is a working assumption of the project, not legal advice.

### Link confidence

Each notice keeps every possible target, plus "no link". The confidence of each option comes from
how often that kind of link was right on the development data. The model is never asked how
confident it is.

## Results

### Generated notices, test split

422 questions about 35 rule families that were not used for tuning, scored once. Notices were read
by `llama3.2`. Brackets show 95% bootstrap intervals, resampled by family.

| Method | Right notice | Both questions of a pair right | Wrong, of answers given |
|---|---|---|---|
| M1 | 185/422, 43.8% [38, 50] | 39/175, 22.3% | 234/419, 55.8% [50, 62] |
| M2 | 218/422, 51.7% [44, 59] | 62/175, 35.4% | 204/422, 48.3% [41, 56] |
| M3 | **302/422, 71.6%** [63, 80] | **112/175, 64.0%** | 35/337, 10.4% [6, 16] |
| Ours | 287/422, 68.0% [60, 76] | 101/175, 57.7% | **23/310, 7.4%** [3, 12] |
| M3 or Ours, true links | 364/422, 86.3% [78, 93] | 153/175, 87.4% | 11/375, 2.9% [1, 6] |

"Not sure" does not count as right in the first two columns.

![Risk-coverage curve on the test split](results/2026-12-28_163359_step6_test/curve.svg)

What the results show:

- **Using dates and links helps a lot.** M3 and Ours both clearly beat normal RAG, with or without
  the publication filter.
- **Ours is more careful, not better on every score.** It gives fewer wrong answers than M3 but also
  finds the right notice less often. Both differences exclude 0 in their 95% intervals. With "not
  sure" switched off, the two methods score the same.
- **Links are the main weakness.** With the true links, both methods go up to 364 of 422. Among the
  64 questions where one misread link changes the answer, M3 gets 21 right and Ours 12, against 53
  with true links.
- **`known_at` matters.** With "not sure" off, ignoring it drops the score from 326 to 212.
- **The 5% error target was not met on test.** The refusal limits were chosen on dev to keep wrong
  answers at or below 5%. On test the rates were 10.4% (M3) and 7.4% (Ours).
- **Fixed patterns did not transfer.** The regex reader was written from the dev sentences. On the
  new wording of the test split it read no value or start date, so it answered nothing.

These numbers describe generated notices. They are not real-world accuracy.

### Real dearness allowance orders

A small check on 11 real Government of India orders with 30 questions, given as counts:

| Method | Right order | Both questions of a pair right | Wrong, of answers given |
|---|---|---|---|
| M1 | 12 of 30 | 2 of 15 | 18 of 30 |
| M2 | 16 of 30 | 4 of 15 | 14 of 30 |
| M3 | 14 of 30 | 5 of 15 | 0 of 14 |
| Ours | 11 of 30 | 3 of 15 | 0 of 11 |

M3 and Ours gave no wrong answers, but refused more than half of the questions (16 and 19 of 30).
The model read the rate in 11 of 11 orders and the start date in 7 of 11. The labels were drafted by an AI and
checked by the author. Every order names the one before it, so this check does not test vague links.

Full reports: [test split](results/2026-12-28_163359_step6_test/report.txt),
[dev split](results/2026-12-28_125558_step6_dev/report.txt),
[real orders](results/2026-12-28_175350_step7_da/report.txt).

## Getting started

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/), running on its default port 11434

### Install

```bash
git clone https://github.com/TheProgrammer400/time-aware-rag.git
cd time-aware-rag
uv sync
ollama pull llama3.2:latest
ollama pull nomic-embed-text
```

### Prepare the notices

The generated notices and questions are already in the repository. What the readers found in them is
not, so run both readers once:

```bash
uv run python -m timerag.extract.read_notices regex
uv run python -m timerag.extract.read_notices llama
```

The second command asks the model 6 times for each of the 108 dev notices. Replies are saved on
disk, so a repeated run reuses them.

## Usage

### Command line

```bash
uv run python -m timerag.ask "Going by the notices published up to 29 May 2022, what was the parking charge at Northfield College on 7 November 2021?" --method Ours
```

```text
Day asked about: 2021-11-07   Using notices up to: 2022-05-29   For: parking charge at Northfield College

The parking charge at Northfield College on 7 November 2021 was Rs 400 per month.
Source: Notice No. 10/2021 dated 10 December 2021 (northfield-college-10-2021)
Chance of the histories behind the likeliest answer: 69%
```

| Option | Values | Default |
|---|---|---|
| `--method` | `M1`, `M2`, `M3`, `Ours` | `M3` |
| `--reader` | `llama3.2`, `regex` | `llama3.2` |

The first line shows how the question was understood. The small model can misread it: above, it took
part of the question for the group of people. That did no harm here, but check this line when an
answer looks odd. A date that is not in the question means today.

### Demo page

```bash
uv run streamlit run src/timerag/ui.py
```

Open the address it prints. The page has a date picker for each of the two dates, and shows the
answer with its source, the reason for a "not sure", and a timeline of the notices known by then.
The "Real Dearness Allowance orders" option needs the [extra steps below](#real-orders).

### Configuration

All settings are in [`config.toml`](config.toml).

| Section | What it holds |
|---|---|
| `[paths]` | Data and results folders |
| `[llm]`, `[embedding]` | Model names, Ollama addresses, sampling and time limits |
| `[answer]` | Refusal limits: `min_confidence` for M3, `max_disagreement` for Ours |
| `[evaluate]` | The highest share of wrong answers allowed when choosing those limits |
| `[generate]` | Seed, number of families, how often links are clear, vague or missing |
| `[orders]` | File, page, number and date of each real order |

## Reproducing the experiments

Run the two reader commands above first. Each command writes a new dated folder in `results/`.

| Command | What it makes |
|---|---|
| `uv run python -m timerag.evaluate.experiments` | All score tables, ablations, intervals and the curve, on dev |
| `uv run python -m timerag.evaluate.run_methods` | Scores of all methods, and how well the question text is read |
| `uv run python -m timerag.evaluate.risk_coverage` | Risk-coverage curves and the best refusal limits |
| `uv run python -m timerag.evaluate.score_notices` | Reading accuracy per field and link type. **Overwrites** `data/tuned/link_confidence.json` |
| `uv run python -m timerag.evaluate.speed` | Time per answer. Nothing else may use Ollama meanwhile |

**The test split is locked.** `experiments --split test` stops if a test run already exists in
`results/`, so that nobody can tune on it. The original run is kept in the repository with its
configuration, git commit and raw outputs.

To write the dataset again, run `uv run python -m timerag.generate.run`. It replaces
`data/generated/` and `data/hidden/`. The same seed and settings give the same files.

### Real orders

The original PDFs are not in the repository. To repeat this check:

1. Put the PDFs listed under `[orders]` in `config.toml` into `data/raw/`.
2. For scanned files, put a searchable copy with the same name into `data/processed/ocr/`. This
   project used [OCRmyPDF](https://ocrmypdf.readthedocs.io/).
3. Run:

```bash
uv run python -m timerag.ingest.orders
uv run python -m timerag.extract.read_notices llama --split da
uv run python -m timerag.evaluate.real_orders
```

## Data

| Split | Families | Notices | Questions |
|---|---|---|---|
| dev | 15 | 108 | 178 |
| test | 35 | 233 | 422 |
| real orders | 1 | 11 | 30 |

A **family** is one rule in one organisation, with every notice that changed it. The generator
invents a hidden history of changes, corrections, withdrawals, temporary rules and exemptions, and
then writes one notice per event. The true answers are therefore known without hand labelling.

Most questions come in pairs that ask about the same day from two different `known_at` days. In some
pairs the answer changes and in others it does not, so always changing the answer is no use.

What keeps the comparison fair:

- The answer key is worked out by separate code that never imports the date rule. A test checks that
  the two agree.
- Only the generator and the scoring code may use `data/hidden/`. A test checks this too.
- Dev and test have different organisations and different sentence wordings.
- Link confidences and refusal limits were chosen on dev only.

| Folder | Contents | In git |
|---|---|---|
| `data/generated/` | Notices and questions the system may read | yes |
| `data/hidden/` | True histories and answers, for scoring only | yes |
| `data/gold/` | Checked labels for the real orders | yes |
| `data/drafts/` | Unchecked drafts of those labels, never scored | yes |
| `data/tuned/` | Link confidences learned on dev | yes |
| `data/templates/` | Labelling template from an earlier phase | yes |
| `data/raw/` | Original PDFs | no |
| `data/processed/` | Readings, OCR copies and caches, can be rebuilt | no |

## Project structure

```text
src/timerag/
  models.py      Data models and CSV helpers
  db.py          SQLite tables, and the query that hides later notices
  config.py      Reads config.toml
  ask.py         Command line: one question, one answer
  ui.py          Streamlit demo page
  generate/      Hidden histories, notice texts, questions and answer key
  ingest/        Turns PDFs into text
  extract/       Regex and LLM readers, date reading, possible links
  search/        BM25, embeddings, rank fusion, the known_at filter
  resolve/       Date rule, one history (M3), possible histories (Ours)
  answer/        Question reader, M1/M2 answer picker, answer writer
  evaluate/      Scoring, experiments, bootstrap intervals, curves, timing
tests/           Unit tests, none of which need Ollama
results/         One folder per run: config, git commit, raw outputs, report
```

A few modules come from an earlier phase that split amending legal documents into clauses:
`ingest/split.py`, `ingest/quotes.py`, `extract/run.py`, `extract/regex_extractor.py`,
`extract/llama_extractor.py`, `extract/target.py` and `evaluate/compare.py`. The current pipeline
reuses only some small helpers from them, and their commands are not part of the steps above.

**Built with:** Pydantic, PyMuPDF, rank-bm25, Streamlit, SQLite, Ollama, pytest and ruff.

## Development

```bash
uv run pytest
uv run ruff check .
```

The tests need neither Ollama nor the PDFs. They use made-up or saved model replies.

## Limitations

- The main data is generated. We wrote the sentences and chose how often links are vague or missing,
  so the scores do not carry over to real documents.
- The questions contain the exact rule titles, which makes finding the right rule easier than in
  real life.
- Ours multiplies link confidences, so a long chain looks doubtful even when every link is right.
  This is one reason it refuses so often on the real orders.
- The real-order check is small: one rule, 11 orders, and clear links only.
- M3 and Ours had more tuning on dev than M1 and M2.
- Documents and questions are in English only.

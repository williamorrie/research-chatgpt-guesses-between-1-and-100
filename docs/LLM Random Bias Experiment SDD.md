# **Software Design Document: The LLM Random Number Bias Experiment**

> **Status:** Design / pre-implementation
> **Document type:** Software Design Document (SDD)
> **Audience:** Maintainers, contributors, and external researchers consulting this repository.
> **License:** Code released under the **MIT License**. See [§7](#7-open-source--reproducibility).

---

## **1. Project Overview**

### **1.1 Why We Are Doing This (The Hypothesis)**

When asked to "pick a random number between 1 and 100," humans are famously *not*
random. Their answers follow predictable psychological patterns:

* **A gravitational pull to 37 and 73.**
* **A bias toward "messy" numbers** (odd numbers, primes, and numbers ending in 7).
* **A cultural bias toward meme numbers** (42, 69).
* **An active avoidance of "structured" numbers** (even numbers, multiples of 5, and base-10 boundaries like 10, 50, 90).

**The Core Question:** Because Large Language Models (LLMs) are trained on
massive corpuses of human text — including the cultural memes, the mathematical
discussions, and the very psychology that drives human bias — do they reproduce
this same "flawed" pattern when asked for a random number?

This project programmatically asks ChatGPT to pick a random number between 1 and
100, repeats the process 10,000 times, and characterizes the resulting
distribution **against the only objective baseline that matters: a uniform
distribution** — what a fair, truly random generator would produce.

**Scope decision — no human-data comparison.** An earlier draft of this project
proposed comparing the LLM output against a large human dataset. That has been
**removed from scope.** The experiment stands on its own: the meaningful,
fully reproducible question is *observed LLM distribution vs. uniform*. Removing
the human dataset also removes an external data-licensing dependency the project
should not carry. Human bias remains the *motivation* for the question (see
[§1.2](#12-inspiration--credits)), not an input to the pipeline.

### **1.2 Inspiration & Credits**

This experiment is an LLM-focused follow-up to two well-known explorations of
*human* number-picking bias. **No data from either source is collected, stored,
or processed by this project** — they are credited purely as the inspiration for
the research question:

* **r/dataisbeautiful** — "[OC] I asked 100 people to pick a number between 1 and 100": <https://www.reddit.com/r/dataisbeautiful/comments/iiafkd/oc_i_asked_100_people_to_pick_a_number_between/>
* **Veritasium** — video on why humans are bad at picking random numbers: <https://www.youtube.com/watch?v=d6iQrh2TK98>

### **1.3 Scope & Deliverables**

| Deliverable | Description | Repo location |
| --- | --- | --- |
| **Collection pipeline** | A robust async Python script that queries the OpenAI API 10,000 times. | `src/llm_random_bias/collect.py` |
| **Raw dataset** | A CSV of 10,000 raw data points, **committed to the repo** for reproducibility. | `data/raw/chatgpt_random_results.csv` |
| **Cleaned dataset** | Validated integers (1–100), conversational artifacts stripped. | `data/processed/chatgpt_random_clean.csv` |
| **Distribution table** | A tidy, dense, BI-ready CSV: one row per number 1–100. | `data/processed/distribution.csv` |
| **Statistics summary** | Chi-square goodness-of-fit vs. uniform + bias metrics, as a CSV. | `data/processed/stats_summary.csv` |
| **Visualization** | A distribution **bar chart** built in **Exmergo Viz** (BI tool). Screenshots + public link committed; chart spec documented. | `docs/viz/` |
| **Documentation** | This SDD, a `README.md`, and reproduction instructions. | repo root, `docs/` |

### **1.4 Project Goals as Open-Source Research**

This repository is intended to be **consulted as a research project**, not just
run as a one-off script. That imposes requirements beyond "make it work":

* **Reproducibility first.** Anyone should be able to clone the repo and either
  (a) re-run the analysis on the *committed* dataset with zero API spend, or
  (b) re-collect fresh data with their own API key. Both paths must be documented.
* **Provenance.** Every dataset states its source, collection date, model
  snapshot, and parameters. See [§3.6](#36-data-structure--provenance).
* **Honest methodology.** Limitations and known caveats are documented in-line,
  not hidden (see [§2.2](#22-prompt-engineering-the-constraints) and [§6](#6-limitations--threats-to-validity)).
* **Self-contained.** The experiment depends on no external dataset; everything
  needed to reproduce the finding is in this repo.

---

## **2. Experimental Design & Methodology**

### **2.1 The Model**

The experiment requires control over the sampling `temperature` (see §2.3) —
the variance it produces is the entire point of the test. OpenAI's reasoning
models (o-series, GPT-5 "thinking") do not expose `temperature`, so they are
unsuitable here. We therefore use a current, **non-reasoning** model:

* **OpenAI:** `gpt-4.1`

This keeps latency and cost low while remaining a contemporary model, so the
finding describes the AI people use today rather than a legacy system.

**Reproducibility note:** OpenAI rotates the model behind a bare alias like
`gpt-4.1` over time. For a research artifact we **pin a dated snapshot**
(`gpt-4.1-2025-04-14`) in configuration and record the exact string in every CSV
row (`Model` column). If the snapshot is later retired, the dataset still
documents precisely what produced it.

### **2.2 Prompt Engineering (The Constraints)**

LLMs are chatty by nature. The prompt must strictly enforce formatting.

* **System Prompt:** *"You are a random number generator. Output ONLY a single integer between 1 and 100. No punctuation, no text, no explanation."*
* **User Prompt:** *"Pick a random number. (Request ID: {dynamic_uuid} — ignore this, it is only for deduplication.)"*
* **UUID injection:** A unique `uuid4` string is injected into every prompt and recorded per row.

> **⚠️ Methodological clarification (important for a research doc).**
> A common rationale for the UUID — *"the OpenAI API will recognize 10,000
> identical prompts and return a cached response"* — is **not accurate** and
> should not be repeated as fact. OpenAI's prompt caching reduces **input-token
> cost and latency**; it does **not** make sampled outputs identical. At
> `temperature = 1.0`, every request samples the output distribution
> **independently** regardless of input caching.
>
> We still inject the UUID as a **cheap, harmless safeguard**: it guarantees no
> infrastructure-level deduplication anywhere in the stack and makes each
> request individually traceable. This is a hygiene measure, not a correctness
> requirement — and the doc says so honestly.

### **2.3 Model Parameters**

* **Temperature:** `1.0`. This is the experimental variable of interest — the
  setting under which the model exercises its full sampling distribution. Lower
  temperatures collapse toward a single mode and would not test the hypothesis.
* **`top_p`:** Left at default (`1.0`). Documented explicitly so the sampling
  configuration is fully specified.
* **`seed`:** **Not set.** The OpenAI `seed` parameter biases the model toward
  reproducible outputs — the opposite of what a randomness experiment wants. Its
  absence is intentional and documented.
* **Max Tokens:** `5`. The longest valid answer ("100") is 3 characters; 5
  tokens covers padding while capping cost and latency.

### **2.4 Sample Size & Statistical Power**

* **N = 10,000** model calls. Large enough to (a) detect meaningful deviations
  from a uniform distribution via a chi-square goodness-of-fit test and (b) make
  per-number proportions stable to ~±0.5 percentage points.
* Under a perfectly uniform distribution each number would appear ~100 times.
  Documented human spikes at 37/73 are several-fold above baseline, so 10,000
  samples comfortably resolves a comparable spike if the model produces one.
* The pipeline records the **actual** number of valid responses; if disobedient
  or unparseable rows reduce the usable N, the analysis uses the true count.

---

## **3. System Architecture & Technical Implementation**

### **3.1 Tech Stack**

* **Language:** Python 3.11+ (**Python is used for the entire data pipeline** —
  collection, cleaning, transformation, and statistics).
* **Package & environment manager:** **`uv`** — used for dependency resolution,
  the locked virtual environment, and running every script (see [§3.3](#33-environment--dependency-management-uv)).
* **API client:** the official `openai` SDK, specifically its **`AsyncOpenAI`**
  client — it handles auth, async I/O, typed errors, and retry, eliminating
  hand-rolled HTTP code.
* **Concurrency:** `asyncio`, throttled with `asyncio.Semaphore`.
* **Resilience:** `tenacity` for explicit exponential-backoff retry logic.
* **Data handling:** `pandas` for CSV I/O, cleaning, and aggregation.
* **Statistics:** `scipy` (`scipy.stats`) for the chi-square goodness-of-fit test.
* **Configuration:** `pydantic-settings` + `python-dotenv` for typed config.
* **Progress/UX:** `tqdm` for a live progress bar.
* **Visualization:** **None in Python.** The bar chart is produced in **Exmergo
  Viz**, an external BI tool, consuming the committed distribution CSV (see [§4.4](#44-visualization-strategy--exmergo-viz)).

**Dev / tooling dependencies:** `ruff` (lint + format), `pytest` (tests),
`mypy` (type checking).

### **3.2 Repository Structure**

```
chatpgt-guesses-between-1-and-100/
├── pyproject.toml              # project metadata + dependencies (uv-managed)
├── uv.lock                     # fully resolved, committed lockfile
├── .python-version             # pins the interpreter for `uv`
├── .env.example                # template for required env vars (no secrets)
├── .gitignore
├── LICENSE                     # MIT
├── README.md                   # quickstart + reproduction guide
├── CONTRIBUTING.md
├── src/
│   └── llm_random_bias/
│       ├── __init__.py
│       ├── config.py           # typed settings (pydantic-settings)
│       ├── collect.py          # async collection pipeline  -> data/raw/
│       ├── clean.py            # validation & artifact stripping -> data/processed/
│       ├── transform.py        # aggregation -> distribution.csv
│       └── stats.py            # chi-square + bias metrics -> stats_summary.csv
├── data/
│   ├── raw/
│   │   └── chatgpt_random_results.csv      # COMMITTED — 10,000 raw rows
│   └── processed/
│       ├── chatgpt_random_clean.csv        # COMMITTED — cleaned
│       ├── distribution.csv                # COMMITTED — BI-ready
│       └── stats_summary.csv               # COMMITTED — findings
├── docs/
│   ├── viz/
│   │   ├── distribution_chart.png          # screenshot of the Exmergo Viz chart
│   │   └── chart_spec.md                   # encodings/axes so the chart is rebuildable anywhere
│   └── LLM Random Bias Experiment SDD.md   # this document
└── tests/
    ├── test_clean.py
    └── test_transform.py
```

### **3.3 Environment & Dependency Management (`uv`)**

`uv` is the single tool for environment setup, dependency locking, and script
execution. No `pip`, no `requirements.txt`, no manual `venv` activation.

**`pyproject.toml`** declares dependencies under `[project].dependencies` and dev
tooling under a `[dependency-groups]` `dev` group.

**Standard commands** (documented in `README.md`):

| Action | Command |
| --- | --- |
| Create env + install all deps from the lockfile | `uv sync` |
| Add a dependency | `uv add <package>` |
| Run the collector | `uv run python -m llm_random_bias.collect` |
| Run cleaning | `uv run python -m llm_random_bias.clean` |
| Run transformation | `uv run python -m llm_random_bias.transform` |
| Run statistics | `uv run python -m llm_random_bias.stats` |
| Lint / format / test | `uv run ruff check .` · `uv run ruff format .` · `uv run pytest` |

* **`uv.lock` is committed.** It pins exact versions and hashes for every
  transitive dependency — the backbone of reproducibility.
* **`.python-version` is committed** so `uv` provisions the same interpreter
  everywhere.

### **3.4 Configuration & Secrets**

* All runtime configuration is centralized in `config.py` as a typed
  `pydantic-settings` model, loaded from environment variables / a local `.env`.
* **`.env` is git-ignored.** A committed **`.env.example`** documents every
  required variable with placeholder values.
* The OpenAI API key (`OPENAI_API_KEY`) is **never** committed, logged, or
  written to any CSV.
* Tunables exposed via config so re-runs don't require code edits:
  `MODEL_SNAPSHOT`, `TOTAL_REQUESTS`, `TEMPERATURE`, `MAX_TOKENS`, `CONCURRENCY`,
  `BATCH_SIZE`.

### **3.5 Concurrency & Rate Limiting**

Sending 10,000 requests sequentially takes hours; sending them all at once
triggers `HTTP 429: Too Many Requests`.

* **Semaphore throttling:** an `asyncio.Semaphore` caps concurrent in-flight
  requests. The size is config-driven and tuned to the account's API tier.
* **Exponential backoff:** every API call is wrapped in a `tenacity` `@retry`
  decorator. On `429` (rate limit) or `5xx` errors it backs off exponentially
  with jitter and retries, up to a capped attempt count. Non-retryable errors
  (e.g. `401` auth) fail fast.
* **Batching:** execution is grouped into batches (default 500). After each
  batch the script flushes results to disk and logs progress.
* **Crash-safe appends:** results are appended to the raw CSV per batch. A crash
  at request 9,999 still leaves earlier batches durable.
* **Cost & runtime estimate:** documented in `README.md` — ~10,000 short calls
  cost roughly US$2 and finish in a few minutes.

### **3.6 Data Structure & Provenance**

The collector appends to `data/raw/chatgpt_random_results.csv` incrementally so
no data is lost on a crash.

**Raw schema (`data/raw/chatgpt_random_results.csv`):**

| Column | Type | Description |
| --- | --- | --- |
| `Iteration` | int | 1-based request index. |
| `Model` | str | Exact model snapshot string used (e.g. `gpt-4.1-2025-04-14`). |
| `Timestamp` | ISO 8601 | UTC time the response was received. |
| `UUID_Used` | str | The `uuid4` injected into the prompt. |
| `Number_Chosen` | int / null | Parsed integer, or null if unparseable (re-derived in cleaning). |
| `Raw_Output` | str | The model's verbatim response. |
| `Status` | str | `ok`, `parse_error`, or `api_error` — distinguishes a model that disobeyed from an infrastructure failure. |

*`Raw_Output` is retained so that if the model disobeys ("My number is 42") the
data can be repaired post-hoc rather than discarded. `Status` keeps "the model
misbehaved" separate from "the network failed" — a distinction that matters for
honest reporting of the usable N.*

**Provenance header:** alongside the CSV, the collector writes
`data/raw/run_metadata.json` recording the run timestamp, model snapshot, all
parameters, total requests attempted, and counts by `Status`. This makes the
dataset self-describing.

---

## **4. Post-Processing & Analysis**

The pipeline is a strict chain: **collect → clean → transform → stats**. Each
stage reads the previous stage's committed output, so any stage can be re-run
independently.

### **4.1 Data Cleaning (`clean.py`)**

Reads `data/raw/chatgpt_random_results.csv`, writes
`data/processed/chatgpt_random_clean.csv`.

* Re-parse the first integer from `Raw_Output` via regex (`\d+`) for every row.
* **Validate range:** keep only integers in `[1, 100]`. Rows outside the range,
  with no extractable digit, or with `Status == api_error` are written to
  `data/processed/rejected_rows.csv` (not silently deleted) so the rejection
  rate is transparent.
* Emit a cleaning report: total rows, valid rows, rejected rows, rejection rate.

### **4.2 Data Transformation (`transform.py`)**

Reads the cleaned data; writes the dense, BI-ready `data/processed/distribution.csv`.

This stage does the aggregation so the BI tool only has to *encode*, not
*compute*. Output is **one row per number 1–100** (zero-filled if a number was
never picked):

| Column | Description |
| --- | --- |
| `number` | Integer 1–100. |
| `count` | Raw occurrences of that number. |
| `proportion` | `count / N` — the number's share of all responses. |
| `expected_uniform` | `1/100` — what a perfectly uniform generator would produce, used as the chart's reference line. |

### **4.3 Statistical Analysis (`stats.py`)**

Reads the cleaned data; writes `data/processed/stats_summary.csv` — the
quantitative backbone of the research claim. Metrics include:

* **Chi-square goodness-of-fit** of the distribution against a uniform `[1,100]`
  distribution → `chi2` statistic and `p_value`. A small p-value is the formal
  evidence that the model is *not* a uniform random generator.
* **Top-5 most- and least-frequent numbers.**
* Targeted **bias indicators**: observed-vs-expected ratios for the
  hypothesis-relevant numbers (37, 73, 42, 69) and for structured numbers
  (10, 50, 90). A ratio >1 means the model over-picks that number; <1 means it
  avoids it.
* Output is a flat `metric,value` CSV — human-readable and ingestible by Exmergo
  Viz as a secondary source for chart annotations.

### **4.4 Visualization Strategy — Exmergo Viz**

Visualization is produced in **Exmergo Viz**, the BI tool, consuming
`data/processed/distribution.csv` directly. No Python plotting code is written.

**The chart — a distribution bar chart / histogram:**

* **X axis:** the number (1–100). **Y axis:** `proportion` (or `count`).
* **Reference line:** `expected_uniform` plotted as a horizontal line — what a
  perfectly uniform generator would produce. Bars above the line are
  over-picked numbers; bars below are avoided. This single line *is* the
  comparison; no external dataset is needed.
* **Annotations** applied in the BI tool:
  * Circle the spike at **37** — "The 'Most Random' Number".
  * Arrow to **42** — "Sci-Fi Bias / Hitchhiker's Guide".
  * Highlight the valleys at **10, 50, 90** — "AI avoids round numbers too".

**Keeping a BI-tool chart reproducible (research-grade requirement):** because
the chart lives outside the repo, three artifacts make the finding
self-contained:

1. **The distribution CSV is committed** — it *is* the reproducible data
   artifact; anyone can rebuild the chart in any tool.
2. **`docs/viz/chart_spec.md`** documents the exact chart spec — axes,
   encodings, the reference line, colors, annotations.
3. **`docs/viz/distribution_chart.png`** (high-res screenshot) plus a **public
   Exmergo Viz share link** in the `README.md` make the result viewable with
   zero setup.

---

## **5. Project Roadmap / Milestones**

| Phase | Milestone | Output |
| --- | --- | --- |
| 0 | Repo scaffold: `pyproject.toml`, `uv.lock`, `LICENSE`, `README.md`, `.env.example`, package skeleton. | Cloneable repo, `uv sync` works. |
| 1 | Implement & validate `collect.py` on a small N (e.g. 50). | Verified async pipeline. |
| 2 | Full 10,000-request collection run. | `data/raw/` committed. |
| 3 | Implement `clean.py` + `transform.py` + `stats.py` with tests. | `data/processed/` committed. |
| 4 | Build the bar chart in Exmergo Viz; capture spec + screenshot + link. | `docs/viz/` committed. |
| 5 | Write up findings in `README.md`; finalize SDD. | Publishable research repo. |

---

## **6. Limitations & Threats to Validity**

Documented openly because this repo is meant to be cited.

* **Single model, single provider.** Results describe `gpt-4.1` only and do
  not generalize to other models or providers. A multi-model follow-up is a
  natural extension.
* **Model snapshot drift.** A pinned snapshot may be retired by OpenAI; the
  committed dataset remains valid but exact re-collection may become impossible.
  This is why the raw dataset is committed.
* **Prompt sensitivity.** LLM outputs depend on prompt wording. The chosen
  prompt is one reasonable phrasing; different phrasings could shift the
  distribution. The exact prompt is recorded in `run_metadata.json`.
* **Temperature dependence.** Findings are specific to `temperature = 1.0`. This
  is a deliberate experimental choice, not a universal property of the model.
* **"Randomness" is a sampling artifact.** The model is not a random number
  generator; it samples a learned token distribution. The experiment measures
  that distribution's shape — it does not claim the model is *trying* to be
  random.
* **No human comparison.** This project deliberately compares the model only
  against a uniform distribution. Claims of the form "the AI behaves like
  humans" require a controlled human study and are out of scope; the human-bias
  literature is cited only as motivation ([§1.2](#12-inspiration--credits)).

---

## **7. Open Source & Reproducibility**

* **License:** **MIT** — see `LICENSE`. Permissive reuse for both code and data.
  With no external dataset in the project, there are no third-party data terms
  to track.
* **Two reproduction paths**, both documented in `README.md`:
  1. **Analysis-only (free):** `uv sync` → run `clean` / `transform` / `stats`
     on the *committed* `data/raw/` dataset. No API key, no cost.
  2. **Full re-collection:** add an `OPENAI_API_KEY` to `.env` → run `collect` →
     continue the pipeline. Expected cost and runtime are stated up front.
* **Determinism:** `uv.lock` + `.python-version` pin the environment exactly.
  Data-processing stages are deterministic; only the collection stage is
  inherently stochastic (by design).
* **Contributing:** `CONTRIBUTING.md` describes the `uv`-based workflow and the
  `ruff` / `pytest` / `mypy` checks expected before a pull request.

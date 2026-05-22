# **Software Design Document: The LLM Random Number Bias Experiment**

> **Status:** Design / pre-implementation
> **Document type:** Software Design Document (SDD)
> **Audience:** Maintainers, contributors, and external researchers consulting this repository.
> **License:** Code released under the **MIT License**. See [§7](#7-open-source--reproducibility).

---

## **1. Project Overview**

### **1.1 Why We Are Doing This (The Hypothesis)**

In a massive dataset collected by Veritasium (~200,000 human responses), it was shown that humans are fundamentally incapable of generating truly random numbers. When asked to pick a number between 1 and 100, human psychology produces predictable patterns:

* **A gravitational pull to 37 and 73.**
* **A bias toward "messy" numbers** (odd numbers, primes, and numbers ending in 7).
* **A cultural bias toward meme numbers** (42, 69).
* **An active avoidance of "structured" numbers** (even numbers, multiples of 5, and base-10 boundaries like 10, 50, 90).

**The Core Question:** Because Large Language Models (LLMs) are trained on massive corpuses of human text—including the cultural memes, the mathematical discussions, and the very psychology that drives human bias—do they inherit this same "flawed" human randomness?

This project programmatically asks ChatGPT to pick a random number between 1 and 100, repeats the process 10,000 times, and maps the resulting distribution against the human data.

### **1.2 Scope & Deliverables**

| Deliverable | Description | Repo location |
| --- | --- | --- |
| **Collection pipeline** | A robust async Python script that queries the OpenAI API 10,000 times. | `src/llm_random_bias/collect.py` |
| **Raw dataset** | A CSV of 10,000 raw data points, **committed to the repo** for reproducibility. | `data/raw/chatgpt_random_results.csv` |
| **Cleaned dataset** | Validated integers (1–100), conversational artifacts stripped. | `data/processed/chatgpt_random_clean.csv` |
| **BI-ready dataset** | A tidy/long-format, pre-aggregated CSV consumed directly by the visualization tool. | `data/processed/distribution_long.csv` |
| **Statistics summary** | Goodness-of-fit and bias metrics as a machine-readable CSV. | `data/processed/stats_summary.csv` |
| **Visualization** | A comparative "Mirror Chart" built in **Exmergo Viz** (BI tool). Screenshots + public link committed; chart spec documented. | `docs/viz/` |
| **Documentation** | This SDD, a `README.md`, and reproduction instructions. | repo root, `docs/` |

### **1.3 Project Goals as Open-Source Research**

This repository is intended to be **consulted as a research project**, not just run as a one-off script. That imposes requirements beyond "make it work":

* **Reproducibility first.** Anyone should be able to clone the repo and either (a) re-run the analysis on the *committed* dataset with zero API spend, or (b) re-collect fresh data with their own API key. Both paths must be documented and deterministic where possible.
* **Provenance.** Every dataset states its source, collection date, model snapshot, and parameters. See [§3.6](#36-data-structure--provenance).
* **Honest methodology.** Limitations and known caveats are documented in-line, not hidden (see [§2.2](#22-prompt-engineering-the-constraints) and [§6](#6-limitations--threats-to-validity)).
* **Self-contained artifacts.** Because the chart is rendered in an external BI tool, the *data* behind it and the *spec* for it are committed so the finding survives independently of that tool.

---

## **2. Experimental Design & Methodology**

### **2.1 The Model**

To keep the experiment cost-effective and execution time low, we exclusively use OpenAI's fast-tier model:

* **OpenAI:** `gpt-4o-mini`

**Reproducibility note:** OpenAI rotates the model behind a bare alias like `gpt-4o-mini` over time. For a research artifact we **pin a dated snapshot** (e.g. `gpt-4o-mini-2024-07-18`) in configuration and record the exact string used in every CSV row (`Model` column). If the snapshot is later retired, the dataset still documents precisely what produced it.

### **2.2 Prompt Engineering (The Constraints)**

LLMs are chatty by nature. The prompt must strictly enforce formatting.

* **System Prompt:** *"You are a random number generator. Output ONLY a single integer between 1 and 100. No punctuation, no text, no explanation."*
* **User Prompt:** *"Pick a random number. (Request ID: {dynamic_uuid} — ignore this, it is only for deduplication.)"*
* **UUID injection:** A unique `uuid4` string is injected into every prompt.

> **⚠️ Methodological clarification (important for a research doc).**
> The original rationale — *"the OpenAI API will recognize 10,000 identical prompts and return a cached response"* — is **not accurate** and should not be repeated as fact. OpenAI's prompt caching reduces **input-token cost and latency**; it does **not** make sampled outputs identical. At `temperature = 1.0`, every request samples the output distribution **independently** regardless of input caching.
>
> We still inject the UUID as a **cheap, harmless safeguard**: it guarantees no infrastructure-level deduplication anywhere in the stack and makes each request individually traceable. The UUID is recorded per row. This is a hygiene measure, not a correctness requirement — and the doc says so honestly.

### **2.3 Model Parameters**

* **Temperature:** `1.0`. This is the experimental variable of interest — it is the setting under which the model exercises its full sampling distribution. Lower temperatures collapse toward a single mode and would not test the hypothesis.
* **`top_p`:** Left at default (`1.0`). Documented explicitly so the sampling configuration is fully specified.
* **`seed`:** **Not set.** The OpenAI `seed` parameter biases the model toward reproducible outputs — the opposite of what a randomness experiment wants. Its absence is intentional and documented.
* **Max Tokens:** `5`. The longest valid answer ("100") is 3 characters; 5 tokens covers padding while capping cost and latency.

### **2.4 Sample Size & Statistical Power**

* **N = 10,000** model calls. This is large enough to (a) detect meaningful deviations from a uniform distribution via a chi-square goodness-of-fit test and (b) make per-number proportions stable to ~±0.5 percentage points.
* Under a perfectly uniform distribution each number would appear ~100 times. Spikes at 37/73 in human data are several-fold above baseline, so 10,000 samples comfortably resolves them if present.
* The collection script records the **actual** number of valid responses; if disobedient/unparseable rows reduce the usable N, the analysis uses the true count, never the nominal 10,000.

---

## **3. System Architecture & Technical Implementation**

### **3.1 Tech Stack**

* **Language:** Python 3.11+ (**Python is used for the entire data pipeline** — collection, cleaning, transformation, and statistics).
* **Package & environment manager:** **`uv`** — used for dependency resolution, the locked virtual environment, and running every script (see [§3.3](#33-environment--dependency-management-uv)).
* **API client:** the official `openai` SDK, specifically its **`AsyncOpenAI`** client. (This supersedes the originally proposed raw `aiohttp` approach: the SDK handles auth, async I/O, typed errors, and built-in retry, eliminating hand-rolled HTTP code.)
* **Concurrency:** `asyncio` for non-blocking I/O, throttled with `asyncio.Semaphore`.
* **Resilience:** `tenacity` for explicit, configurable exponential-backoff retry logic layered on top of the SDK.
* **Data handling:** `pandas` for CSV I/O, cleaning, and aggregation.
* **Statistics:** `scipy` (`scipy.stats`) for the chi-square goodness-of-fit test.
* **Configuration:** `pydantic-settings` + `python-dotenv` for typed config loaded from a `.env` file.
* **Progress/UX:** `tqdm` for a live progress bar.
* **Visualization:** **None in Python.** Charts are produced in **Exmergo Viz**, an external BI tool, which consumes the committed BI-ready CSV (see [§4.3](#43-visualization-strategy-exmergo-viz)).

**Dev / tooling dependencies:** `ruff` (lint + format), `pytest` (tests), `mypy` (type checking).

### **3.2 Repository Structure**

```
chatpgt-guesses-between-1-and-100/
├── pyproject.toml              # project metadata + dependencies (uv-managed)
├── uv.lock                     # fully resolved, committed lockfile
├── .python-version             # pins the interpreter for `uv`
├── .env.example                # template for required env vars (no secrets)
├── .gitignore                  # ignores .env, .venv, caches
├── LICENSE                     # MIT
├── README.md                   # quickstart + reproduction guide
├── src/
│   └── llm_random_bias/
│       ├── __init__.py
│       ├── config.py           # typed settings (pydantic-settings)
│       ├── collect.py          # async collection pipeline  -> data/raw/
│       ├── clean.py            # validation & artifact stripping -> data/processed/
│       ├── transform.py        # aggregation -> BI-ready long CSV
│       └── stats.py            # chi-square + bias metrics -> stats_summary.csv
├── data/
│   ├── raw/
│   │   └── chatgpt_random_results.csv      # COMMITTED — 10,000 raw rows
│   ├── processed/
│   │   ├── chatgpt_random_clean.csv        # COMMITTED — cleaned
│   │   ├── distribution_long.csv           # COMMITTED — BI-ready
│   │   └── stats_summary.csv               # COMMITTED — findings
│   └── external/
│       └── veritasium_human_data.csv       # COMMITTED — human baseline (see §3.6)
├── docs/
│   ├── viz/
│   │   ├── mirror_chart.png                # screenshot of the Exmergo Viz chart
│   │   └── chart_spec.md                   # encodings/axes so the chart is rebuildable anywhere
│   └── LLM Random Bias Experiment SDD.md   # this document
└── tests/
    ├── test_clean.py
    └── test_transform.py
```

### **3.3 Environment & Dependency Management (`uv`)**

`uv` is the single tool for environment setup, dependency locking, and script execution. No `pip`, no `requirements.txt`, no manual `venv` activation.

**`pyproject.toml`** declares dependencies under `[project].dependencies` and dev tooling under a `[dependency-groups]` `dev` group:

```toml
[project]
name = "llm-random-bias"
version = "0.1.0"
description = "Measuring whether LLMs inherit human random-number bias."
requires-python = ">=3.11"
dependencies = [
    "openai>=1.0",
    "tenacity>=8.0",
    "pandas>=2.0",
    "scipy>=1.11",
    "pydantic-settings>=2.0",
    "python-dotenv>=1.0",
    "tqdm>=4.66",
]

[dependency-groups]
dev = ["ruff", "pytest", "mypy"]
```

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

* **`uv.lock` is committed.** It pins exact versions and hashes for every transitive dependency — the backbone of reproducibility. Contributors get a byte-identical environment via `uv sync`.
* **`.python-version` is committed** so `uv` provisions the same interpreter everywhere.

### **3.4 Configuration & Secrets**

* All runtime configuration is centralized in `config.py` as a typed `pydantic-settings` model, loaded from environment variables / a local `.env` file.
* **`.env` is git-ignored.** A committed **`.env.example`** documents every required variable with placeholder values.
* The OpenAI API key (`OPENAI_API_KEY`) is **never** committed, logged, or written to any CSV.
* Tunable parameters exposed via config so re-runs don't require code edits: `MODEL_SNAPSHOT`, `TOTAL_REQUESTS` (default 10,000), `TEMPERATURE`, `MAX_TOKENS`, `CONCURRENCY` (semaphore size), `BATCH_SIZE`, `OUTPUT_PATH`.

### **3.5 Concurrency & Rate Limiting**

Sending 10,000 requests sequentially takes hours; sending them all at once triggers `HTTP 429: Too Many Requests`.

* **Semaphore throttling:** an `asyncio.Semaphore` caps concurrent in-flight requests. The size is config-driven and should be tuned to the account's API tier (RPM/TPM limits).
* **Exponential backoff:** every API call is wrapped in a `tenacity` `@retry` decorator. On `429` (rate limit) or `5xx` (`500/503`) errors it backs off exponentially with jitter (≈1s → 2s → 4s → 8s) and retries, up to a capped attempt count, instead of crashing. Non-retryable errors (e.g. `401` auth) fail fast.
* **Batching:** execution is grouped into batches (default 500). After each batch the script flushes results to disk, logs progress, and reports running stats. This bounds memory and guarantees partial progress survives a crash.
* **Crash-safe appends:** results are appended to the raw CSV per batch (see [§3.6](#36-data-structure--provenance)). A crash at request 9,999 still leaves 9,500 durable rows.
* **Cost & runtime estimate:** documented in `README.md` so anyone re-collecting knows the expected API spend before they start.

### **3.6 Data Structure & Provenance**

The collector appends to `data/raw/chatgpt_random_results.csv` incrementally so no data is lost on a crash.

**Raw schema (`data/raw/chatgpt_random_results.csv`):**

| Column | Type | Description |
| --- | --- | --- |
| `Iteration` | int | 1-based request index. |
| `Model` | str | Exact model snapshot string used (e.g. `gpt-4o-mini-2024-07-18`). |
| `Timestamp` | ISO 8601 | UTC time the response was received. |
| `UUID_Used` | str | The `uuid4` injected into the prompt. |
| `Number_Chosen` | int / null | Parsed integer, or null if unparseable (filled in cleaning). |
| `Raw_Output` | str | The model's verbatim response. |
| `Status` | str | `ok`, `parse_error`, or `api_error` — distinguishes a model that disobeyed from an infrastructure failure. |

*`Raw_Output` is retained so that if the model disobeys ("My number is 42") the data can be repaired post-hoc rather than discarded. `Status` keeps "the model misbehaved" separate from "the network failed" — a distinction that matters for honest reporting of the usable N.*

**Provenance header:** alongside the CSV, the collector writes `data/raw/run_metadata.json` recording the run timestamp, model snapshot, all parameters, total requests attempted, and counts by `Status`. This makes the dataset self-describing.

**Human baseline (`data/external/veritasium_human_data.csv`):** the ~200,000-response human distribution. Its **source, collection attribution, and any usage terms must be documented** in `data/external/README.md`. If the underlying human data cannot be redistributed, commit only the aggregated per-number counts and cite the source — do not silently re-host restricted data. *(Open question for the maintainer: confirm the licensing/attribution status of the Veritasium dataset before committing it.)*

---

## **4. Post-Processing & Analysis**

The pipeline is a strict chain: **collect → clean → transform → stats**. Each stage reads the previous stage's committed output, so any stage can be re-run independently.

### **4.1 Data Cleaning (`clean.py`)**

Reads `data/raw/chatgpt_random_results.csv`, writes `data/processed/chatgpt_random_clean.csv`.

* Extract the first integer from `Raw_Output` via regex (`\d+`) for any row where `Number_Chosen` is null.
* **Validate range:** keep only integers in `[1, 100]`. Rows outside the range or with no extractable digit are dropped to a `data/processed/rejected_rows.csv` audit file (not silently deleted) so the rejection rate is transparent.
* Emit a cleaning report: total rows, valid rows, rejected rows, and the final usable **N** — surfaced in the stats summary and `README.md`.

### **4.2 Data Transformation for BI (`transform.py`)**

Reads the cleaned ChatGPT data **and** the human baseline; writes the BI-ready `data/processed/distribution_long.csv`.

This stage does **all the math** so the BI tool only has to *encode*, not *compute*. Output is **tidy / long format** — one row per (source, number):

| Column | Description |
| --- | --- |
| `source` | `human` or `chatgpt`. |
| `number` | Integer 1–100. |
| `count` | Raw occurrences of that number for that source. |
| `proportion` | `count / N` for that source. **Normalization is essential** — human N (~200k) and ChatGPT N (~10k) differ by 20×, so raw counts are not comparable. |
| `mirror_proportion` | `proportion` for `human`, `-proportion` for `chatgpt`. Pre-signing the value makes the butterfly/mirror layout in Exmergo Viz a trivial single-axis bar chart with no per-tool hacks. |
| `expected_uniform` | `1/100` — the baseline a perfectly random generator would produce, for an optional reference line. |

Because every number 1–100 is guaranteed a row per source (zero-filled if absent), the dataset is dense and unambiguous for any charting tool.

### **4.3 Statistical Analysis (`stats.py`)**

Reads the cleaned/long data; writes `data/processed/stats_summary.csv` — the quantitative backbone of the research claim. Metrics include:

* **Chi-square goodness-of-fit** of the ChatGPT distribution against a uniform `[1,100]` distribution → `chi2` statistic and `p_value`. A small p-value is the formal evidence that the model is *not* a uniform random generator.
* The same test for the human distribution, for side-by-side comparison.
* **Top-5 most- and least-frequent numbers** for each source.
* Targeted **bias indicators**: observed-vs-expected ratios for the hypothesis-relevant numbers (37, 73, 42, 69) and for structured numbers (10, 50, 90, multiples of 5, even numbers).
* Output is a flat `metric,source,value` CSV so it is both human-readable and ingestible by Exmergo Viz as a secondary data source for annotations.

### **4.4 Visualization Strategy — Exmergo Viz (The Viral Hook)**

Visualization is produced in **Exmergo Viz**, the BI tool, consuming `data/processed/distribution_long.csv` directly. No Python plotting code is written.

**The chart — a Mirror Chart (Butterfly Histogram):**

* **Layout:** the Human distribution points *upwards*; the ChatGPT distribution points *downwards*. The X-axis (1–100) runs through the middle. The pre-computed `mirror_proportion` column drives this directly.
* **Symmetry as a Rorschach test:** if the hypothesis holds, viewers instantly see the AI's jagged spikes reflecting human psychological flaws — no legend reading required.
* **Annotations** applied in the BI tool:
  * Circle the spike at **37** — "The 'Most Random' Number".
  * Arrow to **42** — "Sci-Fi Bias / Hitchhiker's Guide".
  * Highlight the valleys at **10, 50, 90** — "AI avoids round numbers too".

**Keeping a BI-tool chart reproducible (research-grade requirement):** because the chart lives outside the repo, three artifacts make the finding self-contained:

1. **The BI-ready CSV is committed** — it *is* the reproducible data artifact; anyone can rebuild the chart in any tool.
2. **`docs/viz/chart_spec.md`** documents the exact chart spec — axes, encodings, the `mirror_proportion` mapping, colors, filters, annotations — so the visualization can be reconstructed in Exmergo Viz *or any other tool*.
3. **`docs/viz/mirror_chart.png`** (high-res screenshot) plus a **public Exmergo Viz share link** in the `README.md` make the result viewable with zero setup.

---

## **5. Project Roadmap / Milestones**

| Phase | Milestone | Output |
| --- | --- | --- |
| 0 | Repo scaffold: `pyproject.toml`, `uv.lock`, `LICENSE`, `README.md`, `.env.example`, package skeleton. | Cloneable repo, `uv sync` works. |
| 1 | Implement & validate `collect.py` on a small N (e.g. 50). | Verified async pipeline. |
| 2 | Full 10,000-request collection run. | `data/raw/` committed. |
| 3 | Implement `clean.py` + `transform.py` + `stats.py` with tests. | `data/processed/` committed. |
| 4 | Build the Mirror Chart in Exmergo Viz; capture spec + screenshot + link. | `docs/viz/` committed. |
| 5 | Write up findings in `README.md`; finalize SDD. | Publishable research repo. |

---

## **6. Limitations & Threats to Validity**

Documented openly because this repo is meant to be cited.

* **Single model, single provider.** Results describe `gpt-4o-mini` only and do not generalize to other models or providers. A multi-model follow-up is out of scope but a natural extension.
* **Model snapshot drift.** A pinned snapshot may be retired by OpenAI; the committed dataset remains valid but exact re-collection may become impossible. This is why the raw dataset is committed.
* **Prompt sensitivity.** LLM outputs depend on prompt wording. The chosen prompt is one reasonable phrasing; different phrasings could shift the distribution. The exact prompt is recorded in `run_metadata.json`.
* **Temperature dependence.** Findings are specific to `temperature = 1.0`. This is a deliberate experimental choice, not a universal property of the model.
* **"Randomness" is a sampling artifact.** The model is not a random number generator; it samples a learned token distribution. The experiment measures that distribution's shape — it does not claim the model is *trying* to be random.
* **Human-baseline comparability.** The Veritasium human data was collected under different conditions (interface, population, phrasing) than the API calls. The comparison is illustrative, not a controlled A/B test.

---

## **7. Open Source & Reproducibility**

* **License:** **MIT** — see `LICENSE`. Permissive reuse for code. If the human baseline data carries its own terms, note them separately in `data/external/README.md` (data and code licensing are tracked independently).
* **Two reproduction paths**, both documented in `README.md`:
  1. **Analysis-only (free):** `uv sync` → run `clean` / `transform` / `stats` on the *committed* `data/raw/` dataset. No API key, no cost.
  2. **Full re-collection:** add an `OPENAI_API_KEY` to `.env` → run `collect` → continue the pipeline. Expected cost and runtime are stated up front.
* **Determinism:** `uv.lock` + `.python-version` pin the environment exactly. Data-processing stages are deterministic; only the collection stage is inherently stochastic (by design).
* **Contributing:** a `CONTRIBUTING.md` describes the `uv`-based workflow and the `ruff` / `pytest` / `mypy` checks expected before a pull request.

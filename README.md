# ChatGPT Guesses Between 1 and 100

Ask a person to "pick a random number between 1 and 100" and they are
remarkably predictable — answers cluster on 37 and 73, on "messy" numbers, and
on memes like 42, while round numbers are quietly avoided. A true random
generator would instead produce a flat, **uniform** distribution.

**This project asks `gpt-4o-mini` the same question 10,000 times** and
characterizes the distribution it produces, measured against a uniform baseline.
Does an LLM — trained on human text — behave like a fair die, or does it inherit
the lumpy human pattern?

Full design and methodology: [`docs/LLM Random Bias Experiment SDD.md`](docs/LLM%20Random%20Bias%20Experiment%20SDD.md).

## Inspiration

This experiment is an LLM-focused follow-up to two well-known explorations of
*human* number-picking bias. No data from either is used here — they motivated
the question:

- r/dataisbeautiful — ["[OC] I asked 100 people to pick a number between 1 and 100"](https://www.reddit.com/r/dataisbeautiful/comments/iiafkd/oc_i_asked_100_people_to_pick_a_number_between/)
- Veritasium — [video on why humans are bad at picking random numbers](https://www.youtube.com/watch?v=d6iQrh2TK98)

## The pipeline

`collect → clean → transform → stats`. Each stage reads the previous stage's
committed CSV, so any stage can be re-run on its own.

| Stage | Module | Output |
| --- | --- | --- |
| Collect | `llm_random_bias.collect` | `data/raw/chatgpt_random_results.csv` |
| Clean | `llm_random_bias.clean` | `data/processed/chatgpt_random_clean.csv` |
| Transform | `llm_random_bias.transform` | `data/processed/distribution.csv` |
| Stats | `llm_random_bias.stats` | `data/processed/stats_summary.csv` |

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for everything.

```sh
uv sync
```

## Path 1 — Analysis only (free, no API key)

The raw dataset is committed to this repo, so you can reproduce the entire
analysis without spending a cent:

```sh
uv run python -m llm_random_bias.clean
uv run python -m llm_random_bias.transform
uv run python -m llm_random_bias.stats
```

## Path 2 — Fresh data collection (needs an OpenAI API key)

```sh
cp .env.example .env          # then edit .env and add your OPENAI_API_KEY
uv run python -m llm_random_bias.collect
# then run clean / transform / stats as in Path 1
```

**Cost & runtime:** ~10,000 short calls to `gpt-4o-mini` cost well under
US$1 and finish in a few minutes at the default concurrency. The collector
refuses to overwrite an existing raw CSV — delete it first to re-collect.

## Visualization

The distribution bar chart is built in **Exmergo Viz** (a BI tool) directly from
`data/processed/distribution.csv`. The reproducible artifacts live in
[`docs/viz/`](docs/viz/): the chart specification ([`chart_spec.md`](docs/viz/chart_spec.md))
and screenshots. No Python plotting code is used — all *data* work is Python;
the BI tool is purely a rendering layer.

## Development

```sh
uv run ruff check .
uv run ruff format .
uv run mypy src
uv run pytest
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT — see [`LICENSE`](LICENSE).

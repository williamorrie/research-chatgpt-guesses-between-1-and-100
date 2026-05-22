# Distribution Bar Chart — specification

This document specifies the visualization precisely enough to rebuild it in
**Exmergo Viz** or any other tool. It is the reproducibility contract for a
chart that lives outside the repo.

## Data source

`data/processed/distribution.csv` (produced by `llm_random_bias.transform`).

Columns: `number`, `count`, `proportion`, `expected_uniform`.

## Chart type

Vertical bar chart / histogram — the model's number distribution.

| Channel | Field | Notes |
| --- | --- | --- |
| X axis | `number` | Integer 1–100, ascending. |
| Y axis | `proportion` | Share of responses for each number (use `count` for raw scale). |
| Tooltip | `count`, `proportion` | Show both raw count and normalized share. |

## Reference line

Plot `expected_uniform` (= 0.01) as a horizontal line. It marks what a perfectly
uniform random generator would produce: bars **above** the line are over-picked
numbers, bars **below** are avoided. This single line is the whole comparison —
no external dataset required.

## Annotations

- Circle the spike at **37** — "The 'Most Random' Number".
- Arrow to **42** — "Sci-Fi Bias / Hitchhiker's Guide".
- Highlight the valleys at **10, 50, 90** — "AI avoids round numbers too".

## Published artifacts

- `distribution_chart.png` — high-resolution screenshot (add after building).
- Public Exmergo Viz share link — add to the repo `README.md`.

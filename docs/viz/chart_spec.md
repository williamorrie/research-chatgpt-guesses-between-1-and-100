# Mirror Chart — specification

This document specifies the visualization precisely enough to rebuild it in
**Exmergo Viz** or any other tool. It is the reproducibility contract for a
chart that lives outside the repo.

## Data source

`data/processed/distribution_long.csv` (produced by `llm_random_bias.transform`).

Columns: `source`, `number`, `count`, `proportion`, `mirror_proportion`,
`expected_uniform`.

## Chart type

Butterfly / mirror histogram — a diverging bar chart.

| Channel | Field | Notes |
| --- | --- | --- |
| X axis | `number` | Integer 1–100, ascending, runs through the centre. |
| Y axis | `mirror_proportion` | Diverging axis centred on 0. Already signed: `human` is positive (bars up), `chatgpt` is negative (bars down). |
| Color  | `source` | Two-color categorical: one for `human`, one for `chatgpt`. |
| Tooltip | `count`, `proportion` | Show raw count and normalized proportion. |

Normalization matters: human N (~200k) and ChatGPT N (~10k) differ ~20×, so the
chart is driven by `proportion` / `mirror_proportion`, never raw `count`.

## Optional reference

Plot `expected_uniform` (= 0.01) as a horizontal reference line on each half to
mark what a perfectly uniform generator would produce.

## Annotations

- Circle the spike at **37** — "The 'Most Random' Number".
- Arrow to **42** — "Sci-Fi Bias / Hitchhiker's Guide".
- Highlight the valleys at **10, 50, 90** — "AI avoids round numbers too".

## Published artifacts

- `mirror_chart.png` — high-resolution screenshot (add after building).
- Public Exmergo Viz share link — add to the repo `README.md`.

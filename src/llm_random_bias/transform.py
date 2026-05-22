"""Stage 3 — transform cleaned data into a tidy, BI-ready distribution table.

This stage does the aggregation so the BI tool (Exmergo Viz) only has to
*encode*, not *compute*. The output is dense — every number 1-100 has exactly
one row — and ready to drive a histogram / bar chart directly.

Run with:  uv run python -m llm_random_bias.transform
"""

import pandas as pd

from llm_random_bias.config import settings

NUMBERS = range(1, 101)
EXPECTED_UNIFORM = 1 / 100


def build_distribution(counts: pd.Series) -> pd.DataFrame:
    """Build the dense distribution table from per-number counts.

    `expected_uniform` is the proportion a perfectly uniform generator would
    produce for each number — the reference line for the bar chart.
    """
    counts = counts.reindex(NUMBERS, fill_value=0).astype(int)
    total = int(counts.sum())
    proportion = counts / total if total else counts.astype(float)
    return pd.DataFrame(
        {
            "number": list(NUMBERS),
            "count": counts.to_numpy(),
            "proportion": proportion.to_numpy(),
            "expected_uniform": EXPECTED_UNIFORM,
        }
    )


def main() -> None:
    clean_path = settings.clean_csv_path
    if not clean_path.exists():
        raise SystemExit(f"Cleaned dataset not found: {clean_path}. Run clean first.")

    clean_df = pd.read_csv(clean_path)
    dist = build_distribution(clean_df["Number_Chosen"].value_counts())

    settings.distribution_csv_path.parent.mkdir(parents=True, exist_ok=True)
    dist.to_csv(settings.distribution_csv_path, index=False)
    print(f"Wrote {len(dist)} rows -> {settings.distribution_csv_path}")


if __name__ == "__main__":
    main()

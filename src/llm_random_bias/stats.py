"""Stage 4 — statistical analysis.

Produces `stats_summary.csv`, the quantitative backbone of the research claim:
a chi-square goodness-of-fit test against a uniform distribution, plus targeted
bias indicators for the hypothesis-relevant numbers.

Run with:  uv run python -m llm_random_bias.stats
"""

import pandas as pd
from scipy.stats import chisquare

from llm_random_bias.config import settings

NUMBERS = range(1, 101)
# Numbers the hypothesis predicts humans over-pick ("messy"/meme numbers).
HYPOTHESIS_NUMBERS = [37, 73, 42, 69]
# Structured numbers the hypothesis predicts humans avoid.
STRUCTURED_NUMBERS = [10, 50, 90]


def chi_square_uniform(counts: pd.Series) -> tuple[float, float]:
    """Chi-square goodness-of-fit of `counts` against a uniform [1,100] dist."""
    counts = counts.reindex(NUMBERS, fill_value=0)
    total = float(counts.sum())
    expected = [total / 100] * 100
    result = chisquare(f_obs=counts.to_numpy(), f_exp=expected)
    return float(result.statistic), float(result.pvalue)


def metrics_for(counts: pd.Series, source: str) -> list[dict]:
    """Compute the full metric set for one source as flat metric/source/value rows."""
    counts = counts.reindex(NUMBERS, fill_value=0).astype(int)
    total = int(counts.sum())
    chi2, pvalue = chi_square_uniform(counts)
    expected = total / 100 if total else 0.0

    rows = [
        {"metric": "sample_size", "source": source, "value": total},
        {"metric": "chi2_vs_uniform", "source": source, "value": round(chi2, 4)},
        {"metric": "p_value_vs_uniform", "source": source, "value": pvalue},
    ]

    top5 = counts.sort_values(ascending=False).head(5)
    bottom5 = counts.sort_values().head(5)
    rows.append(
        {
            "metric": "top5_numbers",
            "source": source,
            "value": ", ".join(str(n) for n in top5.index),
        }
    )
    rows.append(
        {
            "metric": "bottom5_numbers",
            "source": source,
            "value": ", ".join(str(n) for n in bottom5.index),
        }
    )

    # Observed-vs-expected ratio: >1 means over-picked, <1 means avoided.
    for n in HYPOTHESIS_NUMBERS + STRUCTURED_NUMBERS:
        ratio = counts[n] / expected if expected else 0.0
        rows.append(
            {"metric": f"obs_vs_expected_{n}", "source": source, "value": round(ratio, 3)}
        )
    return rows


def main() -> None:
    clean_path = settings.clean_csv_path
    if not clean_path.exists():
        raise SystemExit(f"Cleaned dataset not found: {clean_path}. Run clean first.")

    clean_df = pd.read_csv(clean_path)
    rows = metrics_for(clean_df["Number_Chosen"].value_counts(), "chatgpt")

    human_path = settings.human_csv_path
    if human_path.exists():
        human_df = pd.read_csv(human_path)
        human_counts = human_df.set_index("number")["count"]
        rows += metrics_for(human_counts, "human")
    else:
        print(f"WARNING: human baseline not found at {human_path}; chatgpt only.")

    summary = pd.DataFrame(rows, columns=["metric", "source", "value"])
    settings.stats_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(settings.stats_csv_path, index=False)

    print(summary.to_string(index=False))
    print(f"\nWrote {len(summary)} metrics -> {settings.stats_csv_path}")


if __name__ == "__main__":
    main()

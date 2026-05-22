"""Stage 3 — transform cleaned data into a tidy, BI-ready long-format dataset.

This stage does all the math so the BI tool (Exmergo Viz) only has to *encode*,
not *compute*. The output is dense (every number 1-100 has a row per source) and
carries a pre-signed `mirror_proportion` column so the butterfly/mirror chart is
a trivial single-axis bar chart in any tool.

Run with:  uv run python -m llm_random_bias.transform
"""

import pandas as pd

from llm_random_bias.config import settings

NUMBERS = range(1, 101)
EXPECTED_UNIFORM = 1 / 100


def build_distribution(counts: pd.Series, source: str) -> pd.DataFrame:
    """Build the long-format distribution for one source from per-number counts.

    `source` must be "human" or "chatgpt"; the ChatGPT side is signed negative
    so it renders downward in the mirror chart.
    """
    counts = counts.reindex(NUMBERS, fill_value=0).astype(int)
    total = int(counts.sum())
    proportion = counts / total if total else counts.astype(float)
    sign = 1.0 if source == "human" else -1.0
    return pd.DataFrame(
        {
            "source": source,
            "number": list(NUMBERS),
            "count": counts.to_numpy(),
            "proportion": proportion.to_numpy(),
            "mirror_proportion": proportion.to_numpy() * sign,
            "expected_uniform": EXPECTED_UNIFORM,
        }
    )


def main() -> None:
    clean_path = settings.clean_csv_path
    if not clean_path.exists():
        raise SystemExit(f"Cleaned dataset not found: {clean_path}. Run clean first.")

    clean_df = pd.read_csv(clean_path)
    frames = [build_distribution(clean_df["Number_Chosen"].value_counts(), "chatgpt")]

    human_path = settings.human_csv_path
    if human_path.exists():
        human_df = pd.read_csv(human_path)
        human_counts = human_df.set_index("number")["count"]
        frames.append(build_distribution(human_counts, "human"))
    else:
        print(
            f"WARNING: human baseline not found at {human_path}.\n"
            "         Emitting the ChatGPT distribution only. See "
            "data/external/README.md for the expected file."
        )

    long_df = pd.concat(frames, ignore_index=True)
    settings.long_csv_path.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(settings.long_csv_path, index=False)
    print(f"Wrote {len(long_df)} rows -> {settings.long_csv_path}")


if __name__ == "__main__":
    main()

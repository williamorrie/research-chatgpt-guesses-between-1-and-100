"""Stage 2 — data cleaning.

Re-parses every raw response, validates the number is in [1, 100], and splits
the data into a cleaned dataset and an auditable `rejected_rows.csv`. Nothing is
silently dropped — the rejection rate is reported.

Run with:  uv run python -m llm_random_bias.clean
"""

import re

import pandas as pd

from llm_random_bias.config import settings

_FIRST_INT = re.compile(r"\d+")


def extract_number(raw: object) -> int | None:
    """Extract the first integer in [1, 100] from a raw model response.

    Handles a disobedient model that replies e.g. "My number is 42". Returns
    None when there is no digit or the value is out of range.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    match = _FIRST_INT.search(str(raw))
    if not match:
        return None
    value = int(match.group())
    return value if 1 <= value <= 100 else None


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a raw dataframe into (valid_rows, rejected_rows)."""
    df = df.copy()
    df["Number_Chosen"] = df["Raw_Output"].map(extract_number)
    # An infrastructure failure is never a valid data point, even if its error
    # text happens to contain a number in range.
    if "Status" in df.columns:
        df.loc[df["Status"] == "api_error", "Number_Chosen"] = None

    valid = df[df["Number_Chosen"].notna()].copy()
    valid["Number_Chosen"] = valid["Number_Chosen"].astype(int)
    rejected = df[df["Number_Chosen"].isna()].copy()
    return valid, rejected


def main() -> None:
    raw_path = settings.raw_csv_path
    if not raw_path.exists():
        raise SystemExit(f"Raw dataset not found: {raw_path}. Run the collector first.")

    df = pd.read_csv(raw_path)
    valid, rejected = clean(df)

    settings.clean_csv_path.parent.mkdir(parents=True, exist_ok=True)
    valid.to_csv(settings.clean_csv_path, index=False)
    rejected.to_csv(settings.rejected_csv_path, index=False)

    total = len(df)
    print("Cleaning report")
    print(f"  total rows:     {total}")
    print(f"  valid rows:     {len(valid)}")
    print(f"  rejected rows:  {len(rejected)}")
    if total:
        print(f"  rejection rate: {len(rejected) / total:.2%}")
    print(f"  -> {settings.clean_csv_path}")
    print(f"  -> {settings.rejected_csv_path}")


if __name__ == "__main__":
    main()

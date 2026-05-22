"""End-to-end integration test for the clean -> transform -> stats chain."""

import csv

import pandas as pd

from llm_random_bias import clean, stats, transform
from llm_random_bias.config import settings

RAW_FIELDS = [
    "Iteration",
    "Model",
    "Timestamp",
    "UUID_Used",
    "Number_Chosen",
    "Raw_Output",
    "Status",
]


def _row(iteration, raw_output, status, number=""):
    return {
        "Iteration": iteration,
        "Model": "test-model",
        "Timestamp": "2026-01-01T00:00:00+00:00",
        "UUID_Used": f"uuid-{iteration}",
        "Number_Chosen": number,
        "Raw_Output": raw_output,
        "Status": status,
    }


def _write_synthetic_raw(path):
    rows = []
    # 15 well-behaved responses.
    for i, n in enumerate([37, 37, 73, 42, 5, 5, 5, 88, 99, 1, 100, 50, 23, 61, 7]):
        rows.append(_row(i + 1, str(n), "ok", number=n))
    # 1 disobedient response — must still be recovered as 42.
    rows.append(_row(16, "My number is 42", "ok"))
    # 1 infrastructure failure — must be rejected.
    rows.append(_row(17, "RateLimitError: 429", "api_error"))
    # 1 out-of-range response — must be rejected.
    rows.append(_row(18, "250", "parse_error"))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    cleaned = tmp_path / "clean.csv"
    rejected = tmp_path / "rejected.csv"
    distribution = tmp_path / "distribution.csv"
    summary = tmp_path / "stats.csv"

    monkeypatch.setattr(settings, "raw_csv_path", raw)
    monkeypatch.setattr(settings, "clean_csv_path", cleaned)
    monkeypatch.setattr(settings, "rejected_csv_path", rejected)
    monkeypatch.setattr(settings, "distribution_csv_path", distribution)
    monkeypatch.setattr(settings, "stats_csv_path", summary)

    _write_synthetic_raw(raw)

    clean.main()
    transform.main()
    stats.main()

    clean_df = pd.read_csv(cleaned)
    rejected_df = pd.read_csv(rejected)
    dist_df = pd.read_csv(distribution)
    stats_df = pd.read_csv(summary)

    # 15 well-behaved + 1 recovered disobedient = 16 valid.
    assert len(clean_df) == 16
    # api_error + out-of-range = 2 rejected.
    assert len(rejected_df) == 2
    # The disobedient "My number is 42" must be recovered.
    assert 42 in set(clean_df["Number_Chosen"])
    # The distribution table is dense and conserves the valid count.
    assert len(dist_df) == 100
    assert dist_df["count"].sum() == 16
    # Stats sample size matches the valid count.
    sample_size = stats_df.loc[stats_df["metric"] == "sample_size", "value"].iloc[0]
    assert int(sample_size) == 16

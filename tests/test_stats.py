"""Tests for the statistical analysis stage."""

import pandas as pd

from llm_random_bias.stats import build_metrics, chi_square_uniform


def test_chi_square_flat_distribution():
    """A perfectly uniform distribution should not deviate from uniform."""
    flat = pd.Series({n: 100 for n in range(1, 101)})
    chi2, pvalue = chi_square_uniform(flat)
    assert chi2 == 0.0
    assert pvalue == 1.0


def test_chi_square_detects_skew():
    """A heavily skewed distribution should be flagged as non-uniform."""
    skewed = pd.Series({37: 10_000})
    _, pvalue = chi_square_uniform(skewed)
    assert pvalue < 0.05


def test_chi_square_zero_sample_is_safe():
    """An empty input must not produce nan."""
    chi2, pvalue = chi_square_uniform(pd.Series(dtype=int))
    assert chi2 == 0.0
    assert pvalue == 1.0


def test_build_metrics_has_expected_keys():
    metrics = {row["metric"] for row in build_metrics(pd.Series({37: 50}))}
    expected = {
        "sample_size",
        "chi2_vs_uniform",
        "p_value_vs_uniform",
        "top5_numbers",
        "bottom5_numbers",
        "obs_vs_expected_37",
        "obs_vs_expected_10",
    }
    assert expected <= metrics


def test_build_metrics_sample_size():
    rows = build_metrics(pd.Series({37: 30, 42: 20}))
    sample_size = next(r["value"] for r in rows if r["metric"] == "sample_size")
    assert sample_size == 50


def test_obs_vs_expected_flags_overpicked_number():
    """37 carrying most of the mass must show an over/expected ratio above 1."""
    counts = pd.Series({37: 500, 1: 5})
    ratio = next(
        r["value"] for r in build_metrics(counts) if r["metric"] == "obs_vs_expected_37"
    )
    assert ratio > 1

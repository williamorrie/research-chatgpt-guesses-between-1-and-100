"""Tests for the BI-ready distribution transformation."""

import pandas as pd
import pytest

from llm_random_bias.transform import EXPECTED_UNIFORM, build_distribution


def test_distribution_is_dense():
    """Every number 1-100 gets a row, even with sparse input."""
    df = build_distribution(pd.Series({37: 3, 42: 1}))
    assert len(df) == 100
    assert sorted(df["number"]) == list(range(1, 101))


def test_counts_are_preserved():
    df = build_distribution(pd.Series({37: 3, 42: 1})).set_index("number")
    assert df.loc[37, "count"] == 3
    assert df.loc[42, "count"] == 1
    assert df.loc[50, "count"] == 0


def test_proportions_are_normalized():
    df = build_distribution(pd.Series({37: 3, 42: 1}))
    assert df["proportion"].sum() == pytest.approx(1.0)


def test_expected_uniform_reference():
    df = build_distribution(pd.Series({37: 3}))
    assert (df["expected_uniform"] == EXPECTED_UNIFORM).all()


def test_empty_input_does_not_crash():
    df = build_distribution(pd.Series(dtype=int))
    assert len(df) == 100
    assert df["count"].sum() == 0

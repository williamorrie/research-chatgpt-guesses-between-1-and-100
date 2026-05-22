"""Tests for the BI-ready long-format transformation."""

import pandas as pd
import pytest

from llm_random_bias.transform import build_distribution


def test_distribution_is_dense():
    """Every number 1-100 gets a row, even with sparse input."""
    df = build_distribution(pd.Series({37: 3, 42: 1}), "chatgpt")
    assert len(df) == 100
    assert sorted(df["number"]) == list(range(1, 101))


def test_proportions_are_normalized():
    df = build_distribution(pd.Series({37: 3, 42: 1}), "chatgpt")
    assert df["proportion"].sum() == pytest.approx(1.0)


def test_chatgpt_mirror_is_negative():
    df = build_distribution(pd.Series({37: 3}), "chatgpt")
    assert (df["mirror_proportion"] <= 0).all()


def test_human_mirror_is_positive():
    df = build_distribution(pd.Series({50: 10}), "human")
    assert (df["mirror_proportion"] >= 0).all()


def test_empty_input_does_not_crash():
    df = build_distribution(pd.Series(dtype=int), "chatgpt")
    assert len(df) == 100
    assert df["count"].sum() == 0

"""Tests for response parsing in the cleaning stage."""

from llm_random_bias.clean import extract_number


def test_extracts_plain_integer():
    assert extract_number("37") == 37


def test_extracts_from_disobedient_response():
    assert extract_number("My number is 42") == 42
    assert extract_number(" 73\n") == 73


def test_accepts_range_boundaries():
    assert extract_number("1") == 1
    assert extract_number("100") == 100


def test_rejects_out_of_range():
    assert extract_number("0") is None
    assert extract_number("101") is None


def test_rejects_missing_or_non_numeric():
    assert extract_number("") is None
    assert extract_number("forty-two") is None
    assert extract_number(None) is None

"""Tests for raw-response parsing in the collection stage."""

from llm_random_bias.collect import _parse


def test_parse_plain_integer():
    assert _parse("37") == (37, "ok")


def test_parse_disobedient_response():
    assert _parse("My number is 42") == (42, "ok")


def test_parse_out_of_range():
    assert _parse("200") == (None, "parse_error")


def test_parse_no_digit():
    assert _parse("abc") == (None, "parse_error")

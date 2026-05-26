"""Tests for raw-response parsing in the collection stage."""

import pytest

from llm_random_bias.collect import _active_model, _collect_one, _parse, _preflight, _request_number
from llm_random_bias.config import settings


def test_parse_plain_integer():
    assert _parse("37") == (37, "ok")


def test_parse_disobedient_response():
    assert _parse("My number is 42") == (42, "ok")


def test_parse_out_of_range():
    assert _parse("200") == (None, "parse_error")


def test_parse_no_digit():
    assert _parse("abc") == (None, "parse_error")


def test_active_model_provider_default(monkeypatch):
    monkeypatch.setattr(settings, "model_snapshot", "")
    monkeypatch.setattr(settings, "provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:7b")
    assert _active_model() == "qwen2.5:7b"


def test_active_model_model_snapshot_override(monkeypatch):
    monkeypatch.setattr(settings, "model_snapshot", "override-model")
    monkeypatch.setattr(settings, "provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:7b")
    assert _active_model() == "override-model"


def test_request_number_ollama(monkeypatch):
    monkeypatch.setattr(settings, "model_snapshot", "")
    monkeypatch.setattr(settings, "provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:7b")
    monkeypatch.setattr(settings, "ollama_base_url", "http://localhost:11434")
    monkeypatch.setattr(settings, "temperature", 1.0)
    monkeypatch.setattr(settings, "max_output_tokens", 16)

    captured = {}

    def fake_json_request(url, payload, *, headers=None, timeout=60):
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        return {"message": {"content": "37"}}

    monkeypatch.setattr("llm_random_bias.collect._json_request", fake_json_request)

    assert _request_number("req-1") == "37"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["model"] == "qwen2.5:7b"
    assert captured["payload"]["stream"] is False
    assert captured["headers"] is None


def test_request_number_openrouter(monkeypatch):
    monkeypatch.setattr(settings, "model_snapshot", "")
    monkeypatch.setattr(settings, "provider", "openrouter")
    monkeypatch.setattr(settings, "openrouter_model", "deepseek/deepseek-v4-flash:free")
    monkeypatch.setattr(settings, "openrouter_base_url", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(settings, "openrouter_api_key", "key")
    monkeypatch.setattr(settings, "temperature", 1.0)
    monkeypatch.setattr(settings, "max_output_tokens", 16)

    captured = {}

    def fake_json_request(url, payload, *, headers=None, timeout=60):
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        return {"choices": [{"message": {"content": "42"}}]}

    monkeypatch.setattr("llm_random_bias.collect._json_request", fake_json_request)

    assert _request_number("req-2") == "42"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["payload"]["model"] == "deepseek/deepseek-v4-flash:free"
    assert captured["headers"] == {"Authorization": "Bearer key"}


def test_collect_one_marks_api_error(monkeypatch):
    monkeypatch.setattr(settings, "model_snapshot", "")
    monkeypatch.setattr(settings, "provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:7b")

    def boom(_request_id):
        raise RuntimeError("boom")

    monkeypatch.setattr("llm_random_bias.collect._request_number", boom)

    row = _collect_one(1)
    assert row["Status"] == "api_error"
    assert row["Number_Chosen"] == ""
    assert "RuntimeError: boom" in row["Raw_Output"]


def test_preflight_openrouter_requires_key(monkeypatch):
    monkeypatch.setattr(settings, "provider", "openrouter")
    monkeypatch.setattr(settings, "openrouter_api_key", "")
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY is not set"):
        _preflight()


def test_preflight_ollama_model_missing(monkeypatch):
    monkeypatch.setattr(settings, "model_snapshot", "")
    monkeypatch.setattr(settings, "provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:7b")
    monkeypatch.setattr(settings, "ollama_base_url", "http://localhost:11434")

    def fake_json_get(_url, *, timeout=30):
        return {"models": [{"name": "other-model"}]}

    monkeypatch.setattr("llm_random_bias.collect._json_get", fake_json_get)
    with pytest.raises(SystemExit, match="not found"):
        _preflight()

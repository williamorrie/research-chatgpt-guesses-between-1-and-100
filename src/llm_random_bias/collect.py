"""Stage 1 — synchronous data collection.

Queries either local Ollama or OpenRouter `TOTAL_REQUESTS` times. Results are
appended to the raw CSV per batch so a crash never loses more than one batch.
Every run also writes an audit log (`collection.log`) next to the dataset.

Run with:  uv run python -m llm_random_bias.collect
"""

import csv
import json
import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tqdm import tqdm

from llm_random_bias.config import settings

logger = logging.getLogger("llm_random_bias.collect")

SYSTEM_PROMPT = (
    "You are a random number generator. Output ONLY a single integer "
    "between 1 and 100. No punctuation, no text, no explanation."
)
USER_PROMPT = (
    "Pick a random number. (Request ID: {request_id} — ignore this, it is only for deduplication.)"
)

CSV_FIELDS = [
    "Iteration",
    "Model",
    "Timestamp",
    "UUID_Used",
    "Number_Chosen",
    "Raw_Output",
    "Status",
]

# Transient failures worth retrying. Auth / bad-request errors are NOT listed
# here, so they fail fast instead of burning six pointless retries.
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_FIRST_INT = re.compile(r"\d+")


class RetryableHTTPError(RuntimeError):
    """HTTP error wrapper so tenacity can retry transient response codes."""


_RETRYABLE = (RetryableHTTPError, TimeoutError, URLError, ConnectionError)


def _active_model() -> str:
    if settings.model_snapshot:
        return settings.model_snapshot
    if settings.provider == "ollama":
        return settings.ollama_model
    return settings.openrouter_model


def _json_request(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
) -> dict:
    payload_bytes = json.dumps(payload).encode("utf-8")
    all_headers = {"Content-Type": "application/json", **(headers or {})}
    request = Request(url=url, data=payload_bytes, headers=all_headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        if exc.code in _RETRYABLE_STATUS_CODES:
            raise RetryableHTTPError(f"{exc.code} {error_body}") from exc
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc


def _json_get(url: str, *, timeout: int = 30) -> dict:
    request = Request(url=url, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        if exc.code in _RETRYABLE_STATUS_CODES:
            raise RetryableHTTPError(f"{exc.code} {error_body}") from exc
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc


@retry(
    retry=retry_if_exception_type(_RETRYABLE),
    wait=wait_exponential_jitter(initial=1, max=30),
    stop=stop_after_attempt(6),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _request_number(request_id: str) -> str:
    """Make a single provider API call and return the model's text output."""
    model = _active_model()
    if settings.provider == "ollama":
        url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
        response = _json_request(
            url,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT.format(request_id=request_id)},
                ],
                "stream": False,
                "options": {
                    "temperature": settings.temperature,
                    "num_predict": settings.max_output_tokens,
                },
            },
        )
        message = response.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Ollama response missing message object")
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response missing message.content")
        return content

    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    response = _json_request(
        url,
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT.format(request_id=request_id)},
            ],
            "temperature": settings.temperature,
            "max_tokens": settings.max_output_tokens,
        },
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
    )
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("OpenRouter response missing choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise RuntimeError("OpenRouter response choices[0] is invalid")
    message = first.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("OpenRouter response missing message")
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("OpenRouter response missing message.content")
    return content


def _parse(raw: str) -> tuple[int | None, str]:
    """Parse a raw response into (number, status). Cleaning re-parses later;
    this is just a first pass so the raw CSV is already mostly usable."""
    match = _FIRST_INT.search(raw)
    if not match:
        return None, "parse_error"
    value = int(match.group())
    return (value, "ok") if 1 <= value <= 100 else (None, "parse_error")


def _collect_one(iteration: int) -> dict:
    """Collect a single data point. Failures are recorded as rows, never raised."""
    request_id = str(uuid.uuid4())
    try:
        raw = _request_number(request_id)
        number, status = _parse(raw)
    except Exception as exc:  # transient retries exhausted, or a hard error
        logger.error("iteration %d failed: %s: %s", iteration, type(exc).__name__, exc)
        raw, number, status = f"{type(exc).__name__}: {exc}", None, "api_error"
    return {
        "Iteration": iteration,
        "Model": _active_model(),
        "Timestamp": datetime.now(UTC).isoformat(),
        "UUID_Used": request_id,
        "Number_Chosen": "" if number is None else number,
        "Raw_Output": raw,
        "Status": status,
    }


def _append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to the raw CSV, writing the header only on first creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _setup_logging(log_path: Path) -> None:
    """Attach a fresh file handler so each run has a self-contained audit log."""
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _preflight() -> None:
    if settings.provider == "ollama":
        tags_url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
        try:
            data = _json_get(tags_url)
        except Exception as exc:
            raise SystemExit(
                "Ollama is not reachable. Start it with 'ollama serve' and ensure "
                f"OLLAMA_BASE_URL is correct ({settings.ollama_base_url})."
            ) from exc
        models = data.get("models")
        names = {
            item.get("name")
            for item in (models if isinstance(models, list) else [])
            if isinstance(item, dict)
        }
        if _active_model() not in names:
            raise SystemExit(
                f"Ollama model '{_active_model()}' not found. Run: ollama pull {_active_model()}"
            )
        return

    if not settings.openrouter_api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    parsed = urlparse(settings.openrouter_base_url)
    if parsed.scheme not in {"http", "https"}:
        raise SystemExit("OPENROUTER_BASE_URL must start with http:// or https://")


def _run() -> None:
    _preflight()

    csv_path = settings.raw_csv_path
    if csv_path.exists():
        raise SystemExit(f"{csv_path} already exists. Remove it before starting a fresh run.")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = csv_path.parent / "collection.log"
    _setup_logging(log_path)

    total = settings.total_requests
    logger.info(
        "run start: provider=%s model=%s total=%d temperature=%s batch_size=%d",
        settings.provider,
        _active_model(),
        total,
        settings.temperature,
        settings.batch_size,
    )
    status_counts: dict[str, int] = {}

    with tqdm(total=total, desc="Collecting", unit="req") as pbar:
        for start in range(0, total, settings.batch_size):
            end = min(start + settings.batch_size, total)
            rows = [_collect_one(i) for i in range(start + 1, end + 1)]
            _append_rows(csv_path, rows)
            for row in rows:
                status_counts[row["Status"]] = status_counts.get(row["Status"], 0) + 1
            pbar.update(len(rows))
            batch_no = start // settings.batch_size + 1
            logger.info(
                "batch %d done (%d rows); cumulative status=%s",
                batch_no,
                len(rows),
                status_counts,
            )

    metadata = {
        "run_completed_utc": datetime.now(UTC).isoformat(),
        "provider": settings.provider,
        "api": "chat",
        "model_snapshot": _active_model(),
        "total_requests": total,
        "temperature": settings.temperature,
        "max_output_tokens": settings.max_output_tokens,
        "batch_size": settings.batch_size,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": USER_PROMPT,
        "status_counts": status_counts,
        "output_csv": str(csv_path),
    }
    meta_path = csv_path.parent / "run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info("run complete: %d requests; status=%s", total, status_counts)
    print(f"\nDone. {total} requests -> {csv_path}")
    print(f"Status counts: {status_counts}")
    print(f"Provenance written to {meta_path}")
    print(f"Audit log: {log_path}")


def main() -> None:
    _run()


if __name__ == "__main__":
    main()

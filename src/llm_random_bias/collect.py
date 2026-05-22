"""Stage 1 — async data collection.

Queries the OpenAI Responses API `TOTAL_REQUESTS` times, throttled by a
semaphore and guarded by exponential-backoff retry. Results are appended to the
raw CSV per batch so a crash never loses more than one in-flight batch. Every run
also writes an audit log (`collection.log`) next to the dataset.

Run with:  uv run python -m llm_random_bias.collect
"""

import asyncio
import csv
import json
import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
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
_RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
_FIRST_INT = re.compile(r"\d+")


@retry(
    retry=retry_if_exception_type(_RETRYABLE),
    wait=wait_exponential_jitter(initial=1, max=30),
    stop=stop_after_attempt(6),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _request_number(client: AsyncOpenAI, request_id: str) -> str:
    """Make a single Responses API call and return the model's text output.

    The model is run with `reasoning.effort` (default `none`) so a reasoning-
    class model emits a direct answer with ~0 reasoning tokens — we measure the
    raw output distribution, not a deliberation strategy (see SDD §2.1).
    """
    response = await client.responses.create(
        model=settings.model_snapshot,
        instructions=SYSTEM_PROMPT,
        input=USER_PROMPT.format(request_id=request_id),
        reasoning={"effort": settings.reasoning_effort} if settings.reasoning_effort else None,
        temperature=settings.temperature,
        max_output_tokens=settings.max_output_tokens,
    )
    if response.status == "incomplete":
        logger.warning(
            "incomplete response (request %s) — consider raising MAX_OUTPUT_TOKENS",
            request_id,
        )
    return response.output_text or ""


def _parse(raw: str) -> tuple[int | None, str]:
    """Parse a raw response into (number, status). Cleaning re-parses later;
    this is just a first pass so the raw CSV is already mostly usable."""
    match = _FIRST_INT.search(raw)
    if not match:
        return None, "parse_error"
    value = int(match.group())
    return (value, "ok") if 1 <= value <= 100 else (None, "parse_error")


async def _collect_one(client: AsyncOpenAI, semaphore: asyncio.Semaphore, iteration: int) -> dict:
    """Collect a single data point. Failures are recorded as rows, never raised."""
    request_id = str(uuid.uuid4())
    async with semaphore:
        try:
            raw = await _request_number(client, request_id)
            number, status = _parse(raw)
        except Exception as exc:  # transient retries exhausted, or a hard error
            logger.error("iteration %d failed: %s: %s", iteration, type(exc).__name__, exc)
            raw, number, status = f"{type(exc).__name__}: {exc}", None, "api_error"
    return {
        "Iteration": iteration,
        "Model": settings.model_snapshot,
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


async def _run() -> None:
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")

    csv_path = settings.raw_csv_path
    if csv_path.exists():
        raise SystemExit(f"{csv_path} already exists. Remove it before starting a fresh run.")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = csv_path.parent / "collection.log"
    _setup_logging(log_path)

    total = settings.total_requests
    logger.info(
        "run start: model=%s effort=%s total=%d temperature=%s concurrency=%d batch_size=%d",
        settings.model_snapshot,
        settings.reasoning_effort,
        total,
        settings.temperature,
        settings.concurrency,
        settings.batch_size,
    )

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    semaphore = asyncio.Semaphore(settings.concurrency)
    status_counts: dict[str, int] = {}

    try:
        with tqdm(total=total, desc="Collecting", unit="req") as pbar:
            for start in range(0, total, settings.batch_size):
                end = min(start + settings.batch_size, total)
                tasks = [_collect_one(client, semaphore, i) for i in range(start + 1, end + 1)]
                rows = await asyncio.gather(*tasks)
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
    finally:
        await client.close()

    metadata = {
        "run_completed_utc": datetime.now(UTC).isoformat(),
        "api": "responses",
        "model_snapshot": settings.model_snapshot,
        "reasoning_effort": settings.reasoning_effort,
        "total_requests": total,
        "temperature": settings.temperature,
        "max_output_tokens": settings.max_output_tokens,
        "concurrency": settings.concurrency,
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
    asyncio.run(_run())


if __name__ == "__main__":
    main()

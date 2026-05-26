"""Typed runtime configuration, loaded from environment variables / a `.env` file.

Every tunable lives here so re-runs never require code edits. Secrets (the API
key) are read from the environment and never written to disk by this project.
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """Project configuration. Field names map to upper-case env vars."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # `model_snapshot` would otherwise collide with pydantic's protected
        # `model_` namespace; disable the protection for this settings class.
        protected_namespaces=(),
    )

    # --- Collection provider ---
    provider: Literal["ollama", "openrouter"] = "ollama"

    # --- Provider settings ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "deepseek/deepseek-v4-flash:free"

    # --- Experiment parameters ---
    # Optional override for the provider default model.
    model_snapshot: str = ""
    total_requests: int = 10_000
    temperature: float = 1.0
    max_output_tokens: int = 16

    # --- Collector execution ---
    # `concurrency` is currently unused in the synchronous collector and kept
    # only for backward-compatible env files.
    concurrency: int = 5
    batch_size: int = 100

    # --- Dataset paths ---
    raw_csv_path: Path = DATA_DIR / "raw" / "chatgpt_random_results.csv"
    clean_csv_path: Path = DATA_DIR / "processed" / "chatgpt_random_clean.csv"
    rejected_csv_path: Path = DATA_DIR / "processed" / "rejected_rows.csv"
    distribution_csv_path: Path = DATA_DIR / "processed" / "distribution.csv"
    stats_csv_path: Path = DATA_DIR / "processed" / "stats_summary.csv"


settings = Settings()

"""Runtime settings, read once from environment variables (and .env if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM. With no GROQ_API_KEY the system runs in offline mode (rule-based workers).
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY") or None)
    model: str = field(default_factory=lambda: os.getenv("TRIAGE_MODEL", "llama-3.1-8b-instant"))
    supervisor_model: str = field(
        default_factory=lambda: os.getenv("TRIAGE_SUPERVISOR_MODEL", os.getenv("TRIAGE_MODEL", "llama-3.1-8b-instant"))
    )
    # False = fixed routing (cheaper, same order). True = LLM supervisor with guardrails.
    llm_router: bool = field(default_factory=lambda: _bool("TRIAGE_LLM_ROUTER", True))
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("TRIAGE_LLM_TIMEOUT", "30")))

    # Databases. DATABASE_URL (Postgres) wins; otherwise SQLite files under data/.
    database_url: str | None = field(default_factory=lambda: os.getenv("DATABASE_URL") or None)
    readonly_database_url: str | None = field(default_factory=lambda: os.getenv("READONLY_DATABASE_URL") or None)
    sqlite_path: Path = field(default_factory=lambda: Path(os.getenv("SQLITE_PATH", DATA_DIR / "support.db")))
    checkpoint_sqlite_path: Path = field(
        default_factory=lambda: Path(os.getenv("CHECKPOINT_SQLITE_PATH", DATA_DIR / "checkpoints.db"))
    )

    # Knowledge base
    kb_dir: Path = field(default_factory=lambda: Path(os.getenv("KB_DIR", DATA_DIR / "kb")))
    chroma_dir: Path = field(default_factory=lambda: Path(os.getenv("CHROMA_DIR", DATA_DIR / "chroma")))
    kb_dense: bool = field(default_factory=lambda: _bool("KB_DENSE", True))

    max_supervisor_steps: int = 8

    @property
    def offline(self) -> bool:
        return self.groq_api_key is None

    @property
    def use_postgres(self) -> bool:
        return self.database_url is not None


def get_settings() -> Settings:
    return Settings()

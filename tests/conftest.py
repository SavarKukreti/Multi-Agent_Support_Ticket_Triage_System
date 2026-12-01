from __future__ import annotations

import pytest

from triage.config import DATA_DIR, Settings
from triage.db import Database
from triage.graph import Deps, make_checkpointer
from triage.kb import KnowledgeBase
from triage.service import TriageService


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        groq_api_key=None,
        llm_router=False,
        database_url=None,
        readonly_database_url=None,
        sqlite_path=tmp_path / "support.db",
        checkpoint_sqlite_path=tmp_path / "checkpoints.db",
        kb_dir=DATA_DIR / "kb",
        chroma_dir=tmp_path / "chroma",
        kb_dense=False,
    )


@pytest.fixture
def db(settings) -> Database:
    d = Database(settings)
    d.init_schema()
    d.seed()
    return d


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase(DATA_DIR / "kb", dense=False)


@pytest.fixture
def service(settings, db, kb):
    checkpointer, close = make_checkpointer(settings)
    svc = TriageService(Deps(settings=settings, db=db, kb=kb), checkpointer, close)
    yield svc
    svc.close()

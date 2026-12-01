"""Support database access.

Two connection kinds:
- reader(): read-only. The only one the LLM-facing tool uses. Postgres connects as the
  `triage_reader` role (READONLY_DATABASE_URL) with a read-only session; SQLite opens
  the file with mode=ro.
- writer(): used by application code only (creating tickets, send_reply after human
  approval). No LLM output ever reaches it as SQL.

All queries are fixed and parameterised. Queries are written with %s placeholders and
translated to ? for SQLite.
"""
from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .config import ROOT, Settings

log = logging.getLogger(__name__)

HISTORY_COLUMNS = ["ticket_id", "subject", "category", "status", "created_at"]

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
  customer_id TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  plan        TEXT,
  created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  customer_id TEXT NOT NULL REFERENCES customers(customer_id),
  subject     TEXT,
  body        TEXT NOT NULL,
  category    TEXT CHECK (category IN ('billing','technical','account','shipping','other')),
  priority    TEXT CHECK (priority IN ('low','medium','high','urgent')),
  status      TEXT NOT NULL DEFAULT 'open'
              CHECK (status IN ('open','needs_review','resolved','manual_queue')),
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_tickets_customer_time ON tickets (customer_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets (status);
CREATE TABLE IF NOT EXISTS replies (
  reply_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  ticket_id     INTEGER NOT NULL REFERENCES tickets(ticket_id),
  body          TEXT NOT NULL,
  cited_article TEXT,
  reviewer_note TEXT,
  created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_replies_ticket ON replies (ticket_id);
"""


class Database:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.is_postgres = settings.use_postgres
        if not self.is_postgres:
            settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- connections -------------------------------------------------------------
    def _sql(self, query: str) -> str:
        return query if self.is_postgres else query.replace("%s", "?")

    @contextmanager
    def reader(self) -> Iterator[Any]:
        if self.is_postgres:
            import psycopg

            dsn = self.settings.readonly_database_url
            if dsn is None:
                log.warning("READONLY_DATABASE_URL not set; using DATABASE_URL with a read-only session")
                dsn = self.settings.database_url
            with psycopg.connect(dsn, options="-c default_transaction_read_only=on") as conn:
                yield conn
        else:
            conn = sqlite3.connect(f"file:{self.settings.sqlite_path}?mode=ro", uri=True)
            try:
                yield conn
            finally:
                conn.close()

    @contextmanager
    def writer(self) -> Iterator[Any]:
        if self.is_postgres:
            import psycopg

            with psycopg.connect(self.settings.database_url) as conn:  # commits on clean exit
                yield conn
        else:
            conn = sqlite3.connect(self.settings.sqlite_path)
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _insert_returning_id(self, conn: Any, query: str, params: tuple, id_col: str) -> int:
        if self.is_postgres:
            return conn.execute(f"{query} RETURNING {id_col}", params).fetchone()[0]
        return conn.execute(self._sql(query), params).lastrowid

    # ---- schema ------------------------------------------------------------------
    def init_schema(self) -> None:
        with self.writer() as conn:
            if self.is_postgres:
                conn.execute((ROOT / "sql" / "schema.sql").read_text())
            else:
                conn.executescript(_SQLITE_SCHEMA)

    # ---- read-only queries (LLM tool path) ---------------------------------------
    def fetch_ticket_history(
        self, customer_id: str, exclude_ticket_id: str | None = None, limit: int = 5
    ) -> list[dict]:
        """The customer's most recent tickets. Fixed, parameterised, read-only."""
        sql = """SELECT ticket_id, subject, category, status, created_at
                 FROM tickets WHERE customer_id = %s
                 ORDER BY created_at DESC, ticket_id DESC LIMIT %s"""
        # Fetch one extra so excluding the ticket being triaged still leaves `limit` rows.
        with self.reader() as conn:
            rows = conn.execute(self._sql(sql), (customer_id, limit + 1)).fetchall()
        out = [dict(zip(HISTORY_COLUMNS, r)) for r in rows]
        for row in out:
            row["ticket_id"] = str(row["ticket_id"])
            row["created_at"] = str(row["created_at"])
        if exclude_ticket_id is not None:
            out = [r for r in out if r["ticket_id"] != str(exclude_ticket_id)]
        return out[:limit]

    # ---- application writes (never driven by LLM-generated SQL) ------------------
    def customer_exists(self, customer_id: str) -> bool:
        with self.reader() as conn:
            row = conn.execute(self._sql("SELECT 1 FROM customers WHERE customer_id = %s"), (customer_id,)).fetchone()
        return row is not None

    def create_ticket(self, customer_id: str, subject: str, body: str) -> str:
        with self.writer() as conn:
            tid = self._insert_returning_id(
                conn,
                "INSERT INTO tickets (customer_id, subject, body) VALUES (%s, %s, %s)",
                (customer_id, subject, body),
                "ticket_id",
            )
        return str(tid)

    def update_ticket(
        self, ticket_id: str, *, status: str, category: str | None = None, priority: str | None = None
    ) -> None:
        with self.writer() as conn:
            conn.execute(
                self._sql(
                    """UPDATE tickets SET status = %s,
                         category = COALESCE(%s, category),
                         priority = COALESCE(%s, priority)
                       WHERE ticket_id = %s"""
                ),
                (status, category, priority, int(ticket_id)),
            )

    def save_reply(self, ticket_id: str, body: str, cited_article: str | None, reviewer_note: str | None) -> str:
        with self.writer() as conn:
            rid = self._insert_returning_id(
                conn,
                "INSERT INTO replies (ticket_id, body, cited_article, reviewer_note) VALUES (%s, %s, %s, %s)",
                (int(ticket_id), body, cited_article, reviewer_note),
                "reply_id",
            )
        return str(rid)

    def get_ticket(self, ticket_id: str) -> dict | None:
        cols = ["ticket_id", "customer_id", "subject", "body", "category", "priority", "status", "created_at"]
        with self.reader() as conn:
            row = conn.execute(
                self._sql(f"SELECT {', '.join(cols)} FROM tickets WHERE ticket_id = %s"), (int(ticket_id),)
            ).fetchone()
        if row is None:
            return None
        d = dict(zip(cols, row))
        d["ticket_id"], d["created_at"] = str(d["ticket_id"]), str(d["created_at"])
        return d

    def list_tickets(self, status: str, limit: int = 50, newest_first: bool = False) -> list[dict]:
        """Queues: most urgent first, then oldest first. newest_first=True for history views."""
        cols = ["ticket_id", "customer_id", "subject", "category", "priority", "status", "created_at"]
        order = (
            "created_at DESC, ticket_id DESC"
            if newest_first
            else """CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1
                    WHEN 'medium' THEN 2 ELSE 3 END, created_at"""
        )
        with self.reader() as conn:
            rows = conn.execute(
                self._sql(f"SELECT {', '.join(cols)} FROM tickets WHERE status = %s ORDER BY {order} LIMIT %s"),
                (status, limit),
            ).fetchall()
        return [{**dict(zip(cols, r)), "ticket_id": str(r[0]), "created_at": str(r[-1])} for r in rows]

    def list_customers(self) -> list[dict]:
        with self.reader() as conn:
            rows = conn.execute("SELECT customer_id, name, plan FROM customers ORDER BY customer_id").fetchall()
        return [dict(zip(["customer_id", "name", "plan"], r)) for r in rows]

    def count_by_status(self) -> dict[str, int]:
        with self.reader() as conn:
            rows = conn.execute("SELECT status, COUNT(*) FROM tickets GROUP BY status").fetchall()
        return {s: n for s, n in rows}

    def list_replies(self, ticket_id: str) -> list[dict]:
        cols = ["reply_id", "body", "cited_article", "reviewer_note", "created_at"]
        with self.reader() as conn:
            rows = conn.execute(
                self._sql(f"SELECT {', '.join(cols)} FROM replies WHERE ticket_id = %s ORDER BY reply_id"),
                (int(ticket_id),),
            ).fetchall()
        return [dict(zip(cols, r)) for r in rows]

    # ---- seed --------------------------------------------------------------------
    def seed(self) -> None:
        from .seed_data import CUSTOMERS, HISTORY_TICKETS

        with self.writer() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            if existing:
                return
            for c in CUSTOMERS:
                conn.execute(self._sql("INSERT INTO customers (customer_id, name, plan) VALUES (%s, %s, %s)"), c)
            for t in HISTORY_TICKETS:
                conn.execute(
                    self._sql(
                        """INSERT INTO tickets (customer_id, subject, body, category, priority, status, created_at)
                           VALUES (%s, %s, %s, %s, %s, %s, %s)"""
                    ),
                    t,
                )

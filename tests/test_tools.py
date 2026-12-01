import sqlite3

import pytest
from langchain_core.messages import AIMessage

from triage.agents.retriever import make_retriever
from triage.tools import make_tools


def test_history_newest_first_limited_and_excludes_current(db):
    tid = db.create_ticket("C101", "new", "new issue")
    rows = db.fetch_ticket_history("C101", exclude_ticket_id=tid)
    assert [r["subject"] for r in rows] == ["Export crash", "Invoice address", "Charged twice"]
    for i in range(6):
        db.create_ticket("C101", f"t{i}", "x")
    assert len(db.fetch_ticket_history("C101")) == 5


def test_sql_injection_value_is_just_data(db):
    assert db.fetch_ticket_history("C101' OR '1'='1") == []
    assert db.fetch_ticket_history("C101'; DROP TABLE tickets; --") == []
    assert len(db.fetch_ticket_history("C102")) == 3  # table still there


def test_reader_connection_cannot_write(db):
    with db.reader() as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM tickets")


def test_tool_cannot_read_other_customers(db, kb):
    _, history_tool = make_tools(db, kb, customer_id="C102", ticket_id=None)
    rows = history_tool.invoke({"customer_id": "C101"})
    assert rows and all(r["ticket_id"] in {h["ticket_id"] for h in db.fetch_ticket_history("C102")} for r in rows)


def test_search_kb_finds_refund_article(kb):
    hits = kb.search("I was charged twice and want a refund")
    assert hits[0]["article_id"] == "KB-001"
    assert len({h["article_id"] for h in hits}) == len(hits)  # one chunk per article


class ScriptedToolModel:
    """Fake chat model: first turn requests tool calls, second turn stops."""

    def __init__(self, calls):
        self.script = [AIMessage(content="", tool_calls=calls), AIMessage(content="DONE")]
        self.turn = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        msg = self.script[min(self.turn, 1)]
        self.turn += 1
        return msg


def test_react_retriever_runs_requested_tools(db, kb):
    model = ScriptedToolModel(
        [
            {"name": "search_kb", "args": {"query": "parcel tracking not updated"}, "id": "1"},
            {"name": "get_ticket_history", "args": {"customer_id": "C999"}, "id": "2"},  # wrong id
            {"name": "drop_tables", "args": {}, "id": "3"},  # unknown tool
        ]
    )
    out = make_retriever(db, kb, model)({"customer_id": "C102", "text": "where is my parcel", "done": []})
    assert out["kb_docs"][0]["article_id"] == "KB-005"
    assert len(out["history"]) == 3  # C102's own history, not C999's
    assert out["done"] == ["retriever"]


def test_retriever_backstop_when_model_calls_nothing(db, kb):
    class Lazy(ScriptedToolModel):
        def __init__(self):
            self.turn = 0
            self.script = [AIMessage(content="DONE"), AIMessage(content="DONE")]

    out = make_retriever(db, kb, Lazy())({"customer_id": "C101", "text": "refund please, charged twice", "done": []})
    assert out["kb_docs"] and out["history"]

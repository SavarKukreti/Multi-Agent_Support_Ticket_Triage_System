"""The LangGraph workflow: supervisor + 3 workers, then a human approval gate.

    START -> supervisor -> {classifier | retriever | drafter} -> supervisor -> ...
          supervisor --FINISH--> queue_for_review -> human_review (interrupt)
          human_review --approved--> send_reply -> END
          human_review --rejected--> manual_queue -> END

Nothing reaches a customer without a human decision.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .agents.classifier import make_classifier
from .agents.drafter import make_drafter
from .agents.retriever import make_retriever
from .agents.supervisor import make_supervisor
from .config import Settings
from .db import Database
from .kb import KnowledgeBase
from .llm import get_chat_model
from .schemas import Draft, ReviewDecision, Route, TicketLabel, TriageState

log = logging.getLogger(__name__)


@dataclass
class Deps:
    settings: Settings
    db: Database
    kb: KnowledgeBase
    chat_model: object | None = None
    supervisor_model: object | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> Deps:
        db = Database(settings)
        kb = KnowledgeBase(settings.kb_dir, settings.chroma_dir, dense=settings.kb_dense)
        return cls(
            settings=settings,
            db=db,
            kb=kb,
            chat_model=get_chat_model(settings),
            supervisor_model=get_chat_model(settings, supervisor=True) if settings.llm_router else None,
        )


def build_graph(deps: Deps, checkpointer):
    llm = deps.chat_model
    router = deps.supervisor_model.with_structured_output(Route) if deps.supervisor_model is not None else None

    supervisor = make_supervisor(router, max_steps=deps.settings.max_supervisor_steps)
    classify = make_classifier(llm.with_structured_output(TicketLabel) if llm is not None else None)
    retriever_agent = make_retriever(deps.db, deps.kb, llm)
    draft_reply = make_drafter(llm.with_structured_output(Draft) if llm is not None else None)

    def queue_for_review(state: TriageState) -> dict:
        # Runs once, before the interrupt, so the side effect isn't repeated on resume.
        deps.db.update_ticket(
            state["ticket_id"], status="needs_review", category=state.get("category"), priority=state.get("priority")
        )
        return {}

    def human_review(state: TriageState) -> dict:
        raw = interrupt(
            {
                "ticket_id": state["ticket_id"],
                "category": state.get("category"),
                "priority": state.get("priority"),
                "label_reason": state.get("label_reason"),
                "draft": state.get("draft"),
                "cited_article": state.get("cited_article"),
                "kb_docs": [
                    {"article_id": d["article_id"], "title": d["title"], "text": d["text"]}
                    for d in state.get("kb_docs", [])
                ],
                "history": state.get("history", []),
                "flagged": state.get("status") == "needs_human",
                "errors": state.get("errors", []),
            }
        )
        decision = ReviewDecision.model_validate(raw)
        update: dict = {"reviewer_note": decision.note or ""}
        if decision.category:
            update["category"] = decision.category
        if decision.priority:
            update["priority"] = decision.priority
        reply = decision.edited_reply or state.get("draft")
        if decision.action == "approve" and reply:
            update.update(draft=reply, status="approved")
        else:
            update["status"] = "rejected"
        return update

    def send_reply(state: TriageState) -> dict:
        tid = state["ticket_id"]
        if not deps.db.list_replies(tid):  # idempotent if the node is retried after a crash
            deps.db.save_reply(tid, state["draft"], state.get("cited_article"), state.get("reviewer_note") or None)
        deps.db.update_ticket(tid, status="resolved", category=state.get("category"), priority=state.get("priority"))
        log.info("ticket %s: reply approved and stored", tid)
        return {}

    def manual_queue(state: TriageState) -> dict:
        deps.db.update_ticket(
            state["ticket_id"], status="manual_queue", category=state.get("category"), priority=state.get("priority")
        )
        return {}

    g = StateGraph(TriageState)
    for name, fn in [
        ("supervisor", supervisor),
        ("classifier", classify),
        ("retriever", retriever_agent),
        ("drafter", draft_reply),
        ("queue_for_review", queue_for_review),
        ("human_review", human_review),
        ("send_reply", send_reply),
        ("manual_queue", manual_queue),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda s: s["next"],
        {"classifier": "classifier", "retriever": "retriever", "drafter": "drafter", "FINISH": "queue_for_review"},
    )
    for worker in ("classifier", "retriever", "drafter"):
        g.add_edge(worker, "supervisor")
    g.add_edge("queue_for_review", "human_review")
    g.add_conditional_edges(
        "human_review", lambda s: s["status"], {"approved": "send_reply", "rejected": "manual_queue"}
    )
    g.add_edge("send_reply", END)
    g.add_edge("manual_queue", END)
    return g.compile(checkpointer=checkpointer)


# ---- checkpointers ------------------------------------------------------------------------


def make_checkpointer(settings: Settings):
    """Postgres when DATABASE_URL is set (survives restarts, shared by workers), else SQLite file."""
    if settings.use_postgres:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            settings.database_url,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
        )
        saver = PostgresSaver(pool)
        saver.setup()  # creates checkpoint tables once
        return saver, pool.close

    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    settings.checkpoint_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_sqlite_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn.close

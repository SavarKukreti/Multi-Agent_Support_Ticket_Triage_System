"""Application service used by the API, CLI demo and tests.

One LangGraph thread per ticket: thread_id = ticket_id. The checkpointer saves state
after every step, so a ticket paused for review survives a server restart.
"""
from __future__ import annotations

import logging
import time

from langgraph.types import Command

from .config import Settings, get_settings
from .graph import Deps, build_graph, make_checkpointer
from .schemas import ReviewDecision

log = logging.getLogger(__name__)


class TicketNotFound(Exception):
    pass


class NotAwaitingReview(Exception):
    pass


class UnknownCustomer(Exception):
    pass


class TriageService:
    def __init__(self, deps: Deps, checkpointer, close=None):
        self.deps = deps
        self.db = deps.db
        self.app = build_graph(deps, checkpointer)
        self._close = close

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> TriageService:
        settings = settings or get_settings()
        deps = Deps.from_settings(settings)
        deps.db.init_schema()
        deps.db.seed()
        checkpointer, close = make_checkpointer(settings)
        return cls(deps, checkpointer, close)

    def close(self) -> None:
        if self._close:
            self._close()

    @staticmethod
    def _cfg(ticket_id: str) -> dict:
        return {"configurable": {"thread_id": str(ticket_id)}}

    # ---- commands ----------------------------------------------------------------------
    def submit(self, customer_id: str, subject: str, body: str) -> dict:
        if not self.db.customer_exists(customer_id):
            raise UnknownCustomer(customer_id)
        ticket_id = self.db.create_ticket(customer_id, subject, body)
        return self.triage(ticket_id)

    def triage(self, ticket_id: str) -> dict:
        ticket = self.db.get_ticket(ticket_id)
        if ticket is None:
            raise TicketNotFound(ticket_id)
        start = time.perf_counter()
        self.app.invoke(
            {
                "ticket_id": ticket["ticket_id"],
                "customer_id": ticket["customer_id"],
                "subject": ticket["subject"] or "",
                "text": ticket["body"],
                "status": "new",
                "steps": 0,
                "done": [],
                "errors": [],
            },
            self._cfg(ticket_id),
        )  # runs until interrupt() in human_review
        log.info("ticket %s triaged in %.2fs", ticket_id, time.perf_counter() - start)
        return self.view(ticket_id)

    def review(self, ticket_id: str, decision: ReviewDecision) -> dict:
        if self.pending_review(ticket_id) is None:
            raise NotAwaitingReview(ticket_id)
        self.app.invoke(Command(resume=decision.model_dump()), self._cfg(ticket_id))
        return self.view(ticket_id)

    # ---- queries -----------------------------------------------------------------------
    def pending_review(self, ticket_id: str) -> dict | None:
        snap = self.app.get_state(self._cfg(ticket_id))
        for task in snap.tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    def view(self, ticket_id: str) -> dict:
        ticket = self.db.get_ticket(ticket_id)
        if ticket is None:
            raise TicketNotFound(ticket_id)
        state = self.app.get_state(self._cfg(ticket_id)).values
        return {
            "ticket": ticket,
            "triage": {
                "category": state.get("category"),
                "priority": state.get("priority"),
                "label_reason": state.get("label_reason"),
                "draft": state.get("draft"),
                "cited_article": state.get("cited_article"),
                "kb_articles": [d["article_id"] for d in state.get("kb_docs", [])],
                "history_count": len(state.get("history", [])),
                "steps": state.get("steps"),
                "graph_status": state.get("status"),
                "errors": state.get("errors", []),
            },
            "awaiting_review": self.pending_review(ticket_id) is not None,
            "replies": self.db.list_replies(ticket_id),
        }

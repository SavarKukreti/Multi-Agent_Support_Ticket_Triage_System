"""The two tools the retriever agent may call.

Security, in three layers:
1. The LLM never writes SQL. It only supplies a customer_id value to a fixed query.
2. The query is parameterised, so that value can never run as SQL.
3. The query runs on a read-only connection (read-only role / mode=ro).

On top of that, tools are built per ticket: get_ticket_history ignores any customer_id
other than the ticket's own, so a prompt-injected ticket can't read another customer's data.
"""
from __future__ import annotations

import logging

from langchain_core.tools import BaseTool, tool

from .db import Database
from .kb import KnowledgeBase

log = logging.getLogger(__name__)


def make_tools(db: Database, kb: KnowledgeBase, *, customer_id: str, ticket_id: str | None) -> list[BaseTool]:
    @tool
    def get_ticket_history(customer_id: str) -> list[dict]:
        """Return this customer's 5 most recent tickets (id, subject, category, status, date)."""
        if customer_id != _owner:
            log.warning("tool asked for customer %r on a ticket owned by %r; using owner", customer_id, _owner)
        return db.fetch_ticket_history(_owner, exclude_ticket_id=ticket_id)

    @tool
    def search_kb(query: str) -> list[dict]:
        """Search help-centre articles and return the most relevant passages with their article_id."""
        return kb.search(query, k=4)

    _owner = customer_id
    return [search_kb, get_ticket_history]

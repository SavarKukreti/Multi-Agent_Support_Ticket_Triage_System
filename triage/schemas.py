"""Typed state and the Pydantic schemas every LLM output must match."""
from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

Category = Literal["billing", "technical", "account", "shipping", "other"]
Priority = Literal["low", "medium", "high", "urgent"]
Worker = Literal["classifier", "retriever", "drafter", "FINISH"]
Status = Literal["new", "needs_human", "approved", "rejected"]

CATEGORIES: tuple[str, ...] = ("billing", "technical", "account", "shipping", "other")
PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")


class TriageState(TypedDict, total=False):
    ticket_id: str
    customer_id: str
    subject: str
    text: str
    category: str
    priority: str
    label_reason: str
    kb_docs: list[dict]  # {"article_id", "title", "text", "score"}
    history: list[dict]
    draft: str
    cited_article: str | None
    status: str  # "new" | "needs_human" | "approved" | "rejected"
    next: str
    steps: int
    done: list[str]  # workers that have completed, used by supervisor guardrails
    errors: list[str]
    reviewer_note: str


class Route(BaseModel):
    """Supervisor output: which worker runs next."""

    next: Worker


class TicketLabel(BaseModel):
    """Classifier output. Literal enums mean only allowed labels validate."""

    category: Category
    priority: Priority
    reason: str = Field(description="one-line justification")


class Draft(BaseModel):
    """Drafter output."""

    reply: str = Field(description="the reply to send to the customer")
    cited_article: str | None = Field(
        default=None, description="article_id of the help article the reply relies on, or null"
    )


class ReviewDecision(BaseModel):
    """What a human reviewer sends back to resume a paused ticket."""

    action: Literal["approve", "reject"]
    edited_reply: str | None = None
    category: Category | None = None
    priority: Priority | None = None
    note: str | None = None

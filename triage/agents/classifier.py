"""Classifier: category + priority as validated JSON (Pydantic Literal enums).

Retry with feedback: on a validation/parsing error, the error is sent back to the model
and it gets 2 more tries. If it still fails, the ticket is flagged needs_human instead
of crashing the pipeline.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from ..prompts import FEW_SHOT_PROMPT
from ..schemas import TicketLabel, TriageState

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


def ticket_text(state: TriageState) -> str:
    subject = state.get("subject")
    return f"Subject: {subject}\n\n{state['text']}" if subject else state["text"]


def make_classifier(structured_llm=None) -> Callable[[TriageState], dict]:
    """structured_llm: llm.with_structured_output(TicketLabel), or None for offline rules."""

    def classify(state: TriageState) -> dict:
        done = [*state.get("done", []), "classifier"]
        if structured_llm is None:
            label = rule_based_label(ticket_text(state))
            return {"category": label.category, "priority": label.priority, "label_reason": label.reason, "done": done}

        messages = [("system", FEW_SHOT_PROMPT), ("human", ticket_text(state))]
        errors: list[str] = []
        for attempt in range(MAX_ATTEMPTS):
            try:
                label = structured_llm.invoke(messages)
                if not isinstance(label, TicketLabel):
                    label = TicketLabel.model_validate(label)
                return {
                    "category": label.category,
                    "priority": label.priority,
                    "label_reason": label.reason,
                    "done": done,
                }
            except (ValidationError, OutputParserException, ValueError) as exc:
                log.info("classifier attempt %d invalid: %s", attempt + 1, exc)
                errors.append(f"classifier attempt {attempt + 1}: {str(exc)[:200]}")
                messages.append(("human", f"Invalid output: {exc}. Reply again using only the allowed values."))
            except Exception as exc:  # API/network failure: hand to a human, don't crash
                log.warning("classifier LLM call failed: %s", exc)
                errors.append(f"classifier LLM error: {str(exc)[:200]}")
                break
        return {"status": "needs_human", "done": done, "errors": [*state.get("errors", []), *errors]}

    return classify


# ---- offline mode: keyword rules -------------------------------------------------------
# Used when no API key is set, so the pipeline and tests run anywhere. It's also a
# useful zero-cost baseline in the evaluation.

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "billing": ["charge", "charged", "refund", "invoice", "payment", "billing", "bill", "price",
                "subscription", "plan", "card", "seats", "annual", "monthly", "receipt", "vat"],
    "technical": ["error", "crash", "bug", "broken", "outage", "down", "502", "503", "500", "api",
                  "webhook", "slow", "loading", "sync", "integration", "export", "timeout", "not working"],
    "account": ["login", "log in", "password", "2fa", "two-factor", "locked", "sign in", "account",
                "email address", "profile", "sso", "username", "delete my account", "authenticator"],
    "shipping": ["delivery", "deliver", "shipping", "shipped", "parcel", "package", "tracking",
                 "courier", "arrived", "damaged", "order", "address", "wrong item", "size"],
}  # fmt: skip

_URGENT = ["urgent", "asap", "immediately", "down", "outage", "nothing works", "losing money", "losing sales",
           "lawyer", "legal", "fraud", "hacked", "breach", "unauthorized", "unauthorised", "all users", "whole team",
           "production"]
_HIGH = ["can't", "cannot", "unable", "crash", "broken", "twice", "double", "locked", "again", "still",
         "damaged", "lost", "not received", "never arrived", "blocked", "fails", "failed", "wrong"]
_LOW = ["how do i", "how can i", "question", "wondering", "feedback", "suggestion", "love", "thanks",
        "feature request", "would be nice", "is it possible", "do you offer"]  # fmt: skip


def _count(text: str, words: list[str]) -> int:
    return sum(1 for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text))


def rule_based_label(text: str) -> TicketLabel:
    t = text.lower().replace("’", "'")
    scores = {cat: _count(t, kws) for cat, kws in _CATEGORY_KEYWORDS.items()}
    best = max(scores, key=lambda c: scores[c])
    category = best if scores[best] > 0 else "other"

    if _count(t, _URGENT):
        priority = "urgent"
    elif _count(t, _HIGH):
        priority = "high"
    elif _count(t, _LOW):
        priority = "low"
    else:
        priority = "medium"
    return TicketLabel(category=category, priority=priority, reason="offline keyword rules")

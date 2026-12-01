"""Supervisor: picks the next worker.

Guardrails so it can't misbehave:
- a step limit (FINISH after N steps),
- a fixed fallback order: never draft before classifying and retrieving, never re-run
  a finished worker, never FINISH without a draft unless a worker asked for a human.

Design note: for a flow this predictable, fixed edges with no LLM router would do the
same job more cheaply. Set TRIAGE_LLM_ROUTER=0 (or run offline) to use fixed routing.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

from ..prompts import SUPERVISOR_PROMPT
from ..schemas import Route, TriageState

log = logging.getLogger(__name__)

ORDER = ("classifier", "retriever", "drafter")


def next_missing(state: TriageState) -> str:
    """Deterministic order: the first worker whose output isn't in the state yet."""
    done = set(state.get("done", []))
    for worker in ORDER:
        if worker not in done:
            return worker
    return "FINISH"


def summarize(state: TriageState) -> str:
    return (
        f"category={state.get('category')}, priority={state.get('priority')}, "
        f"docs={len(state.get('kb_docs', []))}, history_checked={'retriever' in state.get('done', [])}, "
        f"draft={'yes' if state.get('draft') else 'no'}"
    )


def make_supervisor(router=None, max_steps: int = 8) -> Callable[[TriageState], dict]:
    """router: an LLM with structured output Route, or None for fixed routing."""

    def supervisor(state: TriageState) -> dict:
        steps = state.get("steps", 0) + 1
        if steps > max_steps or state.get("status") == "needs_human":
            return {"next": "FINISH", "steps": steps}

        fallback = next_missing(state)
        if router is None:
            return {"next": fallback, "steps": steps}

        try:
            choice = router.invoke([("system", SUPERVISOR_PROMPT), ("human", summarize(state))]).next
        except Exception as exc:  # LLM/network/validation error: don't crash, use fixed order
            log.warning("supervisor LLM failed (%s); using fixed order", exc)
            return {"next": fallback, "steps": steps}

        done = set(state.get("done", []))
        if choice == "drafter" and "retriever" not in done:
            choice = fallback  # never draft before classifying and retrieving
        elif choice == "retriever" and "classifier" not in done:
            choice = fallback
        elif choice == "FINISH" and fallback != "FINISH":
            choice = fallback  # nothing to review yet
        elif choice in done:
            choice = fallback  # don't repeat finished work
        return {"next": choice, "steps": steps}

    return supervisor

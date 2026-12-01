"""Drafter: writes a reply from the retrieved articles and history, citing one article."""
from __future__ import annotations

import logging
from collections.abc import Callable

from ..prompts import DRAFTER_PROMPT
from ..schemas import Draft, TriageState
from .classifier import ticket_text

log = logging.getLogger(__name__)


def format_context(state: TriageState) -> str:
    articles = "\n\n".join(f"[{d['article_id']}] {d['text']}" for d in state.get("kb_docs", [])) or "(none)"
    history = (
        "\n".join(
            f"- #{h['ticket_id']} {h['created_at'][:10]} {h['category']}: {h['subject']} ({h['status']})"
            for h in state.get("history", [])
        )
        or "(no previous tickets)"
    )
    return (
        f"Category: {state.get('category')} | Priority: {state.get('priority')}\n\n"
        f"Help articles:\n{articles}\n\nCustomer's recent tickets:\n{history}\n\n"
        f"<ticket>\n{ticket_text(state)}\n</ticket>"
    )


def repeat_issue(state: TriageState) -> bool:
    return any(h.get("category") == state.get("category") for h in state.get("history", []))


def make_drafter(structured_llm=None) -> Callable[[TriageState], dict]:
    """structured_llm: llm.with_structured_output(Draft), or None for an offline template."""

    def draft_reply(state: TriageState) -> dict:
        done = [*state.get("done", []), "drafter"]
        valid_ids = {d["article_id"] for d in state.get("kb_docs", [])}

        if structured_llm is None:
            draft = template_draft(state)
        else:
            try:
                draft = structured_llm.invoke([("system", DRAFTER_PROMPT), ("human", format_context(state))])
                if not isinstance(draft, Draft):
                    draft = Draft.model_validate(draft)
            except Exception as exc:
                log.warning("drafter failed: %s", exc)
                return {
                    "status": "needs_human",
                    "done": done,
                    "errors": [*state.get("errors", []), f"drafter error: {str(exc)[:200]}"],
                }

        cited = draft.cited_article if draft.cited_article in valid_ids else None  # no made-up citations
        return {"draft": draft.reply.strip(), "cited_article": cited, "done": done}

    return draft_reply


def template_draft(state: TriageState) -> Draft:
    docs = state.get("kb_docs", [])
    lines = ["Hi,", "", "Thanks for contacting us."]
    if repeat_issue(state):
        lines.append("I can see you've contacted us about a similar issue recently, and I'm sorry it has come up again.")
    if docs:
        top = docs[0]
        body = top["text"].split(". ", 1)[-1]
        lines += ["", f"Here is what our help centre says ({top['title']}):", body]
        cited = top["article_id"]
    else:
        lines += ["", "A specialist will look into this and follow up shortly."]
        cited = None
    lines += ["", "If this doesn't solve it, reply to this message and we'll take it from there.", "", "Best regards,", "Support team"]
    return Draft(reply="\n".join(lines), cited_article=cited)

"""Retriever: a small ReAct agent (reason -> call tool -> observe -> repeat) with two tools.

The model only *requests* tool calls; this code runs them and returns ToolMessages.
After the loop, deterministic backstops make sure both kinds of context were fetched,
because an 8B model sometimes stops early or calls a tool with bad arguments.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ..db import Database
from ..kb import KnowledgeBase
from ..prompts import RETRIEVER_PROMPT
from ..schemas import TriageState
from ..tools import make_tools
from .classifier import ticket_text

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 4


def make_retriever(db: Database, kb: KnowledgeBase, chat_model=None) -> Callable[[TriageState], dict]:
    def retriever_agent(state: TriageState) -> dict:
        tools = make_tools(db, kb, customer_id=state["customer_id"], ticket_id=state.get("ticket_id"))
        by_name = {t.name: t for t in tools}
        kb_docs: dict[str, dict] = {}
        history: list[dict] | None = None
        errors: list[str] = []

        def collect(name: str, result) -> None:
            nonlocal history
            if name == "search_kb":
                for d in result:
                    if d["article_id"] not in kb_docs or d["score"] > kb_docs[d["article_id"]]["score"]:
                        kb_docs[d["article_id"]] = d
            elif name == "get_ticket_history":
                history = result

        if chat_model is not None:
            model = chat_model.bind_tools(tools)
            messages = [
                SystemMessage(RETRIEVER_PROMPT),
                HumanMessage(
                    f"customer_id: {state['customer_id']}\ncategory: {state.get('category')}\n\n"
                    f"<ticket>\n{ticket_text(state)}\n</ticket>"
                ),
            ]
            try:
                for _ in range(MAX_TOOL_ROUNDS):
                    ai: AIMessage = model.invoke(messages)
                    messages.append(ai)
                    if not ai.tool_calls:
                        break
                    for call in ai.tool_calls:
                        tool = by_name.get(call["name"])
                        if tool is None:
                            content = f"unknown tool {call['name']!r}"
                        else:
                            try:
                                result = tool.invoke(call["args"])
                                collect(call["name"], result)
                                content = json.dumps(result, default=str)
                            except Exception as exc:  # bad arguments etc.: tell the model
                                content = f"tool error: {exc}"
                        messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
            except Exception as exc:
                log.warning("retriever LLM loop failed: %s", exc)
                errors.append(f"retriever LLM error: {str(exc)[:200]}")

        # Backstops (and the whole offline path): always end with articles and history.
        if not kb_docs:
            query = " ".join(filter(None, [state.get("category"), state.get("subject"), state["text"]]))
            collect("search_kb", by_name["search_kb"].invoke({"query": query}))
        if history is None:
            collect("get_ticket_history", by_name["get_ticket_history"].invoke({"customer_id": state["customer_id"]}))

        docs = sorted(kb_docs.values(), key=lambda d: d["score"], reverse=True)[:4]
        update: dict = {"kb_docs": docs, "history": history or [], "done": [*state.get("done", []), "retriever"]}
        if errors:
            update["errors"] = [*state.get("errors", []), *errors]
        return update

    return retriever_agent

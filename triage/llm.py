"""Chat model factory. Returns None in offline mode (no GROQ_API_KEY)."""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings


def get_chat_model(settings: Settings, *, supervisor: bool = False) -> BaseChatModel | None:
    if settings.offline:
        return None
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=settings.supervisor_model if supervisor else settings.model,
        api_key=settings.groq_api_key,
        temperature=0,
        timeout=settings.llm_timeout_s,
        max_retries=2,
    )

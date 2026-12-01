"""FastAPI app.

    POST /tickets                 submit a ticket; runs triage until the human-review pause
    GET  /tickets/{id}            labels, draft, review status and stored replies
    GET  /review-queue            tickets waiting for a human, urgent first
    POST /tickets/{id}/review     approve (optionally edited) or reject; resumes the graph
    GET  /manual-queue            tickets a reviewer rejected

Triage runs inside the request for simplicity. In production it would run in a
background worker fed by a queue so the API never blocks on LLM calls.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .schemas import ReviewDecision
from .service import NotAwaitingReview, TicketNotFound, TriageService, UnknownCustomer

STATIC_DIR = Path(__file__).parent / "static"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class TicketIn(BaseModel):
    customer_id: str = Field(min_length=1, max_length=64)
    subject: str = Field(default="", max_length=300)
    body: str = Field(min_length=1, max_length=10_000)


def create_app(service: TriageService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or TriageService.from_settings()
        yield
        if service is None:
            app.state.service.close()

    app = FastAPI(title="Support Ticket Triage", version="1.0.0", lifespan=lifespan)

    def svc() -> TriageService:
        return app.state.service

    @app.get("/health")
    def health():
        s = svc()
        return {
            "status": "ok",
            "llm": "offline-rules" if s.deps.chat_model is None else s.deps.settings.model,
            "router": "llm" if s.deps.supervisor_model is not None else "fixed",
            "kb": s.deps.kb.mode,
            "db": "postgres" if s.db.is_postgres else "sqlite",
        }

    @app.post("/tickets", status_code=201)
    def submit(ticket: TicketIn):
        try:
            return svc().submit(ticket.customer_id, ticket.subject, ticket.body)
        except UnknownCustomer:
            raise HTTPException(404, f"unknown customer {ticket.customer_id}")

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: int):
        try:
            return svc().view(str(ticket_id))
        except TicketNotFound:
            raise HTTPException(404, "ticket not found")

    @app.get("/tickets/{ticket_id}/review")
    def review_payload(ticket_id: int):
        payload = svc().pending_review(str(ticket_id))
        if payload is None:
            raise HTTPException(409, "ticket is not awaiting review")
        return payload

    @app.post("/tickets/{ticket_id}/review")
    def review(ticket_id: int, decision: ReviewDecision):
        s = svc()
        pending = s.pending_review(str(ticket_id))
        if pending is None:
            if s.db.get_ticket(str(ticket_id)) is None:
                raise HTTPException(404, "ticket not found")
            raise HTTPException(409, "ticket is not awaiting review")
        if decision.action == "approve" and not (decision.edited_reply or pending.get("draft")):
            raise HTTPException(422, "no draft exists; approve requires edited_reply")
        try:
            return s.review(str(ticket_id), decision)
        except NotAwaitingReview:
            raise HTTPException(409, "ticket is not awaiting review")

    @app.get("/review-queue")
    def review_queue():
        return svc().db.list_tickets("needs_review")

    @app.get("/manual-queue")
    def manual_queue():
        return svc().db.list_tickets("manual_queue")

    @app.get("/resolved")
    def resolved():
        return svc().db.list_tickets("resolved", newest_first=True)

    @app.get("/customers")
    def customers():
        return svc().db.list_customers()

    @app.get("/summary")
    def summary():
        return svc().db.count_by_status()

    @app.get("/", include_in_schema=False)
    def admin_page():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()

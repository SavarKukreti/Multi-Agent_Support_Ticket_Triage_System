from fastapi.testclient import TestClient

from triage.api import create_app


def test_api_flow(service):
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json()["llm"] == "offline-rules"

        r = client.post("/tickets", json={"customer_id": "C102", "subject": "Late", "body": "Tracking hasn't updated in 8 days"})
        assert r.status_code == 201
        tid = r.json()["ticket"]["ticket_id"]

        assert [t["ticket_id"] for t in client.get("/review-queue").json()] == [tid]
        assert client.get(f"/tickets/{tid}/review").json()["category"] == "shipping"

        assert client.post(f"/tickets/{tid}/review", json={"action": "maybe"}).status_code == 422
        r = client.post(f"/tickets/{tid}/review", json={"action": "approve"})
        assert r.status_code == 200 and r.json()["ticket"]["status"] == "resolved"
        assert client.post(f"/tickets/{tid}/review", json={"action": "approve"}).status_code == 409
        assert client.get("/review-queue").json() == []


def test_api_errors(service):
    with TestClient(create_app(service)) as client:
        assert client.post("/tickets", json={"customer_id": "NOPE", "body": "hi"}).status_code == 404
        assert client.post("/tickets", json={"customer_id": "C101", "body": ""}).status_code == 422
        assert client.get("/tickets/9999").status_code == 404
        assert client.post("/tickets/9999/review", json={"action": "approve"}).status_code == 404


def test_admin_page_and_helpers(service):
    with TestClient(create_app(service)) as client:
        r = client.get("/")
        assert r.status_code == 200 and "Support Inbox" in r.text
        assert {c["customer_id"] for c in client.get("/customers").json()} >= {"C101", "C105"}
        tid = client.post("/tickets", json={"customer_id": "C101", "body": "charged twice"}).json()["ticket"]["ticket_id"]
        assert client.get("/summary").json()["needs_review"] == 1
        assert client.get(f"/tickets/{tid}/review").json()["kb_docs"][0]["text"]
        client.post(f"/tickets/{tid}/review", json={"action": "approve"})
        assert client.get("/resolved").json()[0]["ticket_id"] == tid

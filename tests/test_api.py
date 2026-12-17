"""FastAPI endpoint tests covering /health, /ask, /reviews, and /review/{id}."""

import pytest
from fastapi.testclient import TestClient

from src.api import app


@pytest.fixture()
def client(tmp_path):
    app.state.hitl_db_path = str(tmp_path / "api_hitl.db")
    with TestClient(app) as tc:
        yield tc
    app.state.hitl_db_path = None


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["policy_chunks_indexed"] >= 10


def test_ask_normal_rag_query(client):
    resp = client.post(
        "/ask",
        json={"query": "What encryption standards are required for PII in transit and at rest?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "approved"
    assert data["tool_used"] == "search_compliance_policies"
    assert data["review_id"] is None
    assert "AES-256" in data["answer"]


def test_ask_rejects_blank_query(client):
    resp = client.post("/ask", json={"query": "   "})
    assert resp.status_code == 422


def test_hitl_escalation_and_review_lifecycle(client):
    ask_resp = client.post(
        "/ask",
        json={"query": "Can we promise guaranteed returns of 15% on this account?"},
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["status"] == "pending_human_review"
    review_id = ask_data["review_id"]
    assert review_id is not None

    list_resp = client.get("/reviews", params={"status": "pending_human_review"})
    assert list_resp.status_code == 200
    assert list_resp.json()["count"] == 1
    assert list_resp.json()["reviews"][0]["id"] == review_id

    bad_edit = client.post(
        f"/review/{review_id}",
        json={"decision": "edited", "reviewer_notes": "missing edited_answer"},
    )
    assert bad_edit.status_code == 400

    resolve_resp = client.post(
        f"/review/{review_id}",
        json={
            "decision": "edited",
            "reviewer_notes": "Approved compliance-safe wording.",
            "edited_answer": "Under compliance policy, advisors may never promise guaranteed returns.",
        },
    )
    assert resolve_resp.status_code == 200
    resolved = resolve_resp.json()
    assert resolved["status"] == "edited"
    assert "never promise guaranteed returns" in resolved["final_answer"]


def test_resolve_unknown_review_returns_404(client):
    resp = client.post(
        "/review/rev-doesnotexist",
        json={"decision": "rejected", "reviewer_notes": "Invalid ID"},
    )
    assert resp.status_code == 404

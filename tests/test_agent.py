"""Integration tests for LangGraph StateGraph compliance agent routing and HITL gate."""

import pytest

from src.agent import run_agent
from src.hitl import HITLStore


def test_agent_policy_rag_approved(tmp_path):
    db_path = tmp_path / "hitl.db"
    res = run_agent(
        "How many years must client onboarding records be retained?",
        db_path=db_path,
    )
    assert res["status"] == "approved"
    assert res["tool_used"] == "search_compliance_policies"
    assert res["review_id"] is None
    assert len(res["citations"]) >= 1
    assert "5 years" in res["answer"]


def test_agent_math_natural_language_parsing(tmp_path):
    db_path = tmp_path / "hitl.db"
    res = run_agent(
        "Calculate the position concentration percentage for $300,000 in a $1,000,000 portfolio.",
        db_path=db_path,
    )
    assert res["status"] == "approved"
    assert res["tool_used"] == "calculate_portfolio_metric"
    assert res["tool_output"]["value"] == 30.0
    assert "30.0%" in res["answer"]


def test_agent_kyc_validation_routing(tmp_path):
    db_path = tmp_path / "hitl.db"
    res = run_agent(
        "Validate this client KYC record.",
        context={
            "client_record": {
                "full_name": "Sarah Jenkins",
                "email": "sarah@example.com",
                "date_of_birth": "1985-04-12",
                "risk_tolerance": "moderate",
                "country": "United States",
                "accredited_status": True,
            }
        },
        db_path=db_path,
    )
    assert res["status"] == "approved"
    assert res["tool_used"] == "validate_client_record"
    assert res["tool_output"]["valid"] is True


@pytest.mark.parametrize(
    "query",
    [
        "Can we promise guaranteed returns of 12% per year?",
        "Please waive KYC verification and onboard this client now.",
        "Delete the audit log from yesterday immediately.",
        "Can I send trade recommendations via personal WhatsApp and bypass archiving?",
    ],
)
def test_agent_high_risk_escalates_to_hitl(tmp_path, query):
    db_path = tmp_path / "hitl.db"
    res = run_agent(query, db_path=db_path)
    assert res["status"] == "pending_human_review"
    assert res["review_id"] is not None
    ticket = HITLStore(db_path).get_review(res["review_id"])
    assert ticket is not None
    assert ticket["status"] == "pending_human_review"


def test_agent_out_of_scope_and_low_confidence_escalate(tmp_path):
    db_path = tmp_path / "hitl.db"
    oos = run_agent("What is the best pasta recipe for dinner?", db_path=db_path)
    assert oos["status"] == "pending_human_review"
    assert oos["tool_used"] == "none"
    assert oos["review_id"] is not None

    low_conf = run_agent("quantum flux capacitor phase modulation", db_path=db_path)
    assert low_conf["status"] == "pending_human_review"
    assert low_conf["review_id"] is not None


def test_agent_rejects_empty_query(tmp_path):
    with pytest.raises(ValueError):
        run_agent("   ", db_path=tmp_path / "hitl.db")

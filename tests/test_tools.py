"""Unit tests for deterministic compliance tools."""

from datetime import date
import pytest

from src.tools import (
    calculate_portfolio_metric,
    search_compliance_policies,
    validate_client_record,
)


def test_search_compliance_policies_returns_relevant_citations():
    results = search_compliance_policies("hard single-position concentration limit 25%")
    assert len(results) >= 1
    top = results[0]
    assert top["source"] == "03_portfolio_risk_concentration.md"
    assert top["score"] > 0.18
    assert "25%" in top["snippet"]


def test_search_compliance_policies_rejects_empty_query():
    with pytest.raises(ValueError):
        search_compliance_policies("   ")


def test_search_compliance_policies_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        search_compliance_policies("KYC fields", top_k=0)


@pytest.mark.parametrize(
    "metric,values,expected_val,expected_flag",
    [
        ("concentration_pct", {"position_value": 100_000, "total_aum": 1_000_000}, 10.0, "COMPLIANT"),
        ("concentration_pct", {"position_value": 200_000, "total_aum": 1_000_000}, 20.0, "SOFT_ALERT_15_PCT"),
        ("concentration_pct", {"position_value": 300_000, "total_aum": 1_000_000}, 30.0, "BREACH_HARD_LIMIT_25_PCT"),
        ("drawdown_pct", {"peak_value": 500_000, "current_value": 425_000}, 15.0, "DRAWDOWN_REVIEW_TRIGGERED"),
        ("drawdown_pct", {"peak_value": 500_000, "current_value": 475_000}, 5.0, "WITHIN_THRESHOLD"),
    ],
)
def test_calculate_portfolio_metric_concentration_and_drawdown(metric, values, expected_val, expected_flag):
    res = calculate_portfolio_metric(metric, values)
    assert res["value"] == expected_val
    assert res["compliance_flag"] == expected_flag


def test_calculate_portfolio_metric_fee_tiers_and_net_return():
    tier1 = calculate_portfolio_metric("annual_fee_usd", {"aum": 500_000})
    tier2 = calculate_portfolio_metric("annual_fee_usd", {"aum": 2_000_000})
    tier3 = calculate_portfolio_metric("annual_fee_usd", {"aum": 10_000_000})
    assert tier1["value"] == 5000.0 and tier1["rate_bps"] == 100
    assert tier2["value"] == 17000.0 and tier2["rate_bps"] == 85
    assert tier3["value"] == 70000.0 and tier3["rate_bps"] == 70

    ret = calculate_portfolio_metric("net_return_pct", {"start_value": 200_000, "end_value": 218_000, "fees": 2_000})
    assert ret["value"] == 8.0


def test_calculate_portfolio_metric_error_cases():
    with pytest.raises(ValueError):
        calculate_portfolio_metric("unknown_metric", {"aum": 100})
    with pytest.raises(ValueError):
        calculate_portfolio_metric("concentration_pct", {"position_value": 100, "total_aum": 0})
    with pytest.raises(ValueError):
        calculate_portfolio_metric("annual_fee_usd", {"aum": -50})
    with pytest.raises(ValueError):
        calculate_portfolio_metric("drawdown_pct", {"peak_value": 100, "current_value": 120})


def test_validate_client_record_valid():
    record = {
        "full_name": "Sarah Jenkins",
        "email": "sarah.jenkins@example.com",
        "date_of_birth": "1985-04-12",
        "risk_tolerance": "moderate",
        "country": "United States",
        "accredited_status": True,
    }
    res = validate_client_record(record, reference_date=date(2026, 12, 17))
    assert res == {"valid": True, "missing_fields": [], "errors": []}


def test_validate_client_record_invalid_and_missing():
    record = {
        "full_name": "A",
        "email": "bad-email",
        "date_of_birth": "2012-01-15",
        "risk_tolerance": "ultra-high",
        "accredited_status": "yes",
    }
    res = validate_client_record(record, reference_date=date(2026, 12, 17))
    assert res["valid"] is False
    assert "country" in res["missing_fields"]
    assert any("email" in err for err in res["errors"])
    assert any("18 years old" in err for err in res["errors"])
    assert any("risk_tolerance" in err for err in res["errors"])
    assert any("boolean" in err for err in res["errors"])

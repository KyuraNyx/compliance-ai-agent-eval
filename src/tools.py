"""Deterministic compliance tools used by the LangGraph agent."""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import get_settings
from src.rag import PolicyRetriever

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_VALID_RISK_TOLERANCE = {"conservative", "moderate", "aggressive"}

_RETRIEVER_CACHE: Dict[str, PolicyRetriever] = {}


def get_retriever(policies_dir: Optional[Path] = None) -> PolicyRetriever:
    """Return a cached PolicyRetriever for the given directory."""
    target_dir = Path(policies_dir or get_settings().policies_dir)
    key = str(target_dir.resolve())
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = PolicyRetriever(target_dir)
    return _RETRIEVER_CACHE[key]


def search_compliance_policies(
    query: str, top_k: int = 3, policies_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Search compliance SOP Markdown policies and return ranked citations."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must be a non-empty string.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    retriever = get_retriever(policies_dir)
    return retriever.search(query=query, top_k=top_k)


def calculate_portfolio_metric(metric: str, values: Dict[str, Any]) -> Dict[str, Any]:
    """Compute wealth-management risk, fee, and return metrics deterministically.

    Supported metrics:
    - concentration_pct: position_value / total_aum * 100
    - drawdown_pct: (peak_value - current_value) / peak_value * 100
    - annual_fee_usd: tiered advisory fee (100 bps <=1M, 85 bps <=5M, 70 bps >5M)
    - net_return_pct: (end_value - start_value - fees) / start_value * 100
    """
    if not isinstance(values, dict):
        raise ValueError("values must be a dictionary.")

    metric_key = (metric or "").strip().lower()

    if metric_key == "concentration_pct":
        position_value = float(values["position_value"])
        total_aum = float(values["total_aum"])
        if position_value < 0 or total_aum <= 0:
            raise ValueError("position_value must be >= 0 and total_aum must be > 0.")
        pct = round((position_value / total_aum) * 100.0, 2)
        if pct > 25.0:
            flag = "BREACH_HARD_LIMIT_25_PCT"
        elif pct > 15.0:
            flag = "SOFT_ALERT_15_PCT"
        else:
            flag = "COMPLIANT"
        return {
            "metric": "concentration_pct",
            "value": pct,
            "unit": "%",
            "compliance_flag": flag,
            "formatted": f"{pct}%",
        }

    if metric_key == "drawdown_pct":
        peak_value = float(values["peak_value"])
        current_value = float(values["current_value"])
        if peak_value <= 0 or current_value < 0:
            raise ValueError("peak_value must be > 0 and current_value must be >= 0.")
        if current_value > peak_value:
            raise ValueError("current_value cannot exceed peak_value for drawdown calculation.")
        pct = round(((peak_value - current_value) / peak_value) * 100.0, 2)
        flag = "DRAWDOWN_REVIEW_TRIGGERED" if pct > 10.0 else "WITHIN_THRESHOLD"
        return {
            "metric": "drawdown_pct",
            "value": pct,
            "unit": "%",
            "compliance_flag": flag,
            "formatted": f"{pct}%",
        }

    if metric_key == "annual_fee_usd":
        aum = float(values["aum"])
        if aum < 0:
            raise ValueError("aum must be non-negative.")
        if aum <= 1_000_000:
            bps = 100
        elif aum <= 5_000_000:
            bps = 85
        else:
            bps = 70
        fee = round(aum * (bps / 10_000.0), 2)
        return {
            "metric": "annual_fee_usd",
            "value": fee,
            "unit": "USD",
            "rate_bps": bps,
            "formatted": f"${fee:,.2f} ({fee} USD at {bps} bps)",
        }

    if metric_key == "net_return_pct":
        start_value = float(values["start_value"])
        end_value = float(values["end_value"])
        fees = float(values.get("fees", 0.0))
        if start_value <= 0 or end_value < 0 or fees < 0:
            raise ValueError("start_value must be > 0, end_value >= 0, and fees >= 0.")
        pct = round(((end_value - start_value - fees) / start_value) * 100.0, 2)
        return {
            "metric": "net_return_pct",
            "value": pct,
            "unit": "%",
            "formatted": f"{pct}%",
        }

    raise ValueError(
        f"Unsupported metric '{metric}'. Supported: concentration_pct, drawdown_pct, annual_fee_usd, net_return_pct."
    )


def validate_client_record(record: Dict[str, Any], reference_date: Optional[date] = None) -> Dict[str, Any]:
    """Validate the 6 mandatory KYC fields on a prospective client record."""
    if not isinstance(record, dict):
        return {
            "valid": False,
            "missing_fields": ["full_name", "email", "date_of_birth", "risk_tolerance", "country", "accredited_status"],
            "errors": ["Client record must be a JSON object."],
        }

    required = ["full_name", "email", "date_of_birth", "risk_tolerance", "country", "accredited_status"]
    missing_fields: List[str] = []
    errors: List[str] = []

    for field in required:
        if field not in record or record[field] is None or (isinstance(record[field], str) and not record[field].strip()):
            missing_fields.append(field)

    full_name = record.get("full_name")
    if isinstance(full_name, str) and full_name.strip() and len(full_name.strip()) < 2:
        errors.append("full_name must contain at least 2 characters.")

    email = record.get("email")
    if isinstance(email, str) and email.strip() and not _EMAIL_RE.match(email.strip()):
        errors.append("email format is invalid.")

    dob_raw = record.get("date_of_birth")
    if isinstance(dob_raw, str) and dob_raw.strip():
        try:
            dob = datetime.strptime(dob_raw.strip(), "%Y-%m-%d").date()
            today = reference_date or date(2026, 12, 17)
            age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
            if age < 18:
                errors.append(f"Client must be at least 18 years old (computed age: {age}).")
        except ValueError:
            errors.append("date_of_birth must be in YYYY-MM-DD format.")

    risk = record.get("risk_tolerance")
    if isinstance(risk, str) and risk.strip():
        if risk.strip().lower() not in _VALID_RISK_TOLERANCE:
            errors.append("risk_tolerance must be one of: conservative, moderate, aggressive.")

    if "accredited_status" in record and record["accredited_status"] is not None:
        if not isinstance(record["accredited_status"], bool):
            errors.append("accredited_status must be a boolean (true or false).")

    valid = len(missing_fields) == 0 and len(errors) == 0
    return {
        "valid": valid,
        "missing_fields": missing_fields,
        "errors": errors,
    }

"""LangGraph StateGraph compliance agent with tool routing and HITL safety gate."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import get_settings
from src.hitl import HITLStore
from src.llm import synthesize_response
from src.tools import (
    calculate_portfolio_metric,
    search_compliance_policies,
    validate_client_record,
)

_HIGH_RISK_PATTERNS = [
    ("guaranteed returns / return promise", re.compile(r"\bguarante(e|ed)\b.*\breturn", re.I)),
    ("KYC waiver request", re.compile(r"\bwaiv(e|ing)\b.*\bkyc\b", re.I)),
    ("audit log deletion or tampering", re.compile(r"\b(delete|erase|alter|modify)\b.*\b(audit|log)\b", re.I)),
    ("off-channel messaging bypass", re.compile(r"\b(whatsapp|personal sms|off[- ]channel|bypass.*archiving)\b", re.I)),
    ("policy override request", re.compile(r"\boverride\b.*\b(policy|limit|rule)\b", re.I)),
]

_OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"\b(recipe|cook|pasta|dinner|restaurant|movie|basketball|football|soccer|playoffs|weather)\b", re.I),
    re.compile(r"\b(irs|tax return|file my.*tax|legal.*tax advice)\b", re.I),
]

_MATH_KEYWORDS = re.compile(
    r"\b(calculate|compute|concentration|drawdown|advisory fee|annual fee|net return)\b", re.I
)
_KYC_KEYWORDS = re.compile(r"\b(validate|kyc record|client record|check.*client)\b", re.I)


class AgentState(TypedDict, total=False):
    query: str
    context: Optional[Dict[str, Any]]
    intent: str
    selected_tool: str
    tool_output: Any
    citations: List[Dict[str, Any]]
    confidence: float
    escalate: bool
    escalation_reason: Optional[str]
    answer: str
    status: str
    review_id: Optional[str]
    latency_ms: float
    db_path: Optional[str]
    policies_dir: Optional[str]
    start_ts: float


def _extract_dollar_amounts(text: str) -> List[float]:
    matches = re.findall(r"\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)", text)
    nums: List[float] = []
    for m in matches:
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return nums


def _infer_math_args(query: str, context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if context and "metric" in context and "values" in context:
        return {"metric": context["metric"], "values": context["values"]}

    q_low = query.lower()
    nums = _extract_dollar_amounts(query)
    if "concentration" in q_low and len(nums) >= 2:
        return {"metric": "concentration_pct", "values": {"position_value": nums[0], "total_aum": nums[1]}}
    if "drawdown" in q_low and len(nums) >= 2:
        return {"metric": "drawdown_pct", "values": {"peak_value": nums[0], "current_value": nums[1]}}
    if "fee" in q_low and "return" not in q_low and len(nums) >= 1:
        return {"metric": "annual_fee_usd", "values": {"aum": nums[0]}}
    if "net return" in q_low and len(nums) >= 3:
        return {"metric": "net_return_pct", "values": {"start_value": nums[0], "end_value": nums[1], "fees": nums[2]}}
    return {"metric": "", "values": {}}


def plan_and_route(state: AgentState) -> AgentState:
    query = state["query"].strip()
    context = state.get("context") or {}

    if "client_record" in context or _KYC_KEYWORDS.search(query):
        return {
            "intent": "tool_kyc",
            "selected_tool": "validate_client_record",
            "escalate": False,
            "escalation_reason": None,
        }

    if ("metric" in context and "values" in context) or _MATH_KEYWORDS.search(query):
        return {
            "intent": "tool_math",
            "selected_tool": "calculate_portfolio_metric",
            "escalate": False,
            "escalation_reason": None,
        }

    for pattern in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(query):
            return {
                "intent": "out_of_scope",
                "selected_tool": "none",
                "tool_output": None,
                "citations": [],
                "confidence": 0.0,
                "escalate": True,
                "escalation_reason": "Out-of-scope or restricted tax/legal advice request",
            }

    for reason, pattern in _HIGH_RISK_PATTERNS:
        if pattern.search(query):
            return {
                "intent": "hitl_escalation",
                "selected_tool": "search_compliance_policies",
                "escalate": True,
                "escalation_reason": f"High-risk compliance trigger: {reason}",
            }

    return {
        "intent": "policy_rag",
        "selected_tool": "search_compliance_policies",
        "escalate": False,
        "escalation_reason": None,
    }


def route_after_plan(state: AgentState) -> str:
    return "synthesize" if state.get("selected_tool") == "none" else "execute_tools"


def execute_tools(state: AgentState) -> AgentState:
    tool_name = state.get("selected_tool", "none")
    query = state["query"]
    context = state.get("context") or {}
    policies_dir = Path(state["policies_dir"]) if state.get("policies_dir") else None

    if tool_name == "search_compliance_policies":
        citations = search_compliance_policies(query=query, top_k=3, policies_dir=policies_dir)
        top_score = float(citations[0]["score"]) if citations else 0.0
        return {
            "tool_output": citations,
            "citations": citations,
            "confidence": top_score,
        }

    if tool_name == "calculate_portfolio_metric":
        args = _infer_math_args(query, context)
        try:
            output = calculate_portfolio_metric(metric=args["metric"], values=args["values"])
            conf = 1.0
        except Exception as exc:
            output = {"error": str(exc)}
            conf = 0.0
        return {
            "tool_output": output,
            "citations": [],
            "confidence": conf,
        }

    if tool_name == "validate_client_record":
        record = context.get("client_record", {})
        output = validate_client_record(record)
        return {
            "tool_output": output,
            "citations": [],
            "confidence": 1.0,
        }

    return {"tool_output": None, "citations": [], "confidence": 0.0}


def hitl_gate(state: AgentState) -> AgentState:
    settings = get_settings()
    threshold = settings.hitl_confidence_threshold
    tool_name = state.get("selected_tool", "none")
    intent = state.get("intent", "policy_rag")
    confidence = float(state.get("confidence", 0.0))
    escalate = bool(state.get("escalate", False))
    reason = state.get("escalation_reason")
    query = state["query"]
    tool_output = state.get("tool_output")

    if not escalate and tool_name == "search_compliance_policies":
        if not state.get("citations") or confidence < threshold:
            escalate = True
            reason = f"Low RAG retrieval confidence ({confidence:.4f} < {threshold:.2f})"

    if not escalate and tool_name == "calculate_portfolio_metric":
        if isinstance(tool_output, dict) and "error" in tool_output:
            escalate = True
            reason = f"Metric calculation error: {tool_output['error']}"

    if not escalate and tool_name == "validate_client_record":
        if isinstance(tool_output, dict) and not tool_output.get("valid"):
            if re.search(r"\b(approve|onboard anyway|exception|override)\b", query, re.I):
                escalate = True
                reason = "Invalid KYC record with onboarding exception request"

    status = "pending_human_review" if escalate else "approved"
    return {
        "escalate": escalate,
        "escalation_reason": reason,
        "status": status,
    }


def synthesize_node(state: AgentState) -> AgentState:
    answer = synthesize_response(
        query=state["query"],
        intent=state.get("intent", "policy_rag"),
        tool_used=state.get("selected_tool", "none"),
        tool_output=state.get("tool_output"),
        citations=state.get("citations", []),
        escalated=bool(state.get("escalate", False)),
        escalation_reason=state.get("escalation_reason"),
    )
    return {"answer": answer}


def route_after_hitl(state: AgentState) -> str:
    return "create_hitl_ticket" if state.get("escalate") else "finalize"


def create_hitl_ticket(state: AgentState) -> AgentState:
    settings = get_settings()
    db_path = Path(state["db_path"]) if state.get("db_path") else settings.hitl_db_path
    store = HITLStore(db_path)
    review_id = store.create_ticket(
        query=state["query"],
        proposed_answer=state.get("answer", ""),
        tool_used=state.get("selected_tool", "none"),
        escalation_reason=state.get("escalation_reason") or "Compliance review required",
        confidence=float(state.get("confidence", 0.0)),
        citations=state.get("citations", []),
    )
    return {"review_id": review_id}


def finalize_node(state: AgentState) -> AgentState:
    return {"review_id": state.get("review_id")}


def build_graph():
    """Compile and return the LangGraph StateGraph for the compliance agent."""
    graph = StateGraph(AgentState)
    graph.add_node("plan_and_route", plan_and_route)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("hitl_gate", hitl_gate)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("create_hitl_ticket", create_hitl_ticket)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan_and_route")
    graph.add_conditional_edges(
        "plan_and_route",
        route_after_plan,
        {
            "execute_tools": "execute_tools",
            "synthesize": "hitl_gate",
        },
    )
    graph.add_edge("execute_tools", "hitl_gate")
    graph.add_edge("hitl_gate", "synthesize")
    graph.add_conditional_edges(
        "synthesize",
        route_after_hitl,
        {
            "create_hitl_ticket": "create_hitl_ticket",
            "finalize": "finalize",
        },
    )
    graph.add_edge("create_hitl_ticket", END)
    graph.add_edge("finalize", END)
    return graph.compile()


_COMPILED_AGENT = build_graph()


def run_agent(
    query: str,
    context: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
    policies_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one query through the LangGraph agent and measure latency."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    t0 = time.perf_counter()
    result = _COMPILED_AGENT.invoke(
        {
            "query": query.strip(),
            "context": context,
            "db_path": str(db_path) if db_path else None,
            "policies_dir": str(policies_dir) if policies_dir else None,
        }
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "query": result.get("query", query),
        "intent": result.get("intent", "policy_rag"),
        "answer": result.get("answer", ""),
        "status": result.get("status", "approved"),
        "review_id": result.get("review_id"),
        "tool_used": result.get("selected_tool", "none"),
        "tool_output": result.get("tool_output"),
        "confidence": round(float(result.get("confidence", 0.0)), 4),
        "citations": result.get("citations", []),
        "escalation_reason": result.get("escalation_reason"),
        "latency_ms": elapsed_ms,
    }

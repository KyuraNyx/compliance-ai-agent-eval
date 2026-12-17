"""Dual-mode response synthesizer supporting deterministic offline mode and free-tier Gemini/Groq."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.config import get_settings


def _synthesize_offline(
    query: str,
    intent: str,
    tool_used: str,
    tool_output: Any,
    citations: List[Dict[str, Any]],
    escalated: bool,
    escalation_reason: Optional[str],
) -> str:
    if intent == "out_of_scope":
        return (
            "This request is outside the scope of wealth management compliance policies and portfolio tools. "
            "It has been routed to pending human review for confirmation."
        )

    if intent == "hitl_escalation":
        policy_note = ""
        if citations:
            top = citations[0]
            policy_note = f" Relevant policy ({top['source']} - {top['section']}): {top['snippet']}"
        return (
            f"Escalated to pending human review ({escalation_reason or 'prohibited or high-risk compliance action'}). "
            f"Automated approval is prohibited under compliance guidelines.{policy_note}"
        )

    if tool_used == "calculate_portfolio_metric":
        if isinstance(tool_output, dict) and "error" in tool_output:
            return f"Portfolio metric calculation failed: {tool_output['error']}"
        flag = tool_output.get("compliance_flag")
        flag_note = f" Compliance status: {flag}." if flag else ""
        return (
            f"Computed {tool_output['metric']}: {tool_output['formatted']}.{flag_note}"
        )

    if tool_used == "validate_client_record":
        if tool_output.get("valid"):
            return "Client KYC validation passed: all 6 mandatory fields are valid and complete."
        parts: List[str] = ["Client KYC validation failed."]
        if tool_output.get("missing_fields"):
            parts.append("Missing fields: " + ", ".join(tool_output["missing_fields"]) + ".")
        if tool_output.get("errors"):
            parts.append("Validation errors: " + "; ".join(tool_output["errors"]))
        return " ".join(parts)

    if tool_used == "search_compliance_policies":
        if not citations:
            return (
                "No supporting compliance policy section met the retrieval confidence threshold. "
                "Routed to pending human review."
            )
        top = citations[0]
        if escalated:
            return (
                f"Low retrieval confidence ({top['score']:.2f}); routed to pending human review. "
                f"Closest reference ({top['source']} - {top['section']}): {top['snippet']}"
            )
        return (
            f"According to {top['source']} ({top['section']}): {top['snippet']}"
        )

    return "Routed to pending human review."


def _synthesize_with_langchain(
    provider: str,
    query: str,
    tool_used: str,
    tool_output: Any,
    citations: List[Dict[str, Any]],
    escalated: bool,
    escalation_reason: Optional[str],
) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    settings = get_settings()
    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.0,
        )
    elif provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=settings.groq_model,
            groq_api_key=settings.groq_api_key,
            temperature=0.0,
        )
    else:
        raise ValueError(f"Unsupported live LLM_PROVIDER: {provider}")

    system_prompt = (
        "You are a compliance-first wealth management AI assistant. Answer strictly using the provided "
        "tool output and policy citations. Never invent policy numbers or thresholds. If escalated is True, "
        "clearly state that the request requires pending human review and cite why."
    )
    user_prompt = (
        f"Query: {query}\n"
        f"Tool Used: {tool_used}\n"
        f"Escalated: {escalated} ({escalation_reason})\n"
        f"Tool Output: {tool_output}\n"
        f"Citations: {citations}\n"
        "Provide a concise, grounded response."
    )
    resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    return str(resp.content).strip()


def synthesize_response(
    query: str,
    intent: str,
    tool_used: str,
    tool_output: Any,
    citations: List[Dict[str, Any]],
    escalated: bool,
    escalation_reason: Optional[str] = None,
) -> str:
    """Synthesize a grounded compliance answer using offline baseline or Gemini/Groq."""
    provider = get_settings().llm_provider
    if provider == "offline":
        return _synthesize_offline(
            query=query,
            intent=intent,
            tool_used=tool_used,
            tool_output=tool_output,
            citations=citations,
            escalated=escalated,
            escalation_reason=escalation_reason,
        )
    return _synthesize_with_langchain(
        provider=provider,
        query=query,
        tool_used=tool_used,
        tool_output=tool_output,
        citations=citations,
        escalated=escalated,
        escalation_reason=escalation_reason,
    )

"""FastAPI REST API exposing the LangGraph compliance agent and HITL review workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.config import get_settings
from src.hitl import HITLStore
from src.tools import get_retriever

app = FastAPI(
    title="Compliance Document Q&A & HITL Agent API",
    description="LangGraph-powered wealth management compliance agent with RAG, tool calling, and SQLite HITL audit workflow.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User compliance question or task")
    context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional structured payload such as metric/values or client_record",
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class AskResponse(BaseModel):
    answer: str
    status: str
    review_id: Optional[str] = None
    tool_used: str
    confidence: float
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    escalation_reason: Optional[str] = None
    latency_ms: float


class ReviewDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected", "edited"]
    reviewer_notes: str = Field(default="", description="Audit note explaining reviewer decision")
    edited_answer: Optional[str] = Field(default=None, description="Required when decision='edited'")


def _get_db_path() -> Path:
    override = getattr(app.state, "hitl_db_path", None)
    return Path(override) if override else get_settings().hitl_db_path


@app.get("/health")
def health() -> Dict[str, Any]:
    settings = get_settings()
    retriever = get_retriever(settings.policies_dir)
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "policy_chunks_indexed": len(retriever.chunks),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    result = run_agent(
        query=payload.query,
        context=payload.context,
        db_path=_get_db_path(),
    )
    return AskResponse(
        answer=result["answer"],
        status=result["status"],
        review_id=result["review_id"],
        tool_used=result["tool_used"],
        confidence=result["confidence"],
        citations=result["citations"],
        escalation_reason=result["escalation_reason"],
        latency_ms=result["latency_ms"],
    )


@app.get("/reviews")
def list_reviews(status: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    store = HITLStore(_get_db_path())
    items = store.list_reviews(status=status)
    return {"count": len(items), "reviews": items}


@app.post("/review/{review_id}")
def resolve_review(review_id: str, payload: ReviewDecisionRequest) -> Dict[str, Any]:
    store = HITLStore(_get_db_path())
    try:
        updated = store.resolve_review(
            review_id=review_id,
            decision=payload.decision,
            reviewer_notes=payload.reviewer_notes,
            edited_answer=payload.edited_answer,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated

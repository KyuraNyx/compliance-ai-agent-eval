# LangFlow Visual Prototyping Guide

This guide maps the repository's **LangGraph Compliance Agent** (`src/agent.py`) to a visual workflow in **LangFlow** for rapid visual prototyping, prompt experimentation, and stakeholder demos.

## Node-by-Node Mapping

| LangGraph Node (`src/agent.py`) | LangFlow Component Equivalent | Purpose |
| :--- | :--- | :--- |
| `plan_and_route` | **Prompt / Conditional Router** | Classifies query intent (Policy RAG, Portfolio Metric, KYC Validation, HITL Escalation, or Out-of-Scope) |
| `execute_tools` -> `search_compliance_policies` | **Vector Store / Retriever + Custom Python Tool** | Queries chunked compliance Markdown policies and returns top-k citations with similarity scores |
| `execute_tools` -> `calculate_portfolio_metric` | **Custom Component (Python Function)** | Computes `concentration_pct`, `drawdown_pct`, `annual_fee_usd`, and `net_return_pct` deterministically |
| `execute_tools` -> `validate_client_record` | **Custom Component (Python Function)** | Validates 6 mandatory KYC fields before client onboarding |
| `synthesize` | **ChatModel (Gemini / Groq)** + **Prompt Template** | Synthesizes grounded answer strictly from tool outputs and retrieved citations |
| `hitl_gate` | **Conditional Router (`If-Else`) + Webhook/REST Output** | Routes low-confidence (`score < 0.18`), out-of-scope, or high-risk requests to `POST /ask` -> SQLite HITL queue |

## Using LangFlow Alongside This Repo

1. **Prototype Prompts Visually:** Use LangFlow's ChatModel + Prompt nodes to iterate on compliance grounding instructions and test Gemini or Groq free-tier responses interactively.
2. **Import Custom Tools:** Copy the deterministic functions from `src/tools.py` (`calculate_portfolio_metric`, `validate_client_record`) into LangFlow Custom Python Tool components so your visual flow shares the exact same business logic tested by `pytest`.
3. **Export & Test in Code:** Keep `src/agent.py` (LangGraph) + `src/api.py` (FastAPI) + `tests/` as the source of truth for automated `pytest` verification and reproducible benchmarking.

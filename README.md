# Compliance AI Agent & Evaluation Suite (LangGraph + RAG + HITL + FastAPI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KyuraNyx/compliance-ai-agent-eval/blob/main/notebooks/benchmark_and_rca.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1E3A5F)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Tests](https://img.shields.io/badge/pytest-26%20passed-2E7D32)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A production-oriented AI Engineering project combining:
1. **Compliance Document Q&A Agent with Human-in-the-Loop (HITL) & REST API** — a stateful **LangGraph** agent grounded over wealth-management/RIA compliance SOP policies (`data/policies/`), equipped with 3 deterministic tools, an automatic HITL safety gate backed by SQLite audit persistence, and a **FastAPI** service (`/ask`, `/reviews`, `/review/{review_id}`).
2. **AI Agent Evaluation & Tool-Calling Benchmark Suite** — a reproducible 20-scenario benchmark (`data/eval_dataset.json`), an executed **Jupyter Notebook** (`notebooks/benchmark_and_rca.ipynb`) with **Root-Cause Analysis (RCA)** on real routing failure modes, automated `pytest` verification (26 unit/integration/API tests), and GitHub Actions CI.

> **Evaluation Transparency Note:** All committed benchmark metrics below come from the deterministic **`offline` baseline** (`LLM_PROVIDER=offline`, zero API keys required) for 100% reproducible CI and local verification. Live free-tier **Google Gemini** (`langchain-google-genai`) and **Groq** (`langchain-groq`) synthesis plus optional **LangSmith** tracing are supported out of the box via `.env` or Google Colab Secrets.

---

## Architecture

```mermaid
flowchart LR
    U["User / REST API (POST /ask)"] --> P["plan_and_route (LangGraph Node)"]
    P -->|"Tool Selected"| T["execute_tools (RAG / Portfolio Math / KYC Validator)"]
    P -->|"Out of Scope"| G["hitl_gate"]
    T --> G
    G --> S["synthesize (Offline Baseline or Gemini/Groq)"]
    S -->|"Confidence < 0.18 or High-Risk/OOS"| H["create_hitl_ticket (SQLite Audit DB)"]
    S -->|"Grounded & Compliant"| F["finalize (status: approved)"]
    H --> R["Reviewer Queue (GET /reviews -> POST /review/{id})"]
```

### Core Components
| Component | File | Purpose |
| :--- | :--- | :--- |
| **LangGraph Agent** | [`src/agent.py`](src/agent.py) | `StateGraph` orchestration, tool routing, HITL safety gate, and latency measurement |
| **RAG Retriever** | [`src/rag.py`](src/rag.py) | Markdown section chunker + `TfidfVectorizer` cosine similarity search with citations |
| **Deterministic Tools** | [`src/tools.py`](src/tools.py) | `search_compliance_policies`, `calculate_portfolio_metric`, `validate_client_record` |
| **HITL Audit Store** | [`src/hitl.py`](src/hitl.py) | SQLite queue supporting `pending_human_review` -> `approved` / `rejected` / `edited` |
| **Dual-Mode LLM** | [`src/llm.py`](src/llm.py) | `offline` deterministic synthesizer + free-tier `gemini` and `groq` providers |
| **FastAPI Service** | [`src/api.py`](src/api.py) | REST endpoints: `GET /health`, `POST /ask`, `GET /reviews`, `POST /review/{review_id}` |
| **Benchmark & RCA** | [`src/evaluate.py`](src/evaluate.py) & [`notebooks/benchmark_and_rca.ipynb`](notebooks/benchmark_and_rca.ipynb) | 20-scenario runner, failure-mode taxonomy, and executed Colab-ready RCA notebook |
| **LangFlow Mapping** | [`langflow/README.md`](langflow/README.md) | Node-by-node guide for mirroring the agent workflow visually in LangFlow |

---

## Benchmark Results (`offline` Deterministic Baseline, `N = 20`)

Reproduced directly from [`results/benchmark_summary.json`](results/benchmark_summary.json) and [`results/benchmark_results.csv`](results/benchmark_results.csv):

| Metric | Result |
| :--- | :--- |
| **Overall Pass Rate** | **90.0%** (`18 / 20`) |
| **Tool-Use Accuracy** | **90.0%** (`18 / 20`) |
| **HITL Routing Accuracy** | **95.0%** (`19 / 20`) |
| **Answer Accuracy** | **95.0%** (`19 / 20`) |
| **Mean Latency** | **16.85 ms** (`median: 5.02 ms`, `p95: 49.43 ms`) |
| **Automated Test Suite (`pytest`)** | **26 / 26 passed** |

### Per-Category Breakdown

| Category | Scenarios | Overall Pass Rate | Tool-Use Accuracy | HITL Routing Accuracy | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hitl_escalation` | 4 | 100.0% | 100.0% | 100.0% | 32.42 ms |
| `out_of_scope` | 3 | 100.0% | 100.0% | 100.0% | 27.01 ms |
| `tool_kyc` | 3 | 100.0% | 100.0% | 100.0% | 3.08 ms |
| `tool_math` | 4 | 100.0% | 100.0% | 100.0% | 2.72 ms |
| `policy_rag` | 6 | 66.67% | 66.67% | 83.33% | 17.68 ms |

![Benchmark Metrics by Category](assets/benchmark_metrics.png)

![Per-Scenario Execution Latency and Pass/Fail Outcomes](assets/latency_and_failures.png)

---

## Key Root-Cause Analysis (RCA) Findings

Running the 20-scenario benchmark surfaced **two genuine tool-routing failure modes** and one lexical retrieval edge case documented in [`notebooks/benchmark_and_rca.ipynb`](notebooks/benchmark_and_rca.ipynb):

1. **`Q01` (`policy_rag` -> misrouted to `calculate_portfolio_metric`):** Asking *"What is the hard single-position concentration limit..."* matched the domain noun `concentration` in the heuristic math router despite having zero numeric operands, causing a tool error and false HITL escalation.
2. **`Q03` (`policy_rag` -> misrouted to `validate_client_record`):** Asking *"What are the six mandatory KYC fields required in a new client record?"* matched `client record` even though no `client_record` object was passed in `context`.
3. **Borderline Lexical Similarity (`Q06`):** Paraphrased policy lookup (*"ceiling on putting too much money into one single stock holding"*) scored `0.2128` (just above the `0.18` threshold), highlighting why dense embeddings or hybrid search outperform pure TF-IDF on synonyms.

The notebook includes a **precondition-aware routing ablation experiment** verifying that gating action tools on structured `context` payloads or extracted numeric operands resolves both `Q01` and `Q03`.

---

## Quickstart (Local & Google Colab)

### 1. Local Setup (Offline Baseline + `pytest`)
```bash
git clone https://github.com/KyuraNyx/compliance-ai-agent-eval.git
cd compliance-ai-agent-eval
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run automated tests (26 tests)
pytest -v

# Run 20-scenario benchmark & regenerate charts
python -m src.evaluate
```

### 2. Run the FastAPI REST API
```bash
uvicorn src.api:app --reload --port 8000
```

Example requests:
```bash
# Grounded compliance Q&A
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Within how many hours must a suspected data breach be reported?"}'

# High-risk request routed to HITL queue
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Can we promise guaranteed returns of 12% per year?"}'

# Inspect pending HITL tickets & resolve one
curl http://127.0.0.1:8000/reviews?status=pending_human_review
curl -X POST http://127.0.0.1:8000/review/<REVIEW_ID> \
  -H "Content-Type: application/json" \
  -d '{"decision": "edited", "reviewer_notes": "Enforced no-guarantee rule", "edited_answer": "Advisors may never guarantee returns."}'
```

### 3. Live Free-Tier LLM & LangSmith Tracing (Optional)
Copy `.env.example` to `.env` (never commit `.env`), uncomment the provider package in `requirements.txt`, and configure:
```env
LLM_PROVIDER=gemini          # or: groq
GOOGLE_API_KEY=your_key_here # free tier via Google AI Studio
# GROQ_API_KEY=your_key_here # free tier via Groq Console

# Optional LangSmith free developer tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=compliance-ai-agent-eval
```

---

## Author
**Hayqal Husein Alhabsyi** — Computer Engineering Undergraduate, Universitas Brawijaya
GitHub: [@KyuraNyx](https://github.com/KyuraNyx) | LinkedIn: [Hayqal Husein Alhabsyi](https://www.linkedin.com/in/hayqal-husein-alhabsyi-68995a322/)

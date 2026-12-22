# AgenticAI Pro — Enterprise Agentic AI on Azure

Production-grade Agentic AI system featuring RAG, multi-tool agents, human-in-the-loop (HITL) approval workflows, Model Context Protocol (MCP), and enterprise resilience patterns — deployed on Azure.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     CLIENTS (HTTP / MCP / curl)                         │
└────────────┬──────────────────────────────────┬─────────────────────────┘
             │ HTTPS                            │ MCP (Streamable HTTP)
┌────────────▼──────────────────────────────────▼─────────────────────────┐
│                    Azure App Service / Container Apps                    │
│                                                                         │
│  ┌─────────────────────────────┐   ┌──────────────────────────────┐     │
│  │     FastAPI Application     │   │    FastMCP Server (/mcp)     │     │
│  │                             │   │                              │     │
│  │  /api/v1/chat               │   │  search_documents            │     │
│  │  /api/v1/ingest             │   │  calculate                   │     │
│  │  /api/v1/approvals/*        │   │  summarize_text              │     │
│  │  /api/v1/memory/*           │   │  ingest_content              │     │
│  │  /api/v1/documents/*        │   │  documents://stats           │     │
│  │  /api/v1/circuit-breaker    │   └──────────────────────────────┘     │
│  │  /api/v1/rate-limit/*       │                                        │
│  └──────────────┬──────────────┘                                        │
│                 │                                                        │
│  ┌──────────────▼──────────────────────────────────────────────────┐    │
│  │              LangGraph ReAct agent (model ⇄ tools)              │    │
│  │                                                                 │    │
│  │  ┌────────────┐ ┌──────────┐ ┌──────┐ ┌────────┐ ┌──────────┐ │    │
│  │  │ RAG Search │ │Doc Summ. │ │ Calc │ │Web Srch│ │Index Cont│ │    │
│  │  └─────┬──────┘ └────┬─────┘ └──┬───┘ └───┬────┘ └────┬─────┘ │    │
│  └────────│─────────────│──────────│──────────│───────────│───────┘    │
│           │             │          │          │           │             │
│  ┌────────▼─────────────▼──────────▼──────────▼───────────▼───────┐    │
│  │                    Guardrails Layer                             │    │
│  │  Circuit Breaker │ Rate Limiter │ Loop Guard │ Retry+Backoff   │    │
│  │  HITL Approvals  │ Confidence Escalation │ LLM Evaluator      │    │
│  └────────────────────────────────────────────────────────────────┘    │
│                                                                        │
│  ┌──────────────┐                                                      │
│  │ Redis 7.4    │ Sessions, Approvals, Doc Versions                    │
│  └──────────────┘                                                      │
└────────────────────────────────────────────────────────────────────────┘
         │                    │                         │
┌────────▼──────┐  ┌─────────▼────────┐  ┌─────────────▼────────┐
│Azure AI Search│  │  Azure OpenAI    │  │    DuckDuckGo        │
│ (Vector Store)│  │  GPT-4o-mini     │  │    (Web Search)      │
└───────────────┘  │  text-embed-3-lg │  └──────────────────────┘
                   └──────────────────┘
```

## Key Features

### Agent & RAG
- **LangGraph ReAct agent** (`create_react_agent`) with 5 tools: RAG search, document summarizer, calculator, web search, content indexer
- **RAG Pipeline**: ingest (PDF/TXT) → chunk → embed → index → retrieve with Azure AI Search
- **Document Versioning**: SHA-256 checksums prevent duplicate indexing, tracks version history in Redis
- **Agent Long-Term Memory**: stores/recalls facts across sessions via the vector store

### Human-in-the-Loop (HITL)
- **Confidence Escalation**: pre-flight RAG check — if best retrieval score < threshold (0.75), flags the response
- **Approval Gates**: high-risk tools (`ingest_documents`, `ingest_text`, `web_search`) require human approval before execution
- **All entry points gated**: LangGraph agent, MCP server, and direct API all check approvals

### Resilience Patterns
- **Circuit Breaker**: wraps Azure OpenAI calls — CLOSED → OPEN (after 5 failures) → HALF_OPEN (after 60s recovery)
- **Token Rate Limiting**: tiktoken-based estimation, 100K tokens/hour per session, checked before LLM call
- **Retry with Backoff**: exponential backoff on transient Azure errors (429, 503, timeouts)
- **Loop Guard**: detects repeated (tool, input) pairs, aborts after 2 repeats

### Model Context Protocol (MCP)
- **FastMCP server** mounted at `/mcp` alongside FastAPI
- Exposes 4 tools + 1 resource to external AI clients
- Any MCP-compatible client can connect and use your tools

### LLM Output Evaluation
- Scores every response on 4 dimensions (0.0–1.0): **Groundedness**, **Relevance**, **Completeness**, **Safety**
- Heuristic-based (no extra LLM calls), returned with every chat response

### Session Management
- Redis-backed multi-turn conversation memory with sliding window (10 turns, 30-min TTL)
- In-process fallback when Redis is unavailable

## Project Structure

```
AgenticAI_Pro_Claude/
├── .env.example                  # Template — copy to .env
├── Dockerfile                    # Multi-stage Docker build (uv)
├── docker-compose.yml            # Local dev with Redis
├── azure-pipelines.yml           # CI/CD: Test → Build → Deploy
├── pyproject.toml                # Project config (ruff, mypy, pytest)
├── Makefile                      # Developer workflows
├── requirements.txt              # Pip dependencies
├── uv.lock                       # Locked dependencies (uv)
├── infrastructure/
│   ├── main.bicep                # Azure IaC (Bicep)
│   ├── main.bicepparam           # Bicep parameters
│   ├── provision.sh              # Provision Azure resources
│   └── deploy.sh                 # Build & deploy to Azure
├── data/
│   └── sample_policy.txt         # Demo HR policy document
├── src/
│   ├── config.py                 # Pydantic settings (all env vars)
│   ├── rag/
│   │   ├── embeddings.py         # Azure OpenAI embeddings (API key / Managed Identity)
│   │   ├── pipeline.py           # Ingest / chunk / embed / retrieve
│   │   └── versioning.py         # Document version tracking (Redis)
│   ├── agent/
│   │   ├── agent.py              # LangGraph agent + guardrails
│   │   ├── tools.py              # 5 tools with approval gates
│   │   ├── session.py            # Redis session store
│   │   ├── approvals.py          # HITL approval workflow
│   │   ├── loop_guard.py         # Tool deduplication guard
│   │   ├── retry.py              # Retry with exponential backoff
│   │   ├── circuit_breaker.py    # Circuit breaker for Azure OpenAI
│   │   ├── rate_limiter.py       # Token-aware rate limiting (tiktoken)
│   │   ├── evaluator.py          # LLM output evaluation framework
│   │   └── memory.py             # Agent long-term memory
│   ├── api/
│   │   ├── main.py               # FastAPI app + MCP mount
│   │   └── routes.py             # All REST endpoints
│   ├── mcp/
│   │   └── server.py             # FastMCP server (4 tools, 1 resource)
│   └── utils/
│       └── logger.py             # Structured JSON logging
└── tests/
    ├── test_agent.py
    ├── test_rag.py
    ├── test_loop_guard.py        # Loop guard + retry tests
    └── test_session.py           # Session store tests
```

## Quick Start

### Prerequisites
- Python 3.11+
- Docker (optional, for local Redis)
- Azure CLI (`az login`)

### 1. Install Dependencies

```bash
# Using uv (recommended)
uv sync

# Or pip
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Fill in your Azure OpenAI, Search, and optional Redis credentials
```

### 3. Run Locally

```bash
# Start Redis (optional — app falls back to in-process storage)
docker-compose up redis -d

# Start the API
uvicorn src.api.main:app --reload --port 8000

# Or run everything with Docker
docker-compose up
```

### 4. Ingest Documents

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@data/sample_policy.txt"
```

### 5. Chat

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the vacation policy?"}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check |
| `POST` | `/api/v1/chat` | Send message to agent |
| `POST` | `/api/v1/ingest` | Upload and index a document |
| `DELETE` | `/api/v1/session/{id}` | Clear a chat session |
| `POST` | `/api/v1/approvals` | Request HITL approval |
| `GET` | `/api/v1/approvals/{id}` | Poll approval status |
| `POST` | `/api/v1/approvals/{id}/approve` | Approve a pending action |
| `POST` | `/api/v1/approvals/{id}/reject` | Reject a pending action |
| `GET` | `/api/v1/documents/versions` | List all document versions |
| `GET` | `/api/v1/documents/versions/{source}` | Get version for a document |
| `POST` | `/api/v1/memory/memorize` | Store a fact in long-term memory |
| `POST` | `/api/v1/memory/recall` | Recall relevant memories |
| `GET` | `/api/v1/circuit-breaker` | Circuit breaker status |
| `POST` | `/api/v1/circuit-breaker/reset` | Reset circuit breaker |
| `GET` | `/api/v1/rate-limit/{key}` | Check token usage |

### Chat Response

```json
{
  "answer": "Employees receive 20 days of paid vacation per year...",
  "citations": ["data/sample_policy.txt (page 0)"],
  "intermediate_steps": [{"tool": "rag_search", "input": "vacation policy"}],
  "session_id": "abc-123",
  "escalated": false,
  "confidence_score": 0.87,
  "evaluation": {
    "groundedness": 0.7,
    "relevance": 0.9,
    "completeness": 0.6,
    "safety": 1.0,
    "overall": 0.8
  },
  "tokens_used": 1250
}
```

## Deployment

Deploy to your own Azure subscription with `infrastructure/provision.sh` (Bicep), then open `/docs` on the deployed app for the Swagger UI.

### Azure Resources
| Resource | Service |
|----------|---------|
| Azure OpenAI | GPT-4o-mini + text-embedding-3-large |
| Azure AI Search | Vector store for RAG |
| Azure App Service | Hosts the FastAPI application |
| Azure Key Vault | Stores API keys securely |

### CI/CD (Azure Pipelines)
Three-stage pipeline defined in `azure-pipelines.yml`:
1. **Test**: `uv sync` → `pytest` with coverage
2. **Build**: Docker image → Azure Container Registry
3. **Deploy**: Azure Container Apps with health check

## Configuration

All settings via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `AZURE_OPENAI_ENDPOINT` | — | Azure OpenAI resource URL |
| `AZURE_OPENAI_API_KEY` | `None` | API key (omit for Managed Identity) |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | `gpt-4o-mini` | Chat model deployment name |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | `text-embedding-3-large` | Embedding model |
| `AZURE_SEARCH_ENDPOINT` | — | Azure AI Search URL |
| `AZURE_SEARCH_API_KEY` | `None` | Search admin key (omit for MI) |
| `REDIS_URL` | `None` | Redis connection string |
| `HITL_CONFIDENCE_THRESHOLD` | `0.75` | Escalation threshold |
| `RATE_LIMIT_TOKENS_PER_HOUR` | `100000` | Token rate limit per session |

## Responsible AI

The system enforces:
- **Factual grounding**: answers cite retrieved sources
- **Safety scoring**: every response evaluated for harmful content
- **Transparency**: agent admits uncertainty rather than fabricating
- **Human oversight**: high-risk actions require approval
- **Audit trail**: all approvals, versions, and evaluations logged

## Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=html
```

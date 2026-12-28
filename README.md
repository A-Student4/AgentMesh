# AgentMesh

Multi-agent company intelligence system. Given a company name, deploys parallel research agents across news, technology, and competitive landscape, builds a Neo4j knowledge graph of entity relationships, stores research embeddings in pgvector, and synthesises an executive briefing via Graph RAG. Exposed as an MCP server consumable by any Claude-based workflow.

![CI](https://github.com/A-Student4/AgentMesh/actions/workflows/ci.yml/badge.svg)

## What it produces

```json
{
  "company": "Anthropic",
  "summary": "AI safety company building large language models...",
  "technology": "Constitutional AI, Claude model family, API platform...",
  "competitive_position": "Differentiated by safety focus and Constitutional AI...",
  "key_themes": ["AI safety", "enterprise API", "model alignment"],
  "risks": ["regulatory uncertainty", "compute costs"],
  "opportunities": ["enterprise adoption", "agent ecosystem"],
  "confidence": 0.87
}
```

## Stack

Python · FastAPI · Neo4j · pgvector (inside PostgreSQL) · Redis · Ollama (Llama 3.2) · Gemini 2.5 Pro · MCP · Docker Compose

## Architecture

```
POST /research
      │
      ├── Redis cache check (TTL 1 hour)
      │
      └── asyncio.gather ─────────────────────────────────────┐
              ├── NewsAgent ──> Tavily ──> Neo4j + pgvector    │
              ├── TechAgent ──> Tavily ──> Neo4j + pgvector    │
              └── CompetitorAgent ──> Tavily ──> Ollama ──> Neo4j + pgvector
                                                               │
                                                    SynthesisAgent
                                                    ├── Neo4j graph traversal
                                                    ├── pgvector semantic search
                                                    └── Gemini 2.5 Pro
                                                               │
                                                    Redis cache write
                                                               │
                                                      JSON response
```

## Key design decisions

**Neo4j for the knowledge graph** — Neo4j stores each relationship as a direct pointer between nodes (index-free adjacency), so the cost of a hop depends on how many relationships that node has, not on the size of the whole dataset. The same multi-hop query in SQL is a chain of JOINs, each needing an index lookup or a scan. When the synthesis agent asks for everything connected to a company, Neo4j follows pointers from one node.

**asyncio.gather for parallel agents** — all three research agents are I/O-bound, spending almost all execution time waiting for network responses (Tavily, Gemini embedding API, Ollama). gather overlaps the waiting, so wall-clock time is close to the slowest agent rather than the sum. The Tavily, Ollama and Gemini SDKs are synchronous, so each call is handed to a worker thread with `asyncio.to_thread`; called directly they would block the event loop and gather would do nothing (see [Measured concurrency](#measured-concurrency)).

**Ollama for competitor analysis** — competitive analysis is bounded structured reasoning that a local 3B model handles reliably. Using Gemini 2.5 Pro here costs 10x more for no meaningful quality improvement. Frontier model reserved for synthesis where complex multi-source reasoning justifies the cost.

**pgvector inside Postgres** — vector search without a separate service. SQL queries directly over embeddings. No additional infrastructure to manage. Appropriate at this scale.

**Graph RAG synthesis** — the synthesis agent first traverses Neo4j to get all entity nodes connected to the company (articles, tech sources, competitor analysis), then performs a pgvector semantic search scoped to that company. Combining graph traversal for entity context with vector search for semantic relevance reduces retrieval noise compared to pure vector search — the pattern from Microsoft's GraphRAG paper.

**MCP server** — exposes AgentMesh as a tool callable by any Claude-based workflow. The research_company tool is natively consumable by Claude Desktop or any agentic platform using MCP.

## Measured concurrency

The first version of this project awaited nothing that actually yielded: every SDK call inside the agents was a blocking call made straight from a coroutine. `asyncio.gather` therefore ran the agents one after another, and the event loop was frozen for the whole request. The benchmark below showed it (speed-up 1.00x), and the fix was to move each blocking call to a worker thread, send the tech agent's two searches together, and embed chunks concurrently behind a semaphore of 4.

`python -m benchmarks.bench_orchestration` runs the real agent code against in-memory fakes whose calls block for a fixed time (search 1.0 s, advanced search 2.5 s, one embedding 0.2 s, local LLM 6.0 s). Median of 5 rounds, simulated seconds:

| Research stage (3 agents) | Before (`fd60958`) | After |
| --- | --- | --- |
| News agent alone | 4.11 | 2.92 |
| Tech agent alone | 4.01 | 1.62 |
| Competitor agent alone | 7.41 | 7.21 |
| All three, one after another | 15.53 | 11.75 |
| All three, `asyncio.gather` | 15.53 | **7.22** |

That is a 2.15x shorter research stage (15.53 s to 7.22 s), and it now costs the same as the slowest single agent. The ceiling is the local LLM call: no amount of orchestration makes the stage faster than its slowest agent, so the next gain would come from a smaller or GPU-served model, not more concurrency.

Those latencies are assumptions, so the same comparison was repeated against the live services.

### Against the live APIs

`python -m benchmarks.bench_live --rounds 3 --pause 20` makes real Tavily searches and real Gemini embedding calls for the news and tech agents. PostgreSQL and Neo4j are replaced by in-memory fakes, and the competitor agent is left out because it needs a local Ollama model. Each round uses a different company. Run on 28 December 2026 from a laptop on a home connection, seconds:

| News + tech agents | Before (`fd60958`) | After (`f80b273`) |
| --- | --- | --- |
| Round 1, one after another / `gather` | 8.32 / 7.88 | 4.63 / 1.98 |
| Round 2, one after another / `gather` | 7.93 / 7.87 | 3.68 / 3.40 |
| Round 3, one after another / `gather` | 7.75 / 7.87 | 6.47 / 2.08 |
| Median, one after another | 7.93 | 4.63 |
| Median, `asyncio.gather` | 7.87 | **2.08** |

Before the fix `gather` bought nothing on the real services either (1.01x). After it the median request is 3.8x shorter (7.87 s to 2.08 s).

How far to trust this: it is three rounds per version, the two versions ran a few minutes apart, and live latency varies (round 2 after the fix took 3.40 s). The direction and rough size are clear; the second decimal place is not. The old commit was run with one change, the embedding model name, because the model it used has since been retired by Google.

Every `POST /research` response also includes per-agent `seconds` and the total `research_seconds`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

18 tests run the real agents and orchestrator against in-memory fakes, with no API keys, Docker or network. They cover the concurrency guarantees (agents overlap, the event loop stays responsive, embedding requests are capped), caching, and failure handling: if one agent fails the other two still produce a briefing, the failure is reported in the response, and the partial result is not cached. CI runs them on Python 3.12 and 3.13.

## Quick start

```bash
git clone https://github.com/A-Student4/agentmesh.git
cd agentmesh

# Copy env file and add your API keys
cp .env.example .env

# Start all services
docker-compose up -d

# Pull the local LLM (one time, ~2GB)
docker-compose exec ollama ollama pull llama3.2

# Install Python dependencies
pip install -r requirements.txt

# Run
uvicorn app.main:app --reload
```

**Environment variables required:**
```
TAVILY_API_KEY=
GEMINI_API_KEY=
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=agentmesh123
POSTGRES_URL=postgresql://postgres:agentmesh123@localhost:5432/agentmesh
REDIS_URL=redis://localhost:6379
```

**Research a company:**
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"company": "Anthropic"}'
```

## Project structure

```
app/
  core/
    connections.py    DB connection pools (Postgres, Neo4j, Redis)
    embeddings.py     Gemini embedding wrapper (DOCUMENT + QUERY task types)
    cache.py          Redis TTL cache helpers
  agents/
    base.py           Abstract BaseAgent with shared store_chunks() and merge_company_node()
    news.py           Tavily news search + Neo4j Article nodes
    tech.py           Tavily tech research + Neo4j TechSource nodes
    competitor.py     Tavily search + Ollama structured analysis
    synthesis.py      Graph RAG synthesis via Neo4j + pgvector + Gemini 2.5 Pro
  orchestrator.py     Cache check, parallel agents, synthesis; shared by the API and MCP server
  api/
    research.py       POST /research endpoint
mcp_server.py         MCP tool server (stdio transport)
docker-compose.yml    Postgres/pgvector, Neo4j, Redis, Ollama
tests/                Unit tests and the in-memory fakes they run against
benchmarks/           Orchestration benchmark
```

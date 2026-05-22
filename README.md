# AgentMesh

Multi-agent company intelligence system. Given a company name, deploys parallel research agents across news, technology, and competitive landscape, builds a Neo4j knowledge graph of entity relationships, stores research embeddings in pgvector, and synthesises an executive briefing via Graph RAG. Exposed as an MCP server consumable by any Claude-based workflow.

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

**Neo4j for the knowledge graph** — multi-hop relationship traversal is O(1) per hop in a graph database versus O(n×m) JOIN chains in SQL. When the synthesis agent queries all entities connected to a company, Neo4j follows pointers rather than scanning tables.

**asyncio.gather for parallel agents** — all three research agents are I/O-bound, spending almost all execution time waiting for network responses (Tavily, Gemini embedding API, Ollama). gather fires all three concurrently on a single thread. Total wall-clock time equals the slowest agent, not the sum — roughly 3x faster than sequential execution.

**Ollama for competitor analysis** — competitive analysis is bounded structured reasoning that a local 3B model handles reliably. Using Gemini 2.5 Pro here costs 10x more for no meaningful quality improvement. Frontier model reserved for synthesis where complex multi-source reasoning justifies the cost.

**pgvector inside Postgres** — vector search without a separate service. SQL queries directly over embeddings. No additional infrastructure to manage. Appropriate at this scale.

**Graph RAG synthesis** — the synthesis agent first traverses Neo4j to get all entity nodes connected to the company (articles, tech sources, competitor analysis), then performs a pgvector semantic search scoped to that company. Combining graph traversal for entity context with vector search for semantic relevance reduces retrieval noise compared to pure vector search — the pattern from Microsoft's GraphRAG paper.

**MCP server** — exposes AgentMesh as a tool callable by any Claude-based workflow. The research_company tool is natively consumable by Claude Desktop or any agentic platform using MCP.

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
    embeddings.py     Gemini text-embedding-004 wrapper (DOCUMENT + QUERY task types)
    cache.py          Redis TTL cache helpers
  agents/
    base.py           Abstract BaseAgent with shared store_chunks() and merge_company_node()
    news.py           Tavily news search + Neo4j Article nodes
    tech.py           Tavily tech research + Neo4j TechSource nodes
    competitor.py     Tavily search + Ollama structured analysis
    synthesis.py      Graph RAG synthesis via Neo4j + pgvector + Gemini 2.5 Pro
  api/
    research.py       Orchestration endpoint
mcp_server.py         MCP tool server (stdio transport)
docker-compose.yml    Postgres/pgvector, Neo4j, Redis, Ollama
```

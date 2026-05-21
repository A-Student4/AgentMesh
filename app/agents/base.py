# app/agents/base.py
# Abstract base class shared by all four agents (News, Tech, Competitor, Synthesis).
# Holds shared state (DB connections, company name) and shared behaviour (store chunks, merge node).
# Avoids copy-pasting these methods into four separate agent files.

from abc import ABC, abstractmethod  # ABC = Abstract Base Class machinery from Python standard lib
import asyncpg                       # type hint for the connection pool parameter
from app.core.embeddings import embed_text  # used in store_chunks to generate vectors


class BaseAgent(ABC):
    # Inheriting from ABC marks this class as abstract.
    # You cannot instantiate BaseAgent() directly — only its concrete subclasses.

    def __init__(self, pool: asyncpg.Pool, neo4j_driver, company: str):
        # Store all three on self so every method in subclasses can access them
        # without passing them as arguments on every call.
        self.pool    = pool          # asyncpg connection pool → Postgres
        self.driver  = neo4j_driver  # AsyncGraphDatabase driver → Neo4j
        self.company = company       # the company name being researched (e.g. "LEC AI")

    @abstractmethod
    async def run(self) -> dict:
        # @abstractmethod means every subclass MUST override this method.
        # If a subclass forgets, Python raises TypeError at class definition time,
        # not at call time — you catch the bug before it reaches production.
        # The return type dict is what the orchestrator collects after gather().
        pass

    async def merge_company_node(self):
        # MERGE in Cypher = "find this node if it exists, create it if it doesn't."
        # Running MERGE multiple times with the same {name} is safe — it never creates duplicates.
        # All agents call this first so the Company node always exists before they
        # try to create relationships pointing to it.
        async with self.driver.session() as session:
            await session.run(
                "MERGE (c:Company {name: $name})",
                name=self.company  # $name is a Cypher parameter — prevents injection
            )

    async def store_chunks(self, texts: list[str], agent_name: str):
        # Guard: if texts is an empty list, don't bother acquiring a DB connection.
        if not texts:
            return

        # acquire() borrows one connection from the pool.
        # `async with` returns it automatically when the block exits (even on exception).
        async with self.pool.acquire() as conn:
            for text in texts:
                # Skip blank strings and very short snippets — they produce low-quality embeddings
                # and waste Gemini API quota. 20 chars is roughly 3-4 words minimum.
                if not text or len(text.strip()) < 20:
                    continue

                # Truncate to 4000 chars before embedding.
                # Each chunk is a standalone piece of information; truncating here is fine
                # because embed_text also has its own 8000-char limit as a safety net.
                embedding = await embed_text(text[:4000])

                # Parameterised INSERT — $1..$4 are positional placeholders for asyncpg.
                # asyncpg encodes the embedding list as a Postgres vector type because we
                # called register_vector when creating the pool in connections.py.
                await conn.execute(
                    "INSERT INTO research_chunks(company,agent,content,embedding) VALUES($1,$2,$3,$4)",
                    self.company,   # $1
                    agent_name,     # $2 — "news", "tech", or "competitor"
                    text,           # $3 — raw text stored alongside the embedding for retrieval
                    embedding       # $4 — list of 768 floats, stored as vector column
                )

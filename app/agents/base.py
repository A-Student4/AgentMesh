# app/agents/base.py
# Abstract base class shared by all four agents (News, Tech, Competitor, Synthesis).
# Holds shared state (DB connections, company name) and shared behaviour (store chunks, merge node).
# Avoids copy-pasting these methods into four separate agent files.

import asyncio
from abc import ABC, abstractmethod  # ABC = Abstract Base Class machinery from Python standard lib
import asyncpg                       # type hint for the connection pool parameter
from app.core.embeddings import embed_text  # used in store_chunks to generate vectors

# Maximum number of embedding requests in flight at once per agent.
EMBED_CONCURRENCY = 4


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
        # Skip blank strings and very short snippets — they produce low-quality embeddings
        # and waste Gemini API quota. 20 chars is roughly 3-4 words minimum.
        texts = [t for t in texts if t and len(t.strip()) >= 20]

        # Guard: nothing worth storing, so don't call the API or touch the database.
        if not texts:
            return

        # Embed all chunks at the same time instead of one after another.
        # The semaphore caps how many requests are in flight, so a large batch
        # cannot trip the embedding API's rate limit.
        limit = asyncio.Semaphore(EMBED_CONCURRENCY)

        async def embed(text: str) -> list[float]:
            async with limit:
                # Truncate to 4000 chars before embedding.
                # Each chunk is a standalone piece of information; truncating here is fine
                # because embed_text also has its own 8000-char limit as a safety net.
                return await embed_text(text[:4000])

        embeddings = await asyncio.gather(*[embed(t) for t in texts])

        # acquire() borrows one connection from the pool, and only once the embeddings
        # are ready, so the connection is not held idle during the API calls.
        # `async with` returns it automatically when the block exits (even on exception).
        async with self.pool.acquire() as conn:
            # Parameterised INSERT — $1..$4 are positional placeholders for asyncpg.
            # executemany sends every row in one round trip. asyncpg encodes each
            # embedding list as a Postgres vector type because we called
            # register_vector when creating the pool in connections.py.
            await conn.executemany(
                "INSERT INTO research_chunks(company,agent,content,embedding) VALUES($1,$2,$3,$4)",
                [
                    # company, agent ("news"/"tech"/"competitor"), raw text, 768-float vector
                    (self.company, agent_name, text, embedding)
                    for text, embedding in zip(texts, embeddings)
                ],
            )

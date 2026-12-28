# app/core/connections.py
# Creates and initialises connections to all three databases.
# Called once at startup in main.py lifespan; connections are reused across all requests.

import os           # os.getenv() reads variables from the environment (populated from .env)
import asyncpg      # async Postgres driver — non-blocking, works with Python's event loop
import redis.asyncio as aioredis    # async Redis client, aliased to avoid shadowing built-ins
from neo4j import AsyncGraphDatabase  # async Neo4j driver, speaks Bolt protocol
from pgvector.asyncpg import register_vector  # teaches asyncpg how to encode/decode vector columns
from dotenv import load_dotenv      # reads .env file into os.environ

# Execute load_dotenv at import time so every os.getenv() call below works immediately.
load_dotenv()


async def create_pg_pool():
    # asyncpg.create_pool creates N persistent TCP connections to Postgres.
    # Acquiring a connection from the pool is instant; creating a raw connection takes ~10 ms.
    pool = await asyncpg.create_pool(
        dsn=os.getenv("POSTGRES_URL"),  # e.g. postgresql://postgres:pw@localhost:5432/agentmesh
        min_size=2,   # always keep 2 connections open even when idle
        max_size=10,  # allow up to 10 concurrent connections under heavy load
        init=register_vector
        # init runs once per connection created inside the pool.
        # register_vector tells asyncpg: "columns of type vector should be encoded as Python
        # lists of floats and decoded back the same way."
        # Without this, inserting or reading any vector column raises a DataError immediately.
    )
    return pool


async def init_postgres(pool):
    # acquire() borrows one connection from the pool; releases it when the block exits.
    async with pool.acquire() as conn:
        # CREATE EXTENSION IF NOT EXISTS: idempotent — safe to run on every startup.
        # The 'vector' extension is provided by pgvector and adds the vector column type
        # plus operators like <=> (cosine distance) used in semantic search queries.
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        # CREATE TABLE IF NOT EXISTS: also idempotent — won't error if table already exists.
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS research_chunks (
                id        SERIAL PRIMARY KEY,   -- auto-incrementing integer row ID
                company   TEXT NOT NULL,         -- company name this chunk belongs to
                agent     TEXT NOT NULL,         -- which agent produced it: news/tech/competitor
                content   TEXT NOT NULL,         -- the raw text that was embedded
                embedding vector(768)            -- 768-dim Gemini embedding (see core/embeddings.py)
            )""")
        # 768 is the dimension requested in core/embeddings.py (EMBED_DIM).
        # If you switch embedding models, this number must match their output size.
    print("Postgres ready")


def create_neo4j_driver():
    # AsyncGraphDatabase.driver is synchronous (just stores config), so no await needed.
    # It does NOT open any connections yet — those are created lazily when .session() is called.
    return AsyncGraphDatabase.driver(
        os.getenv("NEO4J_URI"),   # bolt://localhost:7687 — Bolt is Neo4j's binary protocol
        auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))  # ("neo4j", "agentmesh123")
    )


async def init_neo4j(driver):
    # Opens one async session to verify the database is reachable.
    async with driver.session() as session:
        # "RETURN 1" is the simplest valid Cypher query.
        # It does nothing useful but proves the connection works end-to-end.
        await session.run("RETURN 1")

        # Uniqueness constraints. The three research agents run at the same time and
        # each one MERGEs the same Company node. MERGE on its own is not atomic across
        # concurrent transactions, so without a constraint two agents can both decide
        # the node is missing and create a duplicate. A constraint makes Neo4j take a
        # lock on the key, which closes that race (and also gives an index for MATCH).
        for label, key in (("Company", "name"), ("Article", "url"), ("TechSource", "url")):
            await session.run(
                f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
            )
    print("Neo4j ready")


async def create_redis():
    # from_url parses the URL and creates a connection pool under the hood.
    # decode_responses=True: Redis stores bytes by default; this flag auto-decodes to str
    # so you never get b"..." byte strings back from .get() calls.
    r = await aioredis.from_url(
        os.getenv("REDIS_URL"),   # redis://localhost:6379
        decode_responses=True
    )
    # ping() sends PING, expects PONG. Raises ConnectionError if Redis isn't running.
    await r.ping()
    print("Redis ready")
    return r

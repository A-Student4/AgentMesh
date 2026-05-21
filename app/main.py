# app/main.py
# Entry point for the FastAPI application.
# Manages startup/shutdown of all database connections and registers API routes.

import asyncio                          # needed for asyncio.gather() to run init tasks in parallel
from contextlib import asynccontextmanager  # decorator that creates an async context manager
from fastapi import FastAPI             # the web framework class

# Import every connection helper from the module we just built.
from app.core.connections import (
    create_pg_pool,      # builds the asyncpg connection pool
    init_postgres,       # creates the vector extension + research_chunks table
    create_neo4j_driver, # returns a configured (but not yet connected) Neo4j driver
    init_neo4j,          # runs a test query to confirm Neo4j is reachable
    create_redis         # creates and pings the Redis client
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # lifespan replaces the old @app.on_event("startup") pattern.
    # Everything BEFORE yield runs at startup, before any request is handled.
    # Everything AFTER yield runs at shutdown, after the server stops accepting requests.

    # --- STARTUP ---

    # Create all three database clients.
    # create_redis() is awaited separately because it also calls ping() to verify connectivity.
    pool   = await create_pg_pool()
    driver = create_neo4j_driver()   # synchronous — just stores config, no network call yet
    redis  = await create_redis()

    # Run both init functions concurrently.
    # asyncio.gather starts both coroutines and waits until BOTH finish.
    # They hit different databases so there's no dependency between them — parallel is safe.
    await asyncio.gather(
        init_postgres(pool),  # creates extension + table; safe to re-run on restart
        init_neo4j(driver)    # runs "RETURN 1" to verify Bolt connection
    )

    # Store all three clients on app.state.
    # app.state is a plain namespace object attached to the FastAPI instance.
    # Every route handler receives `request: Request` and can access these via
    # request.app.state.pool, request.app.state.driver, request.app.state.redis.
    # This way every request shares the same pool instead of opening new connections.
    app.state.pool   = pool
    app.state.driver = driver
    app.state.redis  = redis

    print("AgentMesh ready")

    yield  # ← server is live and handling requests between here and the shutdown block

    # --- SHUTDOWN ---
    # Close all connections cleanly so no in-flight queries are abandoned.
    await pool.close()        # waits for all borrowed connections to be returned, then closes
    await driver.close()      # closes all Bolt sessions
    await redis.aclose()      # aclose() is the async version of close() for aioredis


# Create the FastAPI app, passing our lifespan handler.
# The lifespan parameter replaces startup/shutdown event hooks in modern FastAPI.
app = FastAPI(title="AgentMesh", lifespan=lifespan)

# --- ROUTER REGISTRATION ---
# Import the research router and mount it on the app.
# include_router mounts all routes defined in research.py under the app's URL space.
# Because prefix="/research" is set on the router, the endpoint lives at POST /research.
from app.api.research import router as research_router
app.include_router(research_router)


@app.get("/health")
async def health():
    # Minimal liveness probe. Returns immediately without touching any database.
    # Useful for load balancers and Docker healthchecks to verify the process is running.
    return {"status": "ok", "service": "agentmesh"}

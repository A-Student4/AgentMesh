# app/api/research.py
# The single API endpoint that orchestrates all four agents.
# POST /research  →  check cache → run 3 agents in parallel → run synthesis → cache + return.

import asyncio
from fastapi import APIRouter, Request  # APIRouter groups related routes; Request gives app.state access
from pydantic import BaseModel          # Pydantic model validates and parses the JSON request body
from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from app.agents.competitor import CompetitorAgent
from app.agents.synthesis import SynthesisAgent
from app.core.cache import get_cached, cache_result

# APIRouter lets us define routes in a separate file and mount them on the main app
# with app.include_router() in main.py.
# prefix="/research" means this file's routes are at /research/...
# tags=["research"] groups them in the auto-generated /docs UI.
router = APIRouter(prefix="/research", tags=["research"])


class ResearchRequest(BaseModel):
    # Pydantic validates that company is present and is a string.
    # If the request body is missing "company", FastAPI returns a 422 automatically.
    company: str

    # force_refresh=False means cache is used by default.
    # Pass force_refresh=True to bypass cache and re-run all agents.
    force_refresh: bool = False


@router.post("")
async def research_company(request: Request, body: ResearchRequest):
    # Pull the shared DB clients stored on app.state during lifespan startup.
    # These are the same pool/driver/redis for every request — no reconnection cost.
    pool   = request.app.state.pool
    driver = request.app.state.driver
    redis  = request.app.state.redis

    # .strip() removes accidental leading/trailing whitespace from the company name.
    company = body.company.strip()

    # --- CACHE CHECK ---
    if not body.force_refresh:
        # get_cached returns a dict if a fresh result exists, None on cache miss/expiry.
        cached = await get_cached(redis, company)
        if cached:
            # Return immediately — no agents run, no API calls made.
            return {"source": "cache", "company": company, "data": cached}

    # --- PARALLEL AGENT EXECUTION ---
    # asyncio.gather fires all three coroutines at the same time on the same event loop thread.
    # While NewsAgent awaits a Tavily HTTP response, the event loop switches to TechAgent,
    # then CompetitorAgent. All three are I/O-bound — they spend almost all time waiting
    # for network responses, not computing. Total wall-clock time ≈ slowest single agent (~10s)
    # instead of the sum (~26s sequential).
    await asyncio.gather(
        NewsAgent(pool, driver, company).run(),
        TechAgent(pool, driver, company).run(),
        CompetitorAgent(pool, driver, company).run()
    )
    # ↑ This line PAUSES here until ALL THREE agents have completed and returned.
    # gather() raises an exception if any agent raises — all-or-nothing semantics.

    # --- SEQUENTIAL SYNTHESIS ---
    # SynthesisAgent MUST run after gather(), not inside it.
    # It reads from the Neo4j graph and pgvector table that the three agents just populated.
    # If it ran concurrently with them, it would start while those tables are still empty
    # and produce an empty or useless briefing.
    briefing = await SynthesisAgent(pool, driver, company).run()

    # --- CACHE WRITE ---
    # Store the briefing for 1 hour so the next request for the same company is instant.
    await cache_result(redis, company, briefing)

    # "source": "fresh" lets the caller distinguish a live result from a cached one.
    return {"source": "fresh", "company": company, "data": briefing}

# app/orchestrator.py
# The one place that knows how a research run is put together:
#   cache check -> three research agents in parallel -> synthesis -> cache write.
# Both entry points (the FastAPI route and the MCP tool) call run_research(), so the
# two can never drift apart.

import asyncio
import time

from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from app.agents.competitor import CompetitorAgent
from app.agents.synthesis import SynthesisAgent
from app.core.cache import get_cached, cache_result

RESEARCH_AGENTS = {
    "news": NewsAgent,
    "tech": TechAgent,
    "competitor": CompetitorAgent,
}


class ResearchFailed(Exception):
    """Raised when every research agent failed, so there is nothing to synthesise."""


async def _timed(agent) -> tuple[dict, float]:
    # Runs one agent and reports how long it took, in seconds.
    start = time.perf_counter()
    result = await agent.run()
    return result, time.perf_counter() - start


async def run_research(pool, driver, redis, company: str, force_refresh: bool = False) -> dict:
    company = company.strip()

    # --- CACHE CHECK ---
    if not force_refresh:
        cached = await get_cached(redis, company)
        if cached:
            # Return immediately — no agents run, no API calls made.
            return {"source": "cache", "company": company, "data": cached}

    # --- PARALLEL AGENT EXECUTION ---
    # The agents are I/O-bound: nearly all their time is spent waiting on Tavily,
    # Gemini and Ollama. Every blocking SDK call inside them is pushed to a worker
    # thread with asyncio.to_thread, so gather really does overlap the waiting and
    # the wall-clock time is close to the slowest agent, not the sum of all three.
    # (benchmarks/bench_orchestration.py measures this.)
    #
    # return_exceptions=True: one agent failing (say Ollama is down) must not throw
    # away the work of the other two. Failures are recorded and reported instead.
    started = time.perf_counter()
    names = list(RESEARCH_AGENTS)
    outcomes = await asyncio.gather(
        *[_timed(RESEARCH_AGENTS[n](pool, driver, company)) for n in names],
        return_exceptions=True,
    )
    research_seconds = time.perf_counter() - started

    agents = {}
    for name, outcome in zip(names, outcomes):
        if isinstance(outcome, BaseException):
            agents[name] = {"ok": False, "error": f"{type(outcome).__name__}: {outcome}"}
        else:
            _, seconds = outcome
            agents[name] = {"ok": True, "seconds": round(seconds, 3)}

    if not any(a["ok"] for a in agents.values()):
        raise ResearchFailed(f"all research agents failed for {company!r}: {agents}")

    # --- SEQUENTIAL SYNTHESIS ---
    # SynthesisAgent MUST run after gather(), not inside it: it reads the Neo4j graph
    # and pgvector rows that the research agents have just written.
    started = time.perf_counter()
    briefing = await SynthesisAgent(pool, driver, company).run()
    synthesis_seconds = time.perf_counter() - started

    # --- CACHE WRITE ---
    # Only cache a complete run. A briefing built from partial research would
    # otherwise be served for the next hour even after the failed source recovers.
    if all(a["ok"] for a in agents.values()):
        await cache_result(redis, company, briefing)

    return {
        "source": "fresh",
        "company": company,
        "data": briefing,
        # Timings make the parallelism observable on every real request:
        # research_seconds should be close to the slowest agent, not the sum.
        "agents": agents,
        "timings": {
            "research_seconds": round(research_seconds, 3),
            "synthesis_seconds": round(synthesis_seconds, 3),
        },
    }

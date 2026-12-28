# app/api/research.py
# The single API endpoint that orchestrates all four agents.
# POST /research  →  check cache → run 3 agents in parallel → run synthesis → cache + return.

from fastapi import APIRouter, HTTPException, Request  # APIRouter groups related routes; Request gives app.state access
from pydantic import BaseModel          # Pydantic model validates and parses the JSON request body
from app.orchestrator import run_research, ResearchFailed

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
    state = request.app.state
    try:
        # All orchestration (cache, parallel agents, synthesis) lives in
        # app/orchestrator.py and is shared with the MCP server.
        return await run_research(
            state.pool, state.driver, state.redis,
            body.company, force_refresh=body.force_refresh,
        )
    except ResearchFailed as exc:
        # Every upstream source failed: 502 tells the caller it is not their fault.
        raise HTTPException(status_code=502, detail=str(exc))

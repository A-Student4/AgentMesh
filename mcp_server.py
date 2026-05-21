# mcp_server.py
# Exposes AgentMesh as a Model Context Protocol (MCP) server.
# MCP is the open standard Anthropic built for AI-tool integration.
# By running this file, any Claude-based system (like LEC AI's Donnie platform)
# can call research_company() as a native tool inside a conversation.

import asyncio, json
from mcp.server import Server            # the core MCP server class
from mcp.server.stdio import stdio_server  # transport: reads/writes over stdin/stdout
from mcp.types import Tool, TextContent  # type definitions for tool metadata and responses

# Import the same connection helpers used by the FastAPI app.
from app.core.connections import (
    create_pg_pool,
    init_postgres,
    create_neo4j_driver,
    create_redis
)
from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from app.agents.competitor import CompetitorAgent
from app.agents.synthesis import SynthesisAgent
from app.core.cache import get_cached, cache_result

# Create the MCP server instance with a unique name.
# The name is how it appears in Claude's tool list.
server = Server("agentmesh")

# Module-level globals hold the DB clients after startup.
# Using globals here (rather than app.state) because MCP doesn't have a request context.
pool = driver = redis = None


@server.list_tools()
async def list_tools():
    # list_tools() is called by Claude when it connects to this server.
    # It returns the schema of every tool this server exposes.
    # Claude uses this to know what tools it can call and what arguments they take.
    return [Tool(
        name="research_company",
        description=(
            "Research a company using parallel AI agents. "
            "Returns executive briefing with summary, technology, competitive position, "
            "risks and opportunities. Results cached for one hour."
        ),
        # inputSchema follows JSON Schema syntax.
        # Claude reads this to know what arguments to provide when it calls the tool.
        inputSchema={
            "type": "object",
            "properties": {
                "company_name": {"type": "string"}  # the only required argument
            },
            "required": ["company_name"]  # Claude must always supply company_name
        }
    )]


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    # call_tool() is invoked when Claude decides to use one of the listed tools.
    # `name` is the tool name string; `arguments` is the dict Claude constructed.
    if name == "research_company":
        company = arguments["company_name"]

        # Check cache first — same logic as the FastAPI endpoint.
        cached = await get_cached(redis, company)
        if cached:
            # TextContent wraps the response string in the MCP response format.
            # Claude receives this as the tool result and can reference it in its reply.
            return [TextContent(type="text", text=json.dumps(cached, indent=2))]

        # Run the three research agents in parallel, then synthesis sequentially.
        # Identical pattern to the FastAPI orchestrator — extracted logic is shared.
        await asyncio.gather(
            NewsAgent(pool, driver, company).run(),
            TechAgent(pool, driver, company).run(),
            CompetitorAgent(pool, driver, company).run()
        )
        briefing = await SynthesisAgent(pool, driver, company).run()
        await cache_result(redis, company, briefing)

        # Return the briefing as a pretty-printed JSON string.
        # indent=2 makes it readable in Claude's tool-result display.
        return [TextContent(type="text", text=json.dumps(briefing, indent=2))]


async def main():
    global pool, driver, redis  # write to module-level variables declared above

    # Initialise all DB connections before the server starts accepting tool calls.
    pool   = await create_pg_pool()
    await init_postgres(pool)     # ensures vector extension + table exist
    driver = create_neo4j_driver()
    redis  = await create_redis()

    # stdio_server() returns (read_stream, write_stream) connected to stdin/stdout.
    # Claude Desktop or Claude Code communicates with this process over stdio.
    async with stdio_server() as (read, write):
        # server.run() blocks forever, processing incoming MCP messages.
        # create_initialization_options() builds the standard handshake config.
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    # asyncio.run() creates a new event loop, runs main() until it completes,
    # then closes the loop. Entry point when running: python mcp_server.py
    asyncio.run(main())

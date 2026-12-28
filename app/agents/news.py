# app/agents/news.py
# Searches for recent news about the company, stores Article nodes in Neo4j,
# and embeds article content into Postgres for later semantic retrieval.

import asyncio
import os
from tavily import TavilyClient      # Tavily: search API built for LLM agents
from app.agents.base import BaseAgent


class NewsAgent(BaseAgent):
    # Inherits __init__, merge_company_node(), and store_chunks() from BaseAgent.
    # Only needs to implement run() — the abstract method enforced by ABC.

    async def run(self) -> dict:
        print(f"[News] Searching {self.company}")

        # TavilyClient is synchronous: client.search() blocks until the HTTP response
        # arrives. Called directly it would freeze the event loop and stop the other
        # agents running, so it goes through asyncio.to_thread (see below).
        # Instantiated per-run so the API key is always read fresh from the environment.
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

        response = await asyncio.to_thread(
            client.search,
            query=f"{self.company} company news 2025 2026",
            # max_results=8: fetch 8 articles. More articles = richer knowledge graph,
            # but also more Gemini embedding calls = higher cost.
            max_results=8,
            # search_depth="advanced": Tavily crawls each result page more deeply,
            # returning longer extracted text vs the "basic" depth. Takes slightly longer
            # but gives substantially more content per article.
            search_depth="advanced"
        )
        # response["results"] is a list of dicts, each with: url, title, content, score.
        results = response.get("results", [])  # .get with default guards against missing key

        # Creates the (Company) node in Neo4j if it doesn't exist yet.
        # Must happen before the loop below which tries to MATCH this node.
        await self.merge_company_node()

        # Store each article as an Article node in Neo4j and link it to the Company.
        async with self.driver.session() as session:
            for r in results:
                await session.run(
                    """MATCH (c:Company {name: $company})
                    MERGE (a:Article {url: $url})
                    SET a.title = $title, a.content = $content
                    MERGE (c)-[:MENTIONED_IN]->(a)""",
                    # MATCH: find the Company node we just guaranteed exists above.
                    # MERGE (a:Article {url: $url}): create this Article only if its URL
                    #   is new; if it already exists from a previous run, just update it.
                    # SET: overwrites title and content on every run (latest data wins).
                    # MERGE (c)-[:MENTIONED_IN]->(a): create the relationship only if it
                    #   doesn't already exist — no duplicate edges in the graph.
                    company=self.company,
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    content=r.get("content", "")[:500]  # cap stored content to 500 chars
                )

        # Extract just the content strings to embed and store in Postgres.
        # Filter out any results where Tavily returned no content (rare but possible).
        texts = [r.get("content", "") for r in results if r.get("content")]
        # store_chunks embeds each text and inserts a row into research_chunks.
        await self.store_chunks(texts, "news")

        print(f"[News] Found {len(results)} articles")
        # Return a summary dict — the orchestrator collects these from gather().
        return {"agent": "news", "count": len(results)}

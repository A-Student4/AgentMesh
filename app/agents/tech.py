# app/agents/tech.py
# Researches the company's technology stack, products, and engineering capabilities.
# Runs two different Tavily queries to broaden coverage, stores TechSource nodes in Neo4j.

import asyncio
import os
from tavily import TavilyClient
from app.agents.base import BaseAgent


class TechAgent(BaseAgent):

    async def run(self) -> dict:
        print(f"[Tech] Researching {self.company} technology")

        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

        # Two queries cover different angles of the same topic.
        # A single broad query might miss engineering-focused content, and vice versa.
        queries = [
            f"{self.company} technology stack engineering products",
            f"{self.company} software platform AI capabilities"
        ]
        # client.search() is a blocking call, so each one runs in a worker thread via
        # asyncio.to_thread, and gather sends both queries at the same time.
        # max_results=5 per query x 2 queries = up to 10 raw results.
        # We cap at 8 below to avoid embedding too many redundant chunks.
        responses = await asyncio.gather(*[
            asyncio.to_thread(client.search, query=q, max_results=5) for q in queries
        ])
        all_results = []
        for resp in responses:
            # extend() appends each element of the new list to all_results in place.
            all_results.extend(resp.get("results", []))

        # Ensure Company node exists before creating TechSource relationships.
        await self.merge_company_node()

        async with self.driver.session() as session:
            # Slice to 8 results even if we got more — avoids Neo4j write overhead for duplicates.
            for r in all_results[:8]:
                await session.run(
                    """MATCH (c:Company {name: $company})
                    MERGE (t:TechSource {url: $url})
                    SET t.title = $title, t.content = $content
                    MERGE (c)-[:HAS_TECH_INFO]->(t)""",
                    # TechSource is a distinct label from Article — easier to query by type.
                    # [:HAS_TECH_INFO] relationship lets graph queries distinguish tech data
                    # from news data even though both are connected to the same Company node.
                    company=self.company,
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    content=r.get("content", "")[:500]
                )

        # all_results (unsliced) feeds the vector store — we want all content embedded,
        # not just the 8 we stored in Neo4j.
        texts = [r.get("content", "") for r in all_results if r.get("content")]
        await self.store_chunks(texts, "tech")  # agent_name="tech" tags rows in research_chunks

        return {"agent": "tech", "count": len(all_results)}

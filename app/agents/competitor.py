# app/agents/competitor.py
# Finds competitor information via Tavily, then uses a LOCAL Ollama model (not cloud Gemini)
# to reason over that data and produce a structured competitive analysis.
# Using Ollama here is a deliberate per-task model selection decision:
#   - Bounded comparative reasoning → a 3B local model is sufficient.
#   - No cloud API cost, no network latency for this step.
#   - Reserve Gemini 2.5 Pro for synthesis, where multi-source reasoning demands it.

import asyncio
import os
import ollama                         # Python client for the local Ollama HTTP server
from tavily import TavilyClient
from app.agents.base import BaseAgent


class CompetitorAgent(BaseAgent):

    async def run(self) -> dict:
        print(f"[Competitor] Researching {self.company} competitors")

        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

        # Blocking SDK call, so it runs in a worker thread (keeps the event loop free).
        response = await asyncio.to_thread(
            client.search,
            query=f"{self.company} competitors alternatives market",
            max_results=6   # 6 results is enough to identify 3-5 real competitors
        )
        results = response.get("results", [])

        # Combine all results into a single text block to pass to the LLM.
        # Format: "Title: content" separated by blank lines.
        # join() with "\n\n" creates clear section breaks for readability.
        combined = "\n\n".join([
            f"{r.get('title', '')}: {r.get('content', '')}"
            for r in results if r.get("content")
        ])

        # ollama.chat() makes a synchronous HTTP POST to localhost:11434 and is the
        # slowest single call in the system, so it must not hold the event loop.
        # model="llama3.2": the ~2GB 3B-parameter model pulled in the Ollama setup step.
        llm_resp = await asyncio.to_thread(
            ollama.chat,
            model="llama3.2",
            messages=[{
                "role": "user",
                "content": (
                    f"Analyse the competitive landscape for {self.company}.\n"
                    f"Based only on this research:\n{combined[:3000]}\n\n"
                    # [:3000] prevents hitting Llama 3.2's ~4096-token context limit.
                    "List:\n"
                    f"1) Main competitors (up to 5, one line each)\n"
                    f"2) Key differentiators of {self.company}\n"
                    "3) Market position (1-2 sentences)\n"
                    "Be concise and use only provided data."
                )
            }],
            options={"temperature": 0.1}
            # temperature=0.1: near-deterministic output. Competitive analysis should be
            # factual, not creative — we don't want the model to invent competitor names.
        )
        # Ollama returns a dict; the generated text is nested at ["message"]["content"].
        analysis = llm_resp["message"]["content"]

        await self.merge_company_node()

        async with self.driver.session() as session:
            await session.run(
                """MATCH (c:Company {name: $company})
                MERGE (ca:CompetitorAnalysis {company: $company})
                SET ca.analysis = $analysis, ca.updated = datetime()
                MERGE (c)-[:HAS_COMPETITOR_ANALYSIS]->(ca)""",
                # One CompetitorAnalysis node per company (keyed on company name).
                # SET ca.updated = datetime() stamps when the analysis was last refreshed.
                # On re-run, MERGE finds the existing node and overwrites the analysis.
                company=self.company,
                analysis=analysis[:2000]  # cap at 2000 chars for Neo4j storage
            )

        # Store both the raw search text AND the LLM analysis as chunks.
        # This lets the synthesis agent retrieve either the source data or the
        # structured analysis depending on which is more semantically relevant.
        await self.store_chunks([combined, analysis], "competitor")

        return {"agent": "competitor", "analysis_len": len(analysis)}

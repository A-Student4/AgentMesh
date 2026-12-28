# app/agents/synthesis.py
# Graph RAG synthesis: combines Neo4j graph traversal with pgvector semantic search,
# then feeds both into Gemini 2.5 Pro to produce a structured executive briefing.
#
# "Graph RAG" = using graph relationships to scope and enrich vector retrieval.
# Standard RAG: embed query → find similar chunks globally → pass to LLM.
# Graph RAG:   traverse entity graph → get company-specific context → vector search
#              within that scoped subspace → richer, more relevant context for LLM.

import asyncio
import os, json
import google.generativeai as genai
from app.agents.base import BaseAgent
from app.core.embeddings import embed_query  # RETRIEVAL_QUERY task type for search probes

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


class SynthesisAgent(BaseAgent):

    async def run(self) -> dict:
        print(f"[Synthesis] Synthesising {self.company}")

        # Step 1: Walk the Neo4j graph to get all entity nodes linked to this company.
        # Step 2: Semantic search over pgvector, scoped to this company only.
        # The two reads are independent, so they run at the same time.
        graph_ctx, chunks = await asyncio.gather(
            self._get_graph_context(),
            self._retrieve_chunks(),
        )

        # Step 3: Feed both into Gemini 2.5 Pro and return the JSON briefing.
        return await self._generate(graph_ctx, chunks)

    async def _get_graph_context(self) -> str:
        async with self.driver.session() as session:
            result = await session.run(
                """MATCH (c:Company {name: $company})-[r]->(n)
                RETURN type(r) AS rel, n.title AS title,
                       n.content AS content, n.analysis AS analysis
                LIMIT 20""",
                # MATCH (c)-[r]->(n): traverse ALL outgoing relationships from Company.
                # This returns Article, TechSource, and CompetitorAnalysis nodes in one query.
                # type(r): returns the relationship label string e.g. "MENTIONED_IN".
                # LIMIT 20: prevents the prompt from becoming too long if the graph is large.
                company=self.company
            )
            # .data() materialises the cursor into a list of Python dicts.
            records = await result.data()

        parts = []
        for r in records:
            # Nodes have different property names: articles have "content", competitor
            # analysis nodes have "analysis". Use `or` to try both.
            text = r.get("content") or r.get("analysis") or ""
            if text:
                # Format each record as "[RELATIONSHIP_TYPE] Title snippet..."
                # This gives Gemini structured context about where each piece came from.
                parts.append(f"[{r['rel']}] {r.get('title', '')} {text[:300]}")

        # Join all parts into a single string block to include in the prompt.
        return "\n".join(parts)

    async def _retrieve_chunks(self) -> str:
        # Craft a query that covers the main topics we want in the final briefing.
        query = f"company overview business model technology {self.company}"

        # embed_query uses RETRIEVAL_QUERY task type — the "searching" side of the pair.
        q_emb = await embed_query(query)

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT content, agent, embedding <=> $1 AS distance
                FROM research_chunks WHERE company = $2
                ORDER BY distance ASC LIMIT 10""",
                q_emb,        # $1 — the query vector to compare against stored vectors
                self.company  # $2 — scopes the search to only this company's chunks
                # <=> is pgvector's cosine distance operator.
                # Cosine distance = 1 - cosine_similarity; ranges from 0 (identical) to 2.
                # ORDER BY distance ASC = most similar first.
                # LIMIT 10 keeps the prompt size manageable while covering the top results.
            )

        # Format each row as "[agent_name] content snippet..."
        # Including the agent name tells Gemini which source each chunk came from.
        return "\n\n".join([f"[{r['agent']}] {r['content'][:400]}" for r in rows])

    async def _generate(self, graph_ctx: str, chunks: str) -> dict:
        # Build the full prompt combining both retrieval sources.
        prompt = (
            f"Synthesise research about {self.company} into an executive briefing.\n\n"
            "GRAPH CONTEXT:\n" + graph_ctx + "\n\nRESEARCH CHUNKS:\n" + chunks +
            """\n\nReturn JSON only, no markdown:
{"company":\""""  + self.company + """\","summary":"2-3 sentence overview",
"technology":"what they build","competitive_position":"market position",
"key_themes":["t1","t2"],"risks":["r1"],"opportunities":["o1"],"confidence":0.0}
Use only provided data. confidence 0-1 reflects data completeness."""
            # "Return JSON only, no markdown" prevents Gemini from wrapping the
            # output in ```json fences, which would break json.loads() below.
            # confidence is a self-assessed score: if only 3 articles were found,
            # Gemini should return a lower confidence than if 15 sources were available.
        )

        # Use Gemini 2.5 Pro for synthesis — this is where frontier-model quality matters.
        # Multi-source reasoning across graph + vector data justifies the higher API cost.
        model = genai.GenerativeModel("gemini-2.5-pro-latest")

        # generate_content blocks for several seconds; run it off the event loop so
        # other requests (health checks, cached lookups) are still served meanwhile.
        response = await asyncio.to_thread(
            model.generate_content,
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,                        # low temperature = factual, consistent output
                response_mime_type="application/json"   # tells Gemini to output valid JSON
            )
        )

        try:
            # Parse the JSON string into a Python dict.
            return json.loads(response.text)
        except Exception:
            # If Gemini returns malformed JSON (rare), store the raw text so the caller
            # still gets a response rather than crashing the entire request.
            return {"company": self.company, "raw": response.text}

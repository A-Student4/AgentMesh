# app/core/embeddings.py
# Converts text into numerical vectors using a Gemini embedding model.
# Vectors are stored in Postgres and used to find semantically similar chunks at query time.

import asyncio
import os
import google.generativeai as genai   # Gemini SDK; used for both embeddings and generation
from dotenv import load_dotenv

load_dotenv()

# Configure the SDK with the API key once at module import time.
# All subsequent genai calls in this process reuse this key automatically.
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Google retired text-embedding-004 (the API now answers 404 for it). Its successor,
# gemini-embedding-001, returns 3072 floats by default but can be asked for fewer.
# We ask for 768 so the vectors still fit the vector(768) column in Postgres.
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")
EMBED_DIM = 768


async def embed_text(text: str) -> list[float]:
    # Truncate to 8000 chars. the embedding model has a token limit.
    # Truncating to chars is an approximation (1 token ≈ 4 chars), but prevents
    # hard API errors on very long documents. Slightly overshoots the token limit
    # in edge cases but is safe enough for research text.
    text = text[:8000]

    # genai.embed_content is a blocking HTTP call. Calling it directly inside an
    # async function freezes the event loop until it returns, so no other agent can
    # make progress. asyncio.to_thread runs it in a worker thread and lets us await it.
    result = await asyncio.to_thread(
        genai.embed_content,
        model=EMBED_MODEL,
        output_dimensionality=EMBED_DIM,
        content=text,
        task_type="RETRIEVAL_DOCUMENT"
        # RETRIEVAL_DOCUMENT: Gemini was fine-tuned so DOCUMENT vectors are positioned
        # in the embedding space to be matched against QUERY vectors.
        # Think of it as: DOCUMENT = "I am a target, find me."
        # Using SEMANTIC_SIMILARITY here would degrade retrieval accuracy.
    )
    # result["embedding"] is a plain Python list of 768 floats.
    # asyncpg + register_vector will serialize this list into the Postgres vector column.
    return result["embedding"]


async def embed_query(text: str) -> list[float]:
    # Queries are shorter than documents so the truncation limit is tighter.
    text = text[:2000]

    result = await asyncio.to_thread(
        genai.embed_content,
        model=EMBED_MODEL,
        output_dimensionality=EMBED_DIM,
        content=text,
        task_type="RETRIEVAL_QUERY"
        # RETRIEVAL_QUERY: the opposite role to RETRIEVAL_DOCUMENT.
        # "I am a search probe, find documents close to me."
        # The <=> cosine distance operator in Postgres measures the angle between
        # a QUERY vector and each stored DOCUMENT vector. Smaller angle = more relevant.
    )
    return result["embedding"]

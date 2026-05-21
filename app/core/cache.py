# app/core/cache.py
# Redis-backed cache layer for research results.
# Running all three agents costs Tavily calls + Gemini embedding calls and takes 10–30 seconds.
# If the same company is requested again within an hour, return the cached result instantly.

import json  # Redis stores strings; json serialises/deserialises Python dicts to/from strings


async def get_cached(redis, company: str) -> dict | None:
    # Normalise the key: "LEC AI", " lec ai ", "Lec Ai" all map to "research:lec ai".
    # Without normalisation, every capitalisation variant would be a separate cache entry
    # and agents would re-run unnecessarily.
    key = f"research:{company.lower().strip()}"

    # redis.get() returns None if the key doesn't exist OR if its TTL has expired.
    # Redis handles TTL expiry automatically — no manual cleanup needed.
    cached = await redis.get(key)

    # If cached is None (cache miss or expired), return None so the caller knows
    # it needs to run the agents. Otherwise deserialise the JSON string back to a dict.
    return json.loads(cached) if cached else None


async def cache_result(redis, company: str, result: dict, ttl: int = 3600):
    key = f"research:{company.lower().strip()}"

    # setex = SET with EXpiry: atomically sets the value AND starts the TTL countdown.
    # Arguments: key, ttl_in_seconds, value_string.
    # After 3600 seconds (1 hour), Redis deletes the key automatically.
    # The next request after expiry will trigger a fresh agent run (cache miss).
    await redis.setex(key, ttl, json.dumps(result))
    # json.dumps converts the dict to a JSON string since Redis only stores strings.


async def invalidate_cache(redis, company: str):
    # Force-delete the cache entry for a company.
    # Used when force_refresh=True is passed in the research request body,
    # ensuring fresh agent results even within the 1-hour TTL window.
    await redis.delete(f"research:{company.lower().strip()}")

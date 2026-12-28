import json

import pytest

from app.core.cache import cache_result, get_cached, invalidate_cache
from app.orchestrator import ResearchFailed, run_research
from tests.fakes import BRIEFING, install_fake_sdks


async def test_fresh_run_returns_briefing_timings_and_caches(monkeypatch, pool, driver, redis):
    install_fake_sdks(monkeypatch.setattr)

    result = await run_research(pool, driver, redis, "  Acme ")

    assert result["source"] == "fresh" and result["company"] == "Acme"
    assert result["data"] == BRIEFING
    assert set(result["agents"]) == {"news", "tech", "competitor"}
    assert all(a["ok"] for a in result["agents"].values())
    assert set(result["timings"]) == {"research_seconds", "synthesis_seconds"}
    assert json.loads(redis.store["research:acme"]) == BRIEFING


async def test_second_request_is_served_from_cache_without_any_calls(monkeypatch, pool, driver, redis):
    log = install_fake_sdks(monkeypatch.setattr)
    await run_research(pool, driver, redis, "Acme")
    calls_after_first = len(log.calls)

    result = await run_research(pool, driver, redis, "ACME")  # key is case-insensitive

    assert result == {"source": "cache", "company": "ACME", "data": BRIEFING}
    assert len(log.calls) == calls_after_first


async def test_force_refresh_bypasses_cache(monkeypatch, pool, driver, redis):
    log = install_fake_sdks(monkeypatch.setattr)
    await run_research(pool, driver, redis, "Acme")
    calls_after_first = len(log.calls)

    result = await run_research(pool, driver, redis, "Acme", force_refresh=True)

    assert result["source"] == "fresh"
    assert len(log.calls) == 2 * calls_after_first


async def test_one_failed_agent_does_not_lose_the_others(monkeypatch, pool, driver, redis):
    install_fake_sdks(monkeypatch.setattr, fail={"ollama"})

    result = await run_research(pool, driver, redis, "Acme")

    assert result["data"] == BRIEFING
    assert result["agents"]["news"]["ok"] and result["agents"]["tech"]["ok"]
    assert result["agents"]["competitor"] == {"ok": False, "error": "RuntimeError: ollama down"}
    # A partial briefing must not be cached for an hour.
    assert redis.store == {}


async def test_all_agents_failing_raises(monkeypatch, pool, driver, redis):
    install_fake_sdks(monkeypatch.setattr, fail={"tavily"})

    with pytest.raises(ResearchFailed):
        await run_research(pool, driver, redis, "Acme")
    assert redis.store == {}


async def test_cache_helpers_round_trip(redis):
    assert await get_cached(redis, "Acme") is None
    await cache_result(redis, " Acme ", {"a": 1})
    assert await get_cached(redis, "acme") == {"a": 1}
    await invalidate_cache(redis, "ACME")
    assert await get_cached(redis, "Acme") is None

"""The claim this project makes is that its agents run in parallel.

These tests hold it to that. Every fake SDK call blocks its thread with
time.sleep(), as the real synchronous SDKs do, so if any agent calls one
directly from a coroutine the event loop freezes and these tests fail.
"""

import asyncio
import time

from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from app.agents.competitor import CompetitorAgent
from tests.fakes import Latency, install_fake_sdks

LATENCY = Latency(tavily_basic=0.10, tavily_advanced=0.10, embed=0.02, ollama=0.30)


def agents(pool, driver):
    return [cls(pool, driver, "Acme") for cls in (NewsAgent, TechAgent, CompetitorAgent)]


async def test_gather_is_faster_than_running_agents_in_turn(monkeypatch, pool, driver):
    install_fake_sdks(monkeypatch.setattr, LATENCY)

    start = time.perf_counter()
    for agent in agents(pool, driver):
        await agent.run()
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    await asyncio.gather(*[a.run() for a in agents(pool, driver)])
    parallel = time.perf_counter() - start

    # Parallel time should be about the slowest agent (~0.4s) against a sum of
    # ~0.7s. 0.75 leaves room for a slow CI machine without hiding a regression:
    # if the event loop is blocked the ratio is 1.0.
    assert parallel < 0.75 * sequential, (parallel, sequential)


async def test_event_loop_stays_responsive_while_agents_wait(monkeypatch, pool, driver):
    install_fake_sdks(monkeypatch.setattr, LATENCY)
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    await asyncio.gather(*[a.run() for a in agents(pool, driver)])
    beat.cancel()

    # ~0.4s of work at one tick per 10ms. A blocked loop would give 0-3 ticks.
    assert ticks >= 15, ticks


async def test_sdk_calls_overlap(monkeypatch, pool, driver):
    log = install_fake_sdks(monkeypatch.setattr, LATENCY)
    await asyncio.gather(*[a.run() for a in agents(pool, driver)])
    assert log.max_in_flight >= 3


async def test_embedding_concurrency_is_capped(monkeypatch, pool, driver):
    from app.agents import base

    log = install_fake_sdks(monkeypatch.setattr, Latency(embed=0.03))
    texts = [f"chunk number {i} with enough characters" for i in range(20)]
    await NewsAgent(pool, driver, "Acme").store_chunks(texts, "news")

    assert log.count("embed") == 20
    assert 1 < log.max_in_flight <= base.EMBED_CONCURRENCY

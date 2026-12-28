"""Measure the orchestration against the LIVE search and embedding services.

bench_orchestration.py uses simulated delays. This script makes real Tavily
searches and real Gemini embedding calls for the news and tech agents, and
times them run one after another against run with asyncio.gather.

What is real:      Tavily search, Gemini embeddings, all agent code.
What is replaced:  PostgreSQL and Neo4j (in-memory fakes from tests/fakes.py),
                   because their local round trips are negligible next to the
                   network calls being measured.
What is left out:  the competitor agent, which needs a local Ollama model.

Needs TAVILY_API_KEY and GEMINI_API_KEY in .env. One round makes 6 searches and
about 36 embedding requests.

    python -m benchmarks.bench_live --rounds 3
    python -m benchmarks.bench_live --dry-run     # no keys or network: simulated SDKs
"""

import argparse
import asyncio
import builtins
import json
import statistics
import time

from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from tests.fakes import FakeDriver, FakePool, Latency, install_fake_sdks

AGENTS = {"news": NewsAgent, "tech": TechAgent}
# A different company each round, so no round benefits from an upstream cache
# warmed by the round before it.
COMPANIES = ["Stripe", "Databricks", "Monzo", "Spotify", "Arm Holdings", "Wise"]


async def timed(agent) -> float:
    start = time.perf_counter()
    await agent.run()
    return time.perf_counter() - start


async def one_round(company: str, parallel_first: bool, pause: float = 0.0) -> dict:
    def make():
        pool, driver = FakePool(), FakeDriver()
        return [cls(pool, driver, company) for cls in AGENTS.values()]

    async def run_sequential():
        start = time.perf_counter()
        per_agent = [await timed(a) for a in make()]
        return time.perf_counter() - start, per_agent

    async def run_parallel():
        start = time.perf_counter()
        await asyncio.gather(*[a.run() for a in make()])
        return time.perf_counter() - start

    # Alternate which mode goes first, so neither always gets the warmer connection.
    if parallel_first:
        parallel = await run_parallel()
        await asyncio.sleep(pause)
        sequential, per_agent = await run_sequential()
    else:
        sequential, per_agent = await run_sequential()
        await asyncio.sleep(pause)
        parallel = await run_parallel()
    await asyncio.sleep(pause)
    return {"company": company, "sequential": sequential, "parallel": parallel,
            **{f"agent_{n}": s for n, s in zip(AGENTS, per_agent)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pause", type=float, default=0.0,
                        help="seconds to wait between timed runs (not timed), to stay under API rate limits")
    parser.add_argument("--dry-run", action="store_true", help="simulated SDKs, no keys or network")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        install_fake_sdks(setattr, Latency(tavily_basic=0.10, tavily_advanced=0.25, embed=0.02))

    real_print, builtins.print = print, (lambda *a, **k: None)   # silence agent logging
    try:
        rounds = [asyncio.run(one_round(COMPANIES[i % len(COMPANIES)], parallel_first=bool(i % 2), pause=args.pause))
                  for i in range(args.rounds)]
    finally:
        builtins.print = real_print

    keys = ["agent_news", "agent_tech", "sequential", "parallel"]
    median = {k: statistics.median(r[k] for r in rounds) for k in keys}
    median["speedup"] = median["sequential"] / median["parallel"]
    report = {"mode": "dry-run" if args.dry_run else "live", "rounds": rounds,
              "median": {k: round(v, 3) for k, v in median.items()}}
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print(f"{report['mode']} run, {args.rounds} rounds, seconds")
    print(f"  {'company':<14}{'news':>8}{'tech':>8}{'in turn':>10}{'gather':>9}{'speed-up':>10}")
    for r in rounds:
        print(f"  {r['company']:<14}{r['agent_news']:>8.2f}{r['agent_tech']:>8.2f}"
              f"{r['sequential']:>10.2f}{r['parallel']:>9.2f}{r['sequential'] / r['parallel']:>9.2f}x")
    print(f"  {'median':<14}{median['agent_news']:>8.2f}{median['agent_tech']:>8.2f}"
          f"{median['sequential']:>10.2f}{median['parallel']:>9.2f}{median['speedup']:>9.2f}x")


if __name__ == "__main__":
    main()

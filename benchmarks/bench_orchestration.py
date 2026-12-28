"""Measure how much faster the three research agents finish when run with
asyncio.gather than when run one after another.

No API keys, Docker or network needed: Tavily, Ollama, Gemini and the databases
are replaced by the fakes in tests/fakes.py. Each fake SDK call blocks its thread
for a fixed time, which is how the real synchronous SDKs behave while they wait
on the network. The agent code under test is the real code.

    python -m benchmarks.bench_orchestration            # default profile
    python -m benchmarks.bench_orchestration --scale 1  # full simulated latencies

The latencies are assumptions, not measurements of the live services, so read the
result as "how well does the orchestration overlap waiting", not as a prediction
of production response time. Real per-agent timings are returned by POST /research.
"""

import argparse
import asyncio
import json
import statistics
import time

from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from app.agents.competitor import CompetitorAgent
from tests.fakes import FakeDriver, FakePool, Latency, install_fake_sdks

# Assumed seconds per call: web search ~1s (advanced depth ~2.5s), one embedding
# request ~0.2s, a local 3B model writing a short analysis on CPU ~6s.
PROFILE = Latency(tavily_basic=1.0, tavily_advanced=2.5, embed=0.2, ollama=6.0)
AGENTS = {"news": NewsAgent, "tech": TechAgent, "competitor": CompetitorAgent}


async def timed(agent) -> float:
    start = time.perf_counter()
    await agent.run()
    return time.perf_counter() - start


async def one_round() -> dict:
    pool, driver = FakePool(), FakeDriver()

    def make():
        return [cls(pool, driver, "Acme") for cls in AGENTS.values()]

    start = time.perf_counter()
    per_agent = [await timed(a) for a in make()]
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    await asyncio.gather(*[a.run() for a in make()])
    parallel = time.perf_counter() - start

    return {"sequential": sequential, "parallel": parallel,
            **{f"agent_{n}": s for n, s in zip(AGENTS, per_agent)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scale", type=float, default=0.2,
                        help="multiply every simulated latency (1 = full, default 0.2)")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args()

    import builtins
    builtins.print, real_print = (lambda *a, **k: None), print  # silence agent logging
    install_fake_sdks(setattr, PROFILE.scaled(args.scale))
    rounds = [asyncio.run(one_round()) for _ in range(args.rounds)]
    builtins.print = real_print

    median = {k: statistics.median(r[k] for r in rounds) / args.scale for k in rounds[0]}
    median["speedup"] = median["sequential"] / median["parallel"]
    if args.json:
        print(json.dumps({k: round(v, 3) for k, v in median.items()}))
        return

    print(f"median of {args.rounds} rounds, simulated seconds (scale {args.scale})")
    for name in AGENTS:
        print(f"  {name:<11} alone   {median['agent_' + name]:6.2f}")
    print(f"  one after another   {median['sequential']:6.2f}")
    print(f"  asyncio.gather      {median['parallel']:6.2f}")
    print(f"  speed-up            {median['speedup']:6.2f}x")


if __name__ == "__main__":
    main()

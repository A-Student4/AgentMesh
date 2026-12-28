"""In-memory stand-ins for every external service AgentMesh talks to.

They let the tests and the benchmark run the real agent code with no API keys,
no Docker and no network. The SDK fakes block with time.sleep() on purpose: the
real Tavily, Ollama and Gemini clients are synchronous and block the calling
thread while they wait on the network, and that is exactly the behaviour the
concurrency tests need to reproduce.
"""

import contextlib
import json
import threading
import time
from dataclasses import dataclass


@dataclass
class Latency:
    """Seconds each simulated call takes. All zero by default (fast unit tests)."""
    tavily_basic: float = 0.0
    tavily_advanced: float = 0.0
    embed: float = 0.0
    ollama: float = 0.0
    generate: float = 0.0

    def scaled(self, factor: float) -> "Latency":
        return Latency(*(v * factor for v in vars(self).values()))


class CallLog:
    """Thread-safe record of SDK calls, including how many overlapped in time."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls: list[str] = []
        self._in_flight = 0
        self.max_in_flight = 0

    @contextlib.contextmanager
    def track(self, name: str, seconds: float):
        with self._lock:
            self.calls.append(name)
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            if seconds:
                time.sleep(seconds)  # blocking, like the real SDKs
            yield
        finally:
            with self._lock:
                self._in_flight -= 1

    def count(self, name: str) -> int:
        return self.calls.count(name)


# --- databases -------------------------------------------------------------

class FakeConn:
    def __init__(self, rows):
        self.rows = rows

    async def execute(self, _sql, *args):
        self.rows.append(args)

    async def executemany(self, _sql, args_list):
        self.rows.extend(tuple(a) for a in args_list)

    async def fetch(self, _sql, _embedding, company):
        return [{"content": r[2], "agent": r[1], "distance": 0.0}
                for r in self.rows if r[0] == company][:10]


class FakePool:
    """Stands in for asyncpg.Pool; rows are (company, agent, content, embedding)."""

    def __init__(self):
        self.rows = []

    @contextlib.asynccontextmanager
    async def acquire(self):
        yield FakeConn(self.rows)


class _FakeResult:
    async def data(self):
        return []


class _FakeSession:
    def __init__(self, queries):
        self.queries = queries

    async def run(self, query, **params):
        self.queries.append((query, params))
        return _FakeResult()


class FakeDriver:
    """Stands in for the Neo4j async driver; records every Cypher query."""

    def __init__(self):
        self.queries = []

    @contextlib.asynccontextmanager
    async def session(self):
        yield _FakeSession(self.queries)


class FakeRedis:
    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def setex(self, key, _ttl, value):
        self.store[key] = value

    async def delete(self, key):
        self.store.pop(key, None)


# --- SDKs ------------------------------------------------------------------

BRIEFING = {"company": "Acme", "summary": "s", "technology": "t",
            "competitive_position": "p", "key_themes": [], "risks": [],
            "opportunities": [], "confidence": 0.5}


def install_fake_sdks(patch, latency: Latency = Latency(), fail: set[str] = frozenset()) -> CallLog:
    """Replace Tavily, Ollama and Gemini with fakes.

    `patch(target, name, value)` is pytest's monkeypatch.setattr or anything with
    the same signature. Names in `fail` ("tavily", "ollama", "embed") raise instead.
    """
    import ollama
    import google.generativeai as genai
    from app.agents import news, tech, competitor

    log = CallLog()

    class FakeTavily:
        def __init__(self, api_key=None):
            pass

        def search(self, query, max_results=5, search_depth="basic"):
            if "tavily" in fail:
                raise RuntimeError("tavily down")
            seconds = latency.tavily_advanced if search_depth == "advanced" else latency.tavily_basic
            with log.track("tavily", seconds):
                return {"results": [
                    {"url": f"https://example.test/{abs(hash(query))}/{i}",
                     "title": f"Result {i}",
                     "content": f"Result {i} for '{query}' with enough text to be embedded."}
                    for i in range(max_results)
                ]}

    def fake_chat(model, messages, options=None):
        if "ollama" in fail:
            raise RuntimeError("ollama down")
        with log.track("ollama", latency.ollama):
            return {"message": {"content": "1) Rival A\n2) Differentiator\n3) Strong market position."}}

    def fake_embed_content(model, content, task_type, output_dimensionality=768):
        if "embed" in fail:
            raise RuntimeError("embedding API down")
        with log.track("embed", latency.embed):
            return {"embedding": [0.0] * output_dimensionality}

    class FakeResponse:
        text = json.dumps(BRIEFING)

    class FakeGenerativeModel:
        def __init__(self, name):
            pass

        def generate_content(self, prompt, generation_config=None):
            with log.track("generate", latency.generate):
                return FakeResponse()

    for module in (news, tech, competitor):
        patch(module, "TavilyClient", FakeTavily)
    patch(ollama, "chat", fake_chat)
    patch(genai, "embed_content", fake_embed_content)
    patch(genai, "GenerativeModel", FakeGenerativeModel)
    return log

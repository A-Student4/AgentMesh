from app.agents.news import NewsAgent
from app.agents.tech import TechAgent
from app.agents.competitor import CompetitorAgent
from app.agents.synthesis import SynthesisAgent
from tests.fakes import BRIEFING, install_fake_sdks


async def test_store_chunks_skips_blank_and_short_text(monkeypatch, pool, driver):
    log = install_fake_sdks(monkeypatch.setattr)
    agent = NewsAgent(pool, driver, "Acme")

    await agent.store_chunks(["", "   ", "too short", "long enough to be worth embedding"], "news")

    assert log.count("embed") == 1
    assert [(r[0], r[1], r[2]) for r in pool.rows] == [
        ("Acme", "news", "long enough to be worth embedding")
    ]


async def test_store_chunks_with_nothing_to_store_makes_no_calls(monkeypatch, pool, driver):
    log = install_fake_sdks(monkeypatch.setattr)
    await NewsAgent(pool, driver, "Acme").store_chunks(["", "short"], "news")
    assert log.calls == [] and pool.rows == []


async def test_store_chunks_keeps_text_and_embedding_paired(monkeypatch, pool, driver):
    import google.generativeai as genai

    install_fake_sdks(monkeypatch.setattr)
    # Embedding encodes the text length, so a mix-up between rows would show.
    monkeypatch.setattr(genai, "embed_content",
                        lambda model, content, task_type, **_: {"embedding": [float(len(content))]})
    texts = ["a" * 30, "b" * 40, "c" * 50, "d" * 60, "e" * 70]

    await NewsAgent(pool, driver, "Acme").store_chunks(texts, "news")

    assert [(r[2], r[3]) for r in pool.rows] == [(t, [float(len(t))]) for t in texts]


async def test_news_agent_writes_graph_and_chunks(monkeypatch, pool, driver):
    install_fake_sdks(monkeypatch.setattr)

    result = await NewsAgent(pool, driver, "Acme").run()

    assert result == {"agent": "news", "count": 8}
    assert len(pool.rows) == 8 and {r[1] for r in pool.rows} == {"news"}
    assert sum("MERGE (a:Article" in q for q, _ in driver.queries) == 8


async def test_tech_agent_runs_both_queries(monkeypatch, pool, driver):
    log = install_fake_sdks(monkeypatch.setattr)

    result = await TechAgent(pool, driver, "Acme").run()

    assert log.count("tavily") == 2
    assert result == {"agent": "tech", "count": 10}
    # Only 8 go in the graph; all 10 are embedded.
    assert sum("MERGE (t:TechSource" in q for q, _ in driver.queries) == 8
    assert len(pool.rows) == 10


async def test_competitor_agent_stores_sources_and_analysis(monkeypatch, pool, driver):
    log = install_fake_sdks(monkeypatch.setattr)

    result = await CompetitorAgent(pool, driver, "Acme").run()

    assert result["agent"] == "competitor" and result["analysis_len"] > 0
    assert log.count("ollama") == 1
    assert len(pool.rows) == 2


async def test_synthesis_returns_parsed_briefing(monkeypatch, pool, driver):
    install_fake_sdks(monkeypatch.setattr)
    assert await SynthesisAgent(pool, driver, "Acme").run() == BRIEFING


async def test_synthesis_falls_back_to_raw_text_on_bad_json(monkeypatch, pool, driver):
    import google.generativeai as genai

    install_fake_sdks(monkeypatch.setattr)

    class BadModel:
        def __init__(self, name):
            pass

        def generate_content(self, prompt, generation_config=None):
            return type("R", (), {"text": "not json"})()

    monkeypatch.setattr(genai, "GenerativeModel", BadModel)
    assert await SynthesisAgent(pool, driver, "Acme").run() == {"company": "Acme", "raw": "not json"}

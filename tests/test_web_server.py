"""Tests for web/server.py: the page's API calls the real backend modules.

The model is replaced by fakes, so these tests never call a paid API, and the store
writes to a temporary folder, never to data/.
"""

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from core import ingestion, knowledge_chat, llm, simulation, store
from web import server

SEED = Path(__file__).resolve().parent.parent / "data" / "knowledge.json"


@pytest.fixture()
def base_url(tmp_path, monkeypatch):
    seed = tmp_path / "knowledge.json"
    shutil.copy(SEED, seed)
    monkeypatch.setattr(store, "SEED_PATH", seed)
    monkeypatch.setattr(store, "RUNTIME_PATH", tmp_path / "knowledge.runtime.json")
    httpd = server.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def call(base_url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base_url + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_serves_the_page_and_nothing_else(base_url):
    with urllib.request.urlopen(base_url + "/", timeout=10) as res:
        assert "עוזר המאפייה" in res.read().decode("utf-8")
    assert call(base_url, "/../.env")[0] == 404
    assert call(base_url, "/web/server.py")[0] == 404


def test_knowledge_comes_from_the_store(base_url):
    status, body = call(base_url, "/api/knowledge")
    assert status == 200
    assert body["knowledge"] == store.read_knowledge()


def test_chat_uses_the_real_chat_module_and_names_sources(base_url, monkeypatch):
    product = store.read_knowledge()["products"][0]
    monkeypatch.setattr(llm, "complete_json", lambda system, user, **kw: {
        "answer": f"{product['name']} עולה {product['price']} ש״ח.",
        "source_ids": [product["id"], "prod-does-not-exist"], "status": "answered"})
    status, body = call(base_url, "/api/chat", {"question": f"כמה עולה {product['name']}?", "history": []})
    assert status == 200 and body["status"] == "answered"
    assert body["sources"] == [{"id": product["id"], "name": product["name"]}]  # fake id dropped


def test_chat_without_ai_returns_the_labeled_direct_search(base_url, monkeypatch):
    def unavailable(system, user, **kw):
        raise llm.LLMUnavailableError("אין מפתח")
    monkeypatch.setattr(llm, "complete_json", unavailable)
    product = next(p for p in store.read_knowledge()["products"] if p.get("price") is not None)
    status, body = call(base_url, "/api/chat", {"question": f"כמה עולה {product['name']}?"})
    assert status == 200
    assert body["answer"].startswith(knowledge_chat.DIRECT_LABEL)


def test_promotion_is_saved_only_after_approval(base_url, monkeypatch):
    product = store.read_knowledge()["products"][0]
    monkeypatch.setattr(llm, "complete_json", lambda system, user, **kw: {"promotions": [{
        "title": "מבצע בדיקה", "details": "שני ב-10 ש״ח", "product_ids": [product["id"]],
        "valid_from": None, "valid_to": None, "active": True}]})
    status, review = call(base_url, "/api/promotion/draft", {"text": "שני ב-10 ש״ח"})
    assert status == 200 and review["errors"] == []
    assert review["draft"]["promotions"][0]["product_names"] == [product["name"]]
    assert not store.is_runtime_copy_active()  # a draft alone changes nothing

    status, body = call(base_url, "/api/promotion/approve", {"draft": review["draft"]})
    assert status == 200
    assert any(p["title"] == "מבצע בדיקה" for p in store.read_knowledge()["promotions"])

    assert call(base_url, "/api/reset", {})[0] == 200
    assert not any(p["title"] == "מבצע בדיקה" for p in store.read_knowledge()["promotions"])


def test_invalid_draft_is_refused(base_url):
    status, body = call(base_url, "/api/promotion/approve", {"draft": {"promotions": [{"title": ""}]}})
    assert status == 400 and body["error"]


def test_simulation_round_trip_uses_a_snapshot(base_url, monkeypatch):
    replies = iter([
        {"customer_message": "שלום, מה מומלץ?"},
        {"customer_message": "תודה!", "end_conversation": True},
        {"scores": {"product_knowledge": 80, "customer_service": 90, "sales": 60, "problem_solving": 75},
         "strengths": ["פנייה אדיבה"], "improvements": [], "summary": "טוב"},
    ])
    monkeypatch.setattr(simulation, "_complete_json", lambda system, user: next(replies))
    status, started = call(base_url, "/api/sim/start", {"scenario_id": "recommendation"})
    assert status == 200 and started["state"]["messages"][0]["role"] == "customer"
    status, moved = call(base_url, "/api/sim/advance", {"sim_id": started["sim_id"], "message": "ממליץ על קרואסון"})
    assert status == 200 and moved["state"]["finished"] is True
    status, ev = call(base_url, "/api/sim/evaluate", {"sim_id": started["sim_id"]})
    assert status == 200
    assert ev["evaluation"]["recommended_scenario"] == "recommendation"  # sales is the weakest


def test_unknown_simulation_and_model_errors_are_friendly(base_url, monkeypatch):
    status, body = call(base_url, "/api/sim/advance", {"sim_id": "nope", "message": "שלום"})
    assert status == 404 and "התרגול" in body["error"]

    def unavailable(system, user):
        raise llm.LLMUnavailableError("אין מפתח")
    monkeypatch.setattr(simulation, "_complete_json", unavailable)
    status, body = call(base_url, "/api/sim/start", {"scenario_id": "complaint"})
    assert status == 503 and "AI" in body["error"]


def test_bad_requests_do_not_crash(base_url):
    assert call(base_url, "/api/chat", {})[0] == 400
    assert call(base_url, "/api/nothing", {})[0] == 404
    req = urllib.request.Request(base_url + "/api/chat", data=b"not json",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=10)
    assert err.value.code == 400


def test_ingestion_error_maps_to_400():
    assert server._error_for(ingestion.IngestionError("x")) == (400, "x")

"""Tests for web/server.py: the page's API calls the real backend modules.

The model is replaced by fakes, so these tests never call a paid API, and the store
writes to a temporary folder, never to data/.
"""

import base64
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
    assert [p["id"] for p in ev["policies"]] == ["policy-005"]  # the store's own sales policy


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


def test_voice_round_trip_uses_the_audio_module(base_url, monkeypatch):
    from core import audio
    seen = {}
    def fake_transcribe(data, mime):
        seen["audio"], seen["mime"] = data, mime
        return "שלום, איך אפשר לעזור?"
    monkeypatch.setattr(audio, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(audio, "synthesize_speech", lambda text: b"RIFF" + text.encode("utf-8"))
    status, body = call(base_url, "/api/audio/transcribe",
                        {"audio": base64.b64encode(b"voice-bytes").decode(), "mime": "audio/webm;codecs=opus"})
    assert status == 200 and body["text"] == "שלום, איך אפשר לעזור?"
    assert seen == {"audio": b"voice-bytes", "mime": "audio/webm;codecs=opus"}
    status, body = call(base_url, "/api/audio/speak", {"text": "שלום"})
    assert status == 200 and body["mime"] == "audio/wav"
    assert base64.b64decode(body["audio"]) == b"RIFF" + "שלום".encode("utf-8")


def test_voice_errors_are_clear_and_bad_audio_is_refused(base_url, monkeypatch):
    from core import audio
    def no_speech(data, mime):
        raise audio.AudioUnavailableError("no speech recognised")
    def offline(text):
        raise audio.AudioUnavailableError("Gemini returned HTTP 500")
    monkeypatch.setattr(audio, "transcribe_audio", no_speech)
    monkeypatch.setattr(audio, "synthesize_speech", offline)
    status, body = call(base_url, "/api/audio/transcribe", {"audio": base64.b64encode(b"x").decode(), "mime": "audio/webm"})
    assert status == 422 and "לא שמעתי" in body["error"]
    status, body = call(base_url, "/api/audio/speak", {"text": "שלום"})
    assert status == 503 and "HTTP" not in body["error"]
    status, _ = call(base_url, "/api/audio/transcribe", {"audio": "not base64!!", "mime": "audio/webm"})
    assert status == 400


def test_feedback_comes_with_the_scenario_policies():
    knowledge = {"policies": [
        {"id": "policy-001", "title": "טיפול בתלונה על מוצר פגום", "text": "מקשיבים ומציעים פתרון."},
        {"id": "policy-005", "title": "התאמת מוצרים, מכירה משלימה והצגת מבצעים", "text": "מבררים צורך."},
    ]}
    assert [p["id"] for p in server._policies_for("complaint", knowledge)] == ["policy-001"]
    assert [p["id"] for p in server._policies_for("recommendation", knowledge)] == ["policy-005"]
    assert [p["id"] for p in server._policies_for("promotion", knowledge)] == ["policy-005"]


# ---------------------------------------------------------------------------
# Public demo mode (hosted link): health check, usage limits, data reset
# ---------------------------------------------------------------------------

def test_health_check_and_status_report_demo_mode(base_url):
    assert call(base_url, "/healthz") == (200, {"ok": True})
    assert call(base_url, "/api/status")[1]["public_demo"] is False


def test_public_demo_limits_ai_calls_per_visitor(base_url, monkeypatch):
    monkeypatch.setattr(server, "GUARD", server.DemoGuard())
    server.GUARD.enabled = True
    monkeypatch.setattr(server, "PER_VISITOR_LIMIT", 2)
    monkeypatch.setattr(knowledge_chat, "answer_question",
                        lambda q, h, k: {"answer": "תשובה", "source_ids": []})
    assert call(base_url, "/api/chat", {"question": "שאלה"})[0] == 200
    assert call(base_url, "/api/chat", {"question": "שאלה"})[0] == 200
    status, body = call(base_url, "/api/chat", {"question": "שאלה"})
    assert status == 429 and "מכסת" in body["error"]
    assert call(base_url, "/api/knowledge")[0] == 200  # browsing is never limited


def test_demo_guard_daily_limit_and_new_day():
    guard = server.DemoGuard()
    guard.enabled = True
    day1 = 1_000_000.0
    for i in range(server.DAILY_LIMIT):
        assert guard.allow(f"v{i}", day1) is None
    assert "יומית" in guard.allow("someone", day1)
    assert guard.allow("someone", day1 + 86400) is None


def test_demo_guard_is_off_on_a_local_run():
    guard = server.DemoGuard()
    assert all(guard.allow("me") is None for _ in range(server.PER_VISITOR_LIMIT + 5))


def test_changed_demo_data_is_put_back_after_the_reset_time(base_url, monkeypatch):
    knowledge = store.read_knowledge()
    store.save_knowledge(knowledge)
    assert store.is_runtime_copy_active()
    guard = server.DemoGuard()
    guard.reset_if_stale(now=10**12)
    assert store.is_runtime_copy_active()  # off on a local run: nothing is reset
    guard.enabled = True
    guard.reset_if_stale()
    assert store.is_runtime_copy_active()  # a fresh change stays
    guard.reset_if_stale(now=10**12)
    assert not store.is_runtime_copy_active()

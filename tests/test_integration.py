"""Smoke and contract tests. Canned backends only: no live API is called here."""
import copy
import importlib
import inspect
import sys
import types

import pytest
from streamlit.testing.v1 import AppTest

from core import audio
from dev import mock_backend

CONTRACT = {
    "core.store": {"read_knowledge": [], "save_knowledge": ["knowledge"]},
    "core.llm": {"complete_json": ["system", "user", "image", "mime_type"]},
    "core.knowledge_chat": {"answer_question": ["question", "history", "knowledge"]},
    "core.simulation": {
        "start_simulation": ["scenario_id", "knowledge", "weaknesses"],
        "advance_simulation": ["state", "employee_message", "knowledge"],
        "evaluate_simulation": ["state", "knowledge"]},
    "ui.manager": {"render_manager": []},
    "ui.chatbot": {"render_chatbot": []},
    "ui.simulator": {"render_simulator": []},
}


@pytest.mark.parametrize("module_name", CONTRACT)
def test_component_matches_contract(module_name):
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        pytest.skip(f"{module_name} not merged yet")
    for name, params in CONTRACT[module_name].items():
        assert list(inspect.signature(getattr(module, name)).parameters) == params


@pytest.fixture
def backend(monkeypatch):
    """Replace store and engine with canned modules that record their calls."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    knowledge = copy.deepcopy(mock_backend.KNOWLEDGE)
    calls = {"start": [], "advance": [], "evaluate": []}
    store = types.ModuleType("core.store")
    store.read_knowledge = lambda: knowledge
    store.save_knowledge = lambda value: knowledge.update(value)
    engine = types.ModuleType("core.simulation")

    def record(name, func):
        def wrapped(*args):
            calls[name].append(copy.deepcopy(args))
            return func(*args)
        return wrapped

    engine.start_simulation = record("start", mock_backend.start_simulation)
    engine.advance_simulation = record("advance", mock_backend.advance_simulation)
    engine.evaluate_simulation = record("evaluate", mock_backend.evaluate_simulation)
    monkeypatch.setitem(sys.modules, "core.store", store)
    monkeypatch.setitem(sys.modules, "core.simulation", engine)
    return types.SimpleNamespace(knowledge=knowledge, calls=calls, engine=engine)


def open_simulator():
    app = AppTest.from_file("../app.py", default_timeout=15).run()
    return app.button(key="app_nav_simulator").click().run()


def send(app, text):
    app.text_area[0].set_value(text)
    next(b for b in app.button if b.label == "שליחה").click()
    return app.run()


def test_all_screens_open(backend):
    app = AppTest.from_file("../app.py", default_timeout=15).run()
    for page in ("manager", "chatbot", "simulator"):
        app.button(key=f"app_nav_{page}").click().run()
        assert not app.exception
        assert app.session_state["app_page"] == page


def test_full_practice_then_recommended_session(backend):
    app = open_simulator()
    app.button(key="sim_start").click().run()
    for number in range(1, 6):
        send(app, f"תשובה {number}")
        assert len(backend.calls["advance"]) == number
    assert app.session_state["sim_state"]["finished"]
    app.button(key="sim_finish").click().run()
    assert app.session_state["sim_evaluation"]["summary"]
    app.button(key="sim_next").click().run()
    assert not app.exception
    scenario, _, weaknesses = backend.calls["start"][-1]
    assert (scenario, weaknesses) == ("promotion", ["sales"])
    assert app.session_state["sim_state"]["turn_count"] == 0
    assert app.session_state["sim_evaluation"] is None


def test_snapshot_is_fixed_per_session_and_refreshed_next_time(backend):
    app = open_simulator()
    app.button(key="sim_start").click().run()
    backend.knowledge["products"][0]["price"] = 99
    send(app, "שלום")
    assert backend.calls["advance"][0][2]["products"][0]["price"] == 15
    app.button(key="sim_finish").click().run()
    assert backend.calls["evaluate"][0][1]["products"][0]["price"] == 15
    app.button(key="sim_next").click().run()
    assert backend.calls["start"][-1][1]["products"][0]["price"] == 99


def test_api_failure_keeps_conversation_and_draft(backend):
    app = open_simulator()
    app.button(key="sim_start").click().run()
    working = backend.engine.advance_simulation

    def fail(state, message, knowledge):
        state["messages"].clear()  # even a badly behaved engine must not hurt us
        raise RuntimeError("api down")

    backend.engine.advance_simulation = fail
    send(app, "תשובה חשובה")
    assert app.error and not app.exception
    assert len(app.session_state["sim_state"]["messages"]) == 1
    assert app.text_area[0].value == "תשובה חשובה"
    backend.engine.advance_simulation = working
    send(app, "תשובה חשובה")
    assert not app.error
    assert app.session_state["sim_state"]["turn_count"] == 1


def test_evaluation_failure_can_be_retried(backend):
    app = open_simulator()
    app.button(key="sim_start").click().run()
    send(app, "שלום")
    working = backend.engine.evaluate_simulation
    backend.engine.evaluate_simulation = lambda *_: {"scores": {}}
    app.button(key="sim_finish").click().run()
    assert app.error and app.session_state["sim_state"]["turn_count"] == 1
    backend.engine.evaluate_simulation = working
    app.button(key="sim_finish").click().run()
    assert app.session_state["sim_evaluation"]


def test_conversation_survives_navigation(backend):
    app = open_simulator()
    app.button(key="sim_start").click().run()
    send(app, "שלום")
    app.button(key="app_nav_manager").click().run()
    app.button(key="app_nav_simulator").click().run()
    assert app.session_state["sim_state"]["turn_count"] == 1


def test_voice_failure_leaves_text_working(backend, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")

    def fail(_text):
        raise audio.AudioUnavailableError("down")

    monkeypatch.setattr(audio, "synthesize_speech", fail)
    app = open_simulator()
    app.button(key="sim_start").click().run()
    app.toggle(key="sim_voice").set_value(True).run()
    assert not app.exception
    send(app, "ממשיך בטקסט")
    assert app.session_state["sim_state"]["turn_count"] == 1


def test_audio_without_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(audio.AudioUnavailableError):
        audio.synthesize_speech("שלום")
    with pytest.raises(audio.AudioUnavailableError):
        audio.transcribe_audio(b"x", "audio/wav")


def test_transcription_request_uses_hebrew_hint(monkeypatch):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return types.SimpleNamespace(text=" שלום ")

    client = types.SimpleNamespace(audio=types.SimpleNamespace(
        transcriptions=types.SimpleNamespace(create=create)))
    monkeypatch.setattr(audio, "_client", lambda: client)
    monkeypatch.delenv("OPENAI_TRANSCRIBE_MODEL", raising=False)
    assert audio.transcribe_audio(b"x", "audio/wav") == "שלום"
    assert sent["languages"] == ["he"] and "language" not in sent


def test_blank_base_url_is_ignored(backend, monkeypatch):
    import os
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    AppTest.from_file("../app.py", default_timeout=15).run()
    assert "OPENAI_BASE_URL" not in os.environ


def _fake_gemini(monkeypatch, part):
    import io
    import json
    sent = {}

    def urlopen(request, timeout):
        sent.update(url=request.full_url, key=request.get_header("X-goog-api-key"),
                    body=json.loads(request.data))
        return io.BytesIO(json.dumps(
            {"steps": [{"type": "model_output", "content": [part]}]}).encode())

    monkeypatch.setattr(audio.urllib.request, "urlopen", urlopen)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    monkeypatch.setenv("OPENAI_BASE_URL",
                       "https://generativelanguage.googleapis.com/v1beta/openai/")
    return sent


def test_gemini_speech_uses_shared_google_key(monkeypatch):
    sent = _fake_gemini(monkeypatch, {"type": "audio", "data": "UklGRgAA"})
    data = audio.synthesize_speech("שלום")
    assert audio.audio_format(data) == "audio/wav"
    assert sent["key"] == "test-not-a-key" and "test-not-a-key" not in sent["url"]
    assert sent["body"]["input"][0]["content"][0]["text"] == "שלום"


def test_gemini_transcription_and_silence(monkeypatch):
    sent = _fake_gemini(monkeypatch, {"type": "text", "text": " שלום "})
    assert audio.transcribe_audio(b"x", "audio/wav") == "שלום"
    assert sent["body"]["input"][1]["mime_type"] == "audio/wav"
    _fake_gemini(monkeypatch, {"type": "text", "text": "NO_SPEECH"})
    with pytest.raises(audio.AudioUnavailableError):
        audio.transcribe_audio(b"x", "audio/wav")


def test_gemini_unexpected_reply_is_a_clear_error(monkeypatch):
    _fake_gemini(monkeypatch, {"type": "thought"})
    with pytest.raises(audio.AudioUnavailableError):
        audio.synthesize_speech("שלום")

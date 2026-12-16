"""Local web server for the phone-style app (web/static/index.html).

Serves the page and a small JSON API that calls the team's real backend:
    chat        -> core.knowledge_chat.answer_question   (Leonid)
    knowledge   -> core.store.read_knowledge / save / reset (Or)
    promotions  -> core.ingestion extract / validate / merge (Or)
    simulation  -> core.simulation start / advance / evaluate (Anita)
    voice       -> core.audio transcribe / speak (Ilai)

Nothing here answers on its own: every reply comes from those modules, so the
page shows live AI when a key is set, and a clear error (or the chat's labeled
direct search) when it is not.

Run from the project folder:
    python -m web.server            # http://localhost:8000 (this computer only)
    python -m web.server --lan      # also reachable from a phone on the same Wi-Fi
Standard library only, plus python-dotenv (already in requirements.txt).
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import socket
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"

# Only these files are served; nothing else on disk is reachable.
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/mascot-white.png": ("mascot-white.png", "image/png"),
}
MAX_BODY_BYTES = 64 * 1024
MAX_AUDIO_BODY_BYTES = 8 * 1024 * 1024  # a recording, base64-encoded (core.audio caps it at 10 MB raw)
MAX_SIMULATIONS = 200

from core import audio, ingestion, knowledge_chat, llm, simulation, store

# Running simulations: id -> {"state": dict, "snapshot": knowledge at start}.
# The snapshot keeps feedback consistent even if the manager edits the store meanwhile.
_SIMS: dict[str, dict] = {}
_SIMS_LOCK = threading.Lock()


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------------------
# API handlers: each takes the parsed JSON body and returns a JSON-able dict
# ---------------------------------------------------------------------------

def api_status(_body: dict) -> dict:
    model = os.environ.get("OPENAI_MODEL", "").strip()
    has_key = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    return {"ai": bool(model and has_key), "model": model if has_key else "", "voice": audio.is_configured()}


def api_knowledge(_body: dict) -> dict:
    return {"knowledge": store.read_knowledge(), "runtime_copy": store.is_runtime_copy_active()}


def api_chat(body: dict) -> dict:
    question = _text(body, "question", 1000)
    history = [
        {"role": m.get("role"), "content": str(m.get("content", ""))[:2000]}
        for m in (body.get("history") or [])[-12:]
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]
    knowledge = store.read_knowledge()  # fresh on every question, as the contract asks
    result = knowledge_chat.answer_question(question, history, knowledge)
    names = _names(knowledge)
    result["sources"] = [{"id": i, "name": names.get(i, i)} for i in result.get("source_ids", [])]
    return result


def api_promotion_draft(body: dict) -> dict:
    text = _text(body, "text", 2000)
    knowledge = store.read_knowledge()
    draft = ingestion.extract_promotion_from_text(text, knowledge)
    return _review(draft, knowledge)


def api_promotion_approve(body: dict) -> dict:
    draft = body.get("draft")
    if not isinstance(draft, dict):
        raise ApiError(400, "אין טיוטה לאישור.")
    clean = ingestion.empty_draft(str(draft.get("mode") or "text"), ingestion.MANAGER_SOURCE)
    for promo in draft.get("promotions") or []:
        if isinstance(promo, dict):
            clean["promotions"].append(
                {k: copy.deepcopy(promo.get(k)) for k in ingestion.PROMOTION_FIELDS})
    knowledge = store.read_knowledge()
    errors = ingestion.validate_draft(clean, knowledge)
    if errors:
        raise ApiError(400, " ".join(errors))
    store.save_knowledge(ingestion.merge_draft(knowledge, clean))  # manager approved it
    return {"knowledge": store.read_knowledge(), "changes": ingestion.describe_changes(knowledge, clean)}


def api_reset(_body: dict) -> dict:
    store.reset_to_seed()
    return {"knowledge": store.read_knowledge()}


def api_sim_start(body: dict) -> dict:
    scenario_id = _text(body, "scenario_id", 40)
    weaknesses = [w for w in body.get("weaknesses") or [] if isinstance(w, str)]
    snapshot = store.read_knowledge()
    state = simulation.start_simulation(scenario_id, snapshot, weaknesses)
    sim_id = uuid.uuid4().hex
    with _SIMS_LOCK:
        if len(_SIMS) >= MAX_SIMULATIONS:
            _SIMS.pop(next(iter(_SIMS)))  # drop the oldest
        _SIMS[sim_id] = {"state": state, "snapshot": snapshot}
    return {"sim_id": sim_id, "state": state}


def api_sim_advance(body: dict) -> dict:
    sim = _sim(body)
    state = simulation.advance_simulation(sim["state"], _text(body, "message", 1000), sim["snapshot"])
    sim["state"] = state
    return {"state": state}


def api_sim_evaluate(body: dict) -> dict:
    sim = _sim(body)
    evaluation = simulation.evaluate_simulation(sim["state"], sim["snapshot"])
    return {"evaluation": evaluation, "policies": _policies_for(sim["state"]["scenario_id"], sim["snapshot"])}


def api_audio_transcribe(body: dict) -> dict:
    try:
        data = base64.b64decode(str(body.get("audio") or ""), validate=True)
    except (ValueError, TypeError):
        raise ApiError(400, "ההקלטה לא תקינה.") from None
    return {"text": audio.transcribe_audio(data, str(body.get("mime") or ""))}


def api_audio_speak(body: dict) -> dict:
    data = audio.synthesize_speech(_text(body, "text", 1000))
    return {"audio": base64.b64encode(data).decode("ascii"), "mime": audio.audio_format(data)}


ROUTES = {
    ("GET", "/api/status"): api_status,
    ("GET", "/api/knowledge"): api_knowledge,
    ("POST", "/api/chat"): api_chat,
    ("POST", "/api/promotion/draft"): api_promotion_draft,
    ("POST", "/api/promotion/approve"): api_promotion_approve,
    ("POST", "/api/reset"): api_reset,
    ("POST", "/api/sim/start"): api_sim_start,
    ("POST", "/api/sim/advance"): api_sim_advance,
    ("POST", "/api/sim/evaluate"): api_sim_evaluate,
    ("POST", "/api/audio/transcribe"): api_audio_transcribe,
    ("POST", "/api/audio/speak"): api_audio_speak,
}
BODY_LIMITS = {"/api/audio/transcribe": MAX_AUDIO_BODY_BYTES}

# Words that tie a store policy to a practice scenario (matched in the policy title).
SCENARIO_POLICY_WORDS = {
    "complaint": ("תלונ", "כועס", "פגום"),
    "recommendation": ("מכירה", "התאמת", "המלצ"),
    "promotion": ("מבצע",),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _text(body: dict, key: str, limit: int) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "חסר טקסט בבקשה.")
    return value.strip()[:limit]


def _sim(body: dict) -> dict:
    with _SIMS_LOCK:
        sim = _SIMS.get(str(body.get("sim_id", "")))
    if sim is None:
        raise ApiError(404, "התרגול לא נמצא (אולי השרת הופעל מחדש). התחילו תרגול חדש.")
    return sim


def _policies_for(scenario_id: str, knowledge: dict) -> list[dict]:
    """The store's own policies that the scenario practices, shown with the feedback."""
    words = SCENARIO_POLICY_WORDS.get(scenario_id, ())
    return [{"id": p["id"], "title": p.get("title", ""), "text": p.get("text", "")}
            for p in knowledge.get("policies", [])
            if isinstance(p, dict) and p.get("id") and any(w in p.get("title", "") for w in words)]


def _names(knowledge: dict) -> dict[str, str]:
    names = {p["id"]: p.get("name", "") for p in knowledge.get("products", [])}
    names.update({p["id"]: p.get("title", "") for p in knowledge.get("promotions", [])})
    names.update({p["id"]: p.get("title", "") for p in knowledge.get("policies", [])})
    return names


def _review(draft: dict, knowledge: dict) -> dict:
    names = _names(knowledge)
    for promo in draft.get("promotions", []):
        promo["product_names"] = [names.get(i, i) for i in promo.get("product_ids") or []]
    return {
        "draft": draft,
        "errors": ingestion.validate_draft(draft, knowledge),
        "changes": ingestion.describe_changes(knowledge, draft),
    }


def _error_for(exc: Exception) -> tuple[int, str]:
    """Map backend errors to a status and a Hebrew message safe to show on screen."""
    if isinstance(exc, ApiError):
        return exc.status, exc.message
    if isinstance(exc, audio.AudioUnavailableError):
        if "no speech" in str(exc):
            return 422, "לא שמעתי דיבור בהקלטה. נסו שוב, או הקלידו."
        return 503, "הקול לא זמין כרגע, אפשר להמשיך בכתב."
    if isinstance(exc, llm.LLMUnavailableError):
        return 503, f"מודל ה-AI לא זמין כרגע. {exc}"
    if isinstance(exc, (simulation.SimulationError, ingestion.IngestionError)):
        return 400, str(exc)
    if isinstance(exc, store.KnowledgeValidationError):
        return 400, "המאגר לא תקין: " + "; ".join(exc.errors[:3])
    return 500, "אירעה שגיאה לא צפויה. נסו שוב."


class Handler(BaseHTTPRequestHandler):
    server_version = "BakeryAssistant/1.0"

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path = self.path.split("?", 1)[0]
        if path in STATIC_FILES:
            name, ctype = STATIC_FILES[path]
            self._send(200, (STATIC / name).read_bytes(), ctype)
        elif ("GET", path) in ROUTES:
            self._api(ROUTES[("GET", path)], {})
        else:
            self._json(404, {"error": "לא נמצא."})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        handler = ROUTES.get(("POST", path))
        if handler is None:
            self._json(404, {"error": "לא נמצא."})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > BODY_LIMITS.get(path, MAX_BODY_BYTES):
            self._json(413, {"error": "הבקשה ארוכה מדי."})
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(400, {"error": "בקשה לא תקינה."})
            return
        self._api(handler, body if isinstance(body, dict) else {})

    def _api(self, handler, body: dict) -> None:
        try:
            self._json(200, handler(body))
        except Exception as exc:  # never show a stack trace on screen
            status, message = _error_for(exc)
            if status == 500:
                self.log_error("API error in %s: %r", self.path, exc)
            self._json(status, {"error": message})

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _send(self, status: int, data: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def _lan_address() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; picks the Wi-Fi address
            return s.getsockname()[0]
    except OSError:
        return "<this computer's IP>"


def load_settings() -> None:
    """Read the local .env (real environment variables win). Only when the server runs,
    never on import, so the test suite cannot pick up a real key by accident."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    if not os.environ.get("OPENAI_BASE_URL", "x").strip():
        del os.environ["OPENAI_BASE_URL"]  # an empty value would break the SDK


def main() -> None:
    load_settings()
    parser = argparse.ArgumentParser(description="Bakery assistant web app")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--lan", action="store_true",
                        help="also listen on the local network (to open it from a phone)")
    args = parser.parse_args()
    server = make_server("0.0.0.0" if args.lan else "127.0.0.1", args.port)
    status = api_status({})
    print(f"עוזר המאפייה פועל: http://localhost:{args.port}", flush=True)
    if args.lan:
        print(f"מהטלפון (אותה רשת Wi-Fi): http://{_lan_address()}:{args.port}", flush=True)
    print("AI חי: " + (status["model"] if status["ai"] else "לא מוגדר מפתח – הצ'אט יעבוד בחיפוש ישיר במאגר"), flush=True)
    print("לעצירה: Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

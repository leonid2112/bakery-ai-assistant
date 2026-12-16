"""Shared LLM wrapper (owner: Leonid).

One small entry point for the whole team:

    complete_json(system, user, *, image=None, mime_type=None) -> dict

It talks to any OpenAI-compatible chat completions API through the official
`openai` SDK. Configuration comes only from environment variables (or a local,
git-ignored `.env` file); no secret is ever stored in code or logged:

    OPENAI_API_KEY       required
    OPENAI_MODEL         required (no default: the team must pick a real model)
    OPENAI_BASE_URL      optional, for another OpenAI-compatible provider
    LLM_TIMEOUT_SECONDS  optional, default 30

Every failure (missing key/model, network, provider error, image not
supported, invalid JSON) raises LLMUnavailableError with a short Hebrew
message that a UI can show as-is.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 30.0
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class LLMUnavailableError(Exception):
    """The model could not produce a usable JSON answer. Message is user-safe."""


def _load_dotenv_once() -> None:
    """Read KEY=VALUE lines from the project .env without overriding real env vars."""
    if getattr(_load_dotenv_once, "_done", False):
        return
    _load_dotenv_once._done = True  # type: ignore[attr-defined]
    # Under pytest the key must come from the real environment, set on purpose,
    # so a local .env never makes the test suite spend paid API calls.
    if "PYTEST_CURRENT_TEST" in os.environ or not _ENV_FILE.is_file():
        return
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _config() -> tuple[str, str, str | None, float]:
    _load_dotenv_once()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    if not api_key:
        raise LLMUnavailableError("לא הוגדר מפתח API במשתנה OPENAI_API_KEY.")
    if not model:
        raise LLMUnavailableError("לא הוגדר מודל במשתנה OPENAI_MODEL.")
    try:
        timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS)
    except ValueError:
        timeout = DEFAULT_TIMEOUT_SECONDS
    return api_key, model, base_url, timeout


def _parse_json_object(text: str) -> dict:
    """Parse the model output as a JSON object, tolerating a ```json fence."""
    cleaned = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Last resort: the outermost {...} block.
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMUnavailableError("המודל החזיר תשובה שאינה JSON תקין.") from None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            raise LLMUnavailableError("המודל החזיר תשובה שאינה JSON תקין.") from None
    if not isinstance(data, dict):
        raise LLMUnavailableError("המודל החזיר JSON שאינו אובייקט.")
    return data


def complete_json(
    system: str,
    user: str,
    *,
    image: bytes | None = None,
    mime_type: str | None = None,
) -> dict:
    """Send one system + user turn (optionally with an image) and return a dict.

    Ask for JSON in `system`; this function also requests JSON mode when the
    provider supports it. Never returns a string; raises LLMUnavailableError.
    """
    api_key, model, base_url, timeout = _config()
    try:
        import openai
    except ImportError:
        raise LLMUnavailableError("חבילת openai לא מותקנת (pip install openai).") from None

    if image is not None:
        if not mime_type or not mime_type.startswith("image/"):
            raise LLMUnavailableError("לתמונה חסר סוג קובץ תקין (למשל image/png).")
        data_url = f"data:{mime_type};base64,{base64.b64encode(image).decode('ascii')}"
        user_content: object = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    else:
        user_content = user

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=1)

    def _call(json_mode: bool):
        # No temperature/max_tokens: some models reject them; keep the call portable.
        kwargs = {"model": model, "messages": messages}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return client.chat.completions.create(**kwargs)

    try:
        try:
            response = _call(json_mode=True)
        except openai.BadRequestError as exc:
            # Some compatible providers reject JSON mode; retry once without it.
            if "response_format" not in str(exc) and "json" not in str(exc).lower():
                raise
            response = _call(json_mode=False)
    except openai.AuthenticationError:
        raise LLMUnavailableError("מפתח ה-API נדחה על ידי הספק. בדקו את OPENAI_API_KEY.") from None
    except openai.NotFoundError:
        raise LLMUnavailableError("המודל או כתובת הספק לא נמצאו. בדקו את OPENAI_MODEL / OPENAI_BASE_URL.") from None
    except openai.RateLimitError:
        raise LLMUnavailableError("חרגנו ממגבלת השימוש אצל ספק ה-AI. נסו שוב בעוד רגע.") from None
    except openai.APITimeoutError:
        raise LLMUnavailableError("ספק ה-AI לא ענה בזמן. נסו שוב.") from None
    except openai.APIConnectionError:
        raise LLMUnavailableError("אין חיבור לספק ה-AI. בדקו את החיבור לאינטרנט.") from None
    except openai.BadRequestError as exc:
        if image is not None:
            raise LLMUnavailableError("המודל דחה את הבקשה; ייתכן שאינו תומך בתמונות.") from None
        raise LLMUnavailableError(f"הבקשה למודל נדחתה ({type(exc).__name__}).") from None
    except openai.OpenAIError as exc:
        raise LLMUnavailableError(f"שגיאה מספק ה-AI ({type(exc).__name__}).") from None

    try:
        text = response.choices[0].message.content or ""
    except (AttributeError, IndexError):
        raise LLMUnavailableError("המודל החזיר תשובה ריקה.") from None
    if not text.strip():
        raise LLMUnavailableError("המודל החזיר תשובה ריקה.")
    return _parse_json_object(text)

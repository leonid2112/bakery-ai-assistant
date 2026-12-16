"""Optional voice layer. The app must keep working in text when this fails."""
from __future__ import annotations

import os

# Override through env if the approved provider uses other model names.
DEFAULT_TRANSCRIBE_MODEL = "gpt-transcribe"
# Provider shutdown announced for 2027-01-06; replace it after the hackathon.
DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
DEFAULT_VOICE = "alloy"
MAX_AUDIO_BYTES = 10 * 1024 * 1024

_EXTENSIONS = {
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
    "audio/webm": "webm", "audio/mpeg": "mp3", "audio/mp3": "mp3",
    "audio/mp4": "mp4", "audio/ogg": "ogg",
}


class AudioUnavailableError(Exception):
    """Voice is not configured, or the provider call failed."""


def is_configured() -> bool:
    """True when a key exists. This does not prove the provider supports audio."""
    return bool(os.getenv("OPENAI_API_KEY"))


def _client():
    if not is_configured():
        raise AudioUnavailableError("OPENAI_API_KEY is not set")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise AudioUnavailableError("openai package is not installed") from exc
    # OPENAI_BASE_URL is picked up by the SDK when set.
    return OpenAI(timeout=30, max_retries=1)


def transcribe_audio(audio: bytes, mime_type: str) -> str:
    """Transcribe Hebrew speech to text."""
    if not audio:
        raise AudioUnavailableError("empty recording")
    if len(audio) > MAX_AUDIO_BYTES:
        raise AudioUnavailableError("recording is too large")
    base_type = (mime_type or "").split(";")[0].strip().lower()
    extension = _EXTENSIONS.get(base_type)
    if extension is None:
        raise AudioUnavailableError(f"unsupported audio type: {mime_type}")
    client = _client()
    model = os.getenv("OPENAI_TRANSCRIBE_MODEL") or DEFAULT_TRANSCRIBE_MODEL
    # gpt-transcribe takes a list of language hints; older models take one value.
    hint = {"languages": ["he"]} if model.startswith("gpt-transcribe") else {"language": "he"}
    try:
        result = client.audio.transcriptions.create(
            model=model,
            file=(f"speech.{extension}", audio, base_type),
            **hint,
        )
    except Exception as exc:
        raise AudioUnavailableError(f"transcription failed: {type(exc).__name__}") from exc
    text = (getattr(result, "text", "") or "").strip()
    if not text:
        raise AudioUnavailableError("no speech recognised")
    return text


def synthesize_speech(text: str) -> bytes:
    """Return MP3 bytes for the given text."""
    if not text.strip():
        raise AudioUnavailableError("empty text")
    client = _client()
    try:
        response = client.audio.speech.create(
            model=os.getenv("OPENAI_TTS_MODEL") or DEFAULT_TTS_MODEL,
            voice=os.getenv("OPENAI_TTS_VOICE") or DEFAULT_VOICE,
            input=text[:2000],
            response_format="mp3",
        )
        data = response.read()
    except Exception as exc:
        raise AudioUnavailableError(f"speech failed: {type(exc).__name__}") from exc
    if not data:
        raise AudioUnavailableError("provider returned no audio")
    return data

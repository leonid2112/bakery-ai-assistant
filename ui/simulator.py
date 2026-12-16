"""Training simulation screen. The engine itself lives in core/simulation.py."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import os
from pathlib import Path

import streamlit as st

from core import audio

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MAX_EMPLOYEE_TURNS = 5

SCENARIOS = {
    "recommendation": ("המלצה על מוצר", "לקוח מתלבט ורוצה עזרה בבחירה."),
    "complaint": ("טיפול בתלונה", "לקוח לא מרוצה מגיע לדלפק."),
    "promotion": ("שאלה על מבצע", "לקוח רוצה להבין מה כולל המבצע."),
}
METRICS = {
    "product_knowledge": "ידע במוצרים",
    "customer_service": "שירות לקוחות",
    "sales": "מכירה",
    "problem_solving": "פתרון בעיות",
}

# Employee messages are only added to sim_state after the engine succeeds, so
# an API failure never loses or duplicates part of the conversation.
DEFAULTS = {
    "sim_state": None,
    "sim_snapshot": None,
    "sim_evaluation": None,
    "sim_weaknesses": None,
    "sim_error": None,
    "sim_run": 0,          # distinguishes widgets of separate sessions
    "sim_mock": False,     # True when the current session used the dev mock
    "sim_speech": {},      # message hash -> audio bytes, or None after a failure
}


class ContractError(Exception):
    """A component returned data that does not match the shared contract."""


# --- Backend access -------------------------------------------------------

def _load(module_name: str):
    """Return (module, is_mock). The mock needs an explicit opt-in."""
    try:
        return importlib.import_module(module_name), False
    except ModuleNotFoundError as exc:
        if exc.name != module_name or os.getenv("HIT_DEV_MOCK") != "1":
            raise
    return importlib.import_module("dev.mock_backend"), True


def _check_state(state) -> dict:
    ok = (
        isinstance(state, dict)
        and state.get("scenario_id") in SCENARIOS
        and isinstance(state.get("turn_count"), int)
        and isinstance(state.get("finished"), bool)
        and isinstance(state.get("messages"), list)
        and state["messages"]
        and all(isinstance(m, dict) and m.get("role") in ("customer", "employee")
                and isinstance(m.get("content"), str) for m in state["messages"])
    )
    if not ok:
        raise ContractError("simulation state")
    return state


def _check_evaluation(result) -> dict:
    ok = (
        isinstance(result, dict)
        and isinstance(result.get("scores"), dict)
        and all(isinstance(result["scores"].get(m), (int, float))
                and 0 <= result["scores"][m] <= 100 for m in METRICS)
        and all(isinstance(result.get(k), list)
                for k in ("strengths", "improvements", "weaknesses"))
        and all(w in METRICS for w in result["weaknesses"])
        and result.get("recommended_scenario") in SCENARIOS
        and isinstance(result.get("summary"), str)
    )
    if not ok:
        raise ContractError("simulation evaluation")
    return result


def _friendly_error(exc: Exception) -> str:
    print(f"[simulator] {type(exc).__name__}: {exc}")
    if isinstance(exc, ModuleNotFoundError):
        return f"רכיב שהסימולציה צריכה עדיין לא חובר ({exc.name})."
    if type(exc).__name__ == "LLMUnavailableError":
        return "שירות ה-AI לא זמין כרגע. בדקו את המפתח ואת החיבור ונסו שוב."
    if isinstance(exc, ContractError):
        return "התקבלה תשובה לא תקינה ממנוע הסימולציה. נסו שוב."
    return "הפעולה נכשלה. נסו שוב בעוד רגע."


# --- Actions --------------------------------------------------------------

def _start(scenario_id: str, weaknesses: list[str] | None = None) -> bool:
    ss = st.session_state
    try:
        store, mock_store = _load("core.store")
        engine, mock_engine = _load("core.simulation")
        snapshot = copy.deepcopy(store.read_knowledge())
        state = _check_state(engine.start_simulation(
            scenario_id, copy.deepcopy(snapshot), weaknesses))
    except Exception as exc:
        ss["sim_error"] = _friendly_error(exc)
        return False
    ss["sim_run"] += 1
    ss["sim_snapshot"] = snapshot
    ss["sim_state"] = state
    ss["sim_weaknesses"] = weaknesses
    ss["sim_evaluation"] = None
    ss["sim_error"] = None
    ss["sim_mock"] = mock_store or mock_engine
    ss["sim_speech"] = {}
    return True


def _advance(message: str) -> bool:
    ss = st.session_state
    try:
        engine, _ = _load("core.simulation")
        new_state = _check_state(engine.advance_simulation(
            copy.deepcopy(ss["sim_state"]), message, copy.deepcopy(ss["sim_snapshot"])))
        if new_state["turn_count"] <= ss["sim_state"]["turn_count"]:
            raise ContractError("turn_count did not advance")
    except Exception as exc:
        ss["sim_error"] = _friendly_error(exc) + " השיחה וההודעה שכתבת נשמרו."
        return False
    ss["sim_state"] = new_state
    ss["sim_error"] = None
    return True


def _evaluate() -> bool:
    ss = st.session_state
    state = copy.deepcopy(ss["sim_state"])
    state["finished"] = True  # covers ending early
    try:
        engine, _ = _load("core.simulation")
        result = _check_evaluation(
            engine.evaluate_simulation(state, copy.deepcopy(ss["sim_snapshot"])))
    except Exception as exc:
        ss["sim_error"] = _friendly_error(exc) + " השיחה נשמרה."
        return False
    ss["sim_state"] = state
    ss["sim_evaluation"] = result
    ss["sim_error"] = None
    return True


def _reset() -> None:
    for key in ("sim_state", "sim_snapshot", "sim_evaluation", "sim_weaknesses", "sim_error"):
        st.session_state[key] = None
    st.session_state["sim_mock"] = False


def _transcribe_into_draft(audio_key: str, draft_key: str) -> None:
    """Runs only after the user records. The text stays editable before sending."""
    recording = st.session_state.get(audio_key)
    if recording is None:
        return
    try:
        st.session_state[draft_key] = audio.transcribe_audio(
            recording.getvalue(), recording.type)
        st.session_state["sim_error"] = None
    except Exception as exc:
        print(f"[simulator] {type(exc).__name__}: {exc}")
        st.session_state["sim_error"] = "התמלול לא הצליח. אפשר להקליט שוב או להקליד."


# --- Views ----------------------------------------------------------------

@st.cache_data
def _asset_uri(name: str, modified: float) -> str:
    data = base64.b64encode((ASSETS / name).read_bytes()).decode()
    return f"data:image/svg+xml;base64,{data}"


def _uri(name: str) -> str:
    path = ASSETS / name
    return _asset_uri(name, path.stat().st_mtime) if path.exists() else ""


def _bubble_text(text: str) -> str:
    """Escape HTML and Markdown so conversation content is shown literally."""
    escaped = "".join(c if c.isalnum() or c in " \n" else f"&#{ord(c)};" for c in text)
    return "<br>".join(escaped.splitlines())


def _scene(scenario_id: str, line: str = "") -> None:
    bubble = f'<div class="sim-bubble">{_bubble_text(line)}</div>' if line else ""
    st.markdown(f"""<style>
.sim-scene {{ position:relative; height:330px; margin-bottom:14px; border-radius:14px; overflow:hidden;
  background:#dfe9e4 url('{_uri("bakery_background.svg")}') center/cover no-repeat; }}
.sim-customer {{ position:absolute; bottom:0; left:4%; height:88%; aspect-ratio:300/380;
  background:center bottom/contain no-repeat; }}
.sim-bubble {{ position:absolute; top:18px; right:4%; width:min(54%,460px); max-height:290px;
  overflow:auto; background:#fff; color:#20302d; border-radius:14px 14px 14px 3px;
  padding:14px 16px; font-size:1.05rem; line-height:1.5; white-space:pre-wrap;
  text-align:right; box-shadow:0 2px 8px rgba(20,40,35,.18); }}
@media (max-width:640px) {{
  .sim-scene {{ height:300px; }} .sim-customer {{ height:62%; left:0; }}
  .sim-bubble {{ width:auto; left:4%; max-height:140px; font-size:1rem; }} }}
</style>""", unsafe_allow_html=True)
    # One line and a separate call: Markdown would split a multi-line tag.
    customer = _uri(f"customer_{scenario_id}.svg")
    st.markdown(
        '<div class="sim-scene"><div class="sim-customer" role="img" '
        'aria-label="איור של לקוח מדומה בדלפק המאפייה" '
        f"style=\"background-image:url('{customer}')\"></div>{bubble}</div>",
        unsafe_allow_html=True)


def _show_error() -> None:
    if st.session_state["sim_error"]:
        st.error(st.session_state["sim_error"])


def _render_setup() -> None:
    st.subheader("סימולציית הכשרה")
    st.write("בחרו מצב, דברו עם לקוח מדומה וקבלו משוב. "
             f"בכל תרגול יש עד {MAX_EMPLOYEE_TURNS} תשובות שלכם.")
    scenario_id = st.radio("מצב לתרגול", list(SCENARIOS), key="sim_choice",
                           format_func=lambda s: SCENARIOS[s][0],
                           captions=[d for _, d in SCENARIOS.values()], horizontal=True)
    _scene(scenario_id)
    _show_error()
    if st.button("התחל תרגול", type="primary", key="sim_start"):
        with st.spinner("הלקוח נכנס למאפייה..."):
            _start(scenario_id)
        st.rerun()


def _render_voice_output(line: str) -> None:
    """Play the customer's line. One attempt per line, so reruns stay cheap."""
    cache = st.session_state["sim_speech"]
    key = hashlib.sha256(line.encode()).hexdigest()
    fresh = key not in cache
    if fresh:
        try:
            with st.spinner("מכין את קול הלקוח..."):
                cache[key] = audio.synthesize_speech(line)
        except Exception as exc:
            print(f"[simulator] {type(exc).__name__}: {exc}")
            cache[key] = None
    if cache[key]:
        st.audio(cache[key], format=audio.audio_format(cache[key]), autoplay=fresh)
    else:
        st.caption("השמעת הקול לא זמינה כרגע. ממשיכים בטקסט.")


def _render_transcript(messages: list[dict]) -> None:
    for message in messages:
        is_customer = message["role"] == "customer"
        with st.chat_message("assistant" if is_customer else "user",
                             avatar="🧑" if is_customer else "🥐"):
            # st.text: conversation content is data, never markup.
            st.caption("לקוח" if is_customer else "העובד")
            st.text(message["content"])


def _render_conversation() -> None:
    ss = st.session_state
    state = ss["sim_state"]
    turn = state["turn_count"]
    finished = state["finished"] or turn >= MAX_EMPLOYEE_TURNS
    customer_line = next((m["content"] for m in reversed(state["messages"])
                          if m["role"] == "customer"), "")

    st.subheader(SCENARIOS[state["scenario_id"]][0])
    if ss["sim_weaknesses"]:
        st.caption("דגש בתרגול: " + ", ".join(METRICS.get(w, w) for w in ss["sim_weaknesses"]))
    _scene(state["scenario_id"], customer_line)

    voice = False
    if audio.is_configured():
        voice = st.toggle("תרגול בקול (ניסיוני)", key="sim_voice",
                          help="הקול של הלקוח נוצר על ידי AI. ההקלטה נשלחת לספק ה-AI לתמלול.")
    else:
        st.caption("תרגול בקול לא זמין כי לא הוגדר מפתח API. התרגול בטקסט אינו תלוי בקול.")
    if voice and customer_line:
        _render_voice_output(customer_line)

    if not finished:
        # Keys include run+turn: a double click on an already handled turn
        # refers to a widget that no longer exists, so it cannot send twice.
        suffix = f"{ss['sim_run']}_{turn}"
        draft_key = f"sim_draft_{suffix}"
        if voice:
            audio_key = f"sim_audio_{suffix}"
            st.audio_input("הקליטו תשובה, בדקו את התמלול ואז שלחו", key=audio_key,
                           on_change=_transcribe_into_draft, args=(audio_key, draft_key))
        with st.form(f"sim_form_{suffix}", border=False):
            draft = st.text_area("התשובה שלך ללקוח", key=draft_key, max_chars=1000,
                                 height=90, placeholder="כתבו כאן מה הייתם אומרים ללקוח")
            sent = st.form_submit_button("שליחה", type="primary")
        st.caption(f"תשובה {turn + 1} מתוך {MAX_EMPLOYEE_TURNS}")
        if sent:
            if draft.strip():
                with st.spinner("הלקוח חושב..."):
                    _advance(draft.strip())
                st.rerun()
            st.warning("כתבו תשובה לפני השליחה.")
    else:
        st.info("השיחה הסתיימה. אפשר לקבל משוב.")

    _show_error()
    with st.container(horizontal=True):
        if st.button("קבלת משוב" if finished else "סיום וקבלת משוב", key="sim_finish",
                     type="primary" if finished else "secondary", disabled=turn == 0):
            with st.spinner("מכין משוב..."):
                _evaluate()
            st.rerun()
        st.button("יציאה מהתרגול", key="sim_quit", on_click=_reset)

    if len(state["messages"]) > 1:
        with st.expander("השיחה עד עכשיו", expanded=True):
            _render_transcript(state["messages"])


def _render_list(title: str, items: list[str], empty: str) -> None:
    st.markdown(f"**{title}**")
    for item in items:
        st.text(f"• {item}")
    if not items:
        st.caption(empty)


def _render_feedback() -> None:
    ss = st.session_state
    result = ss["sim_evaluation"]
    st.subheader("המשוב שלך")
    st.text(result["summary"])

    columns = st.columns(2)
    for index, (metric, label) in enumerate(METRICS.items()):
        score = round(result["scores"][metric])
        columns[index % 2].progress(score / 100, text=f"{label}: {score} מתוך 100")
    st.caption("הציונים הם מדדי תרגול שנוצרו אוטומטית. הם אינם הערכה רשמית של עובד "
               "ואינם מודדים ביצועים בעבודה.")

    left, right = st.columns(2)
    with left:
        _render_list("מה עבד טוב", result["strengths"], "לא צוינו חוזקות בשיחה הזו.")
    with right:
        _render_list("מה כדאי לשפר", result["improvements"], "לא צוינו נקודות לשיפור.")

    next_id = result["recommended_scenario"]
    st.markdown(f"**התרגול הבא שמומלץ לך:** {SCENARIOS[next_id][0]}")
    if result["weaknesses"]:
        st.caption("נתמקד ב: " + ", ".join(METRICS[w] for w in result["weaknesses"]))
    _show_error()
    with st.container(horizontal=True):
        if st.button("התחל את התרגול הבא", type="primary", key="sim_next"):
            with st.spinner("הלקוח הבא נכנס..."):
                _start(next_id, list(result["weaknesses"]))
            st.rerun()
        st.button("בחירת מצב אחר", key="sim_choose", on_click=_reset)
    with st.expander("השיחה המלאה"):
        _render_transcript(ss["sim_state"]["messages"])


def render_simulator() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = copy.copy(value)
    ss = st.session_state
    if ss["sim_mock"]:
        st.warning("מצב בדיקה: התגובות והציונים כאן קבועים מראש. זה לא AI חי.")
    if ss["sim_evaluation"]:
        _render_feedback()
    elif ss["sim_state"]:
        _render_conversation()
    else:
        _render_setup()

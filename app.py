"""App shell: page setup, RTL styling, navigation and component loading."""
from __future__ import annotations

import importlib
import os

import streamlit as st

try:  # Local .env support; real environment variables always win.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass
# .env.example leaves this blank, and the OpenAI SDK would use "" as the address.
if not os.environ.get("OPENAI_BASE_URL", "x").strip():
    del os.environ["OPENAI_BASE_URL"]

# key -> (nav label, module, render function, owner)
PAGES = {
    "manager": ("ניהול ידע", "ui.manager", "render_manager", "אור"),
    "chatbot": ("עוזר לעובד", "ui.chatbot", "render_chatbot", "לאוניד"),
    "simulator": ("סימולציית הכשרה", "ui.simulator", "render_simulator", "עילאי"),
}

CSS = """
<style>
.stApp, [data-testid="stDialog"], [data-testid="stPopoverBody"] { direction: rtl; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label,
.stApp textarea, .stApp input, [data-testid="stCaptionContainer"] { text-align: right; }
.stApp textarea, .stApp input { direction: rtl; }
.stApp .stButton button p, .stApp .stFormSubmitButton button p { text-align: center; }
.stApp input[type="number"], .stApp pre, .stApp code { direction: ltr; text-align: left; }
.block-container { max-width: 1080px; padding-top: 3.5rem; }
</style>
"""


def load_renderer(module_name: str, func_name: str):
    """Return (render_function, problem). problem is None, 'missing' or 'broken'."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # A missing dependency inside the module is a different problem
        # from the module itself not having been merged yet.
        return None, "missing" if exc.name == module_name else f"broken:{exc}"
    except Exception as exc:  # e.g. SyntaxError during integration
        return None, f"broken:{type(exc).__name__}"
    render = getattr(module, func_name, None)
    return (render, None) if callable(render) else (None, f"broken:{func_name} not found")


def render_page(page: str) -> None:
    label, module_name, func_name, owner = PAGES[page]
    render, problem = load_renderer(module_name, func_name)
    if problem == "missing":
        st.info(f"המסך „{label}” עדיין לא חובר לאפליקציה (באחריות {owner}).")
        st.caption(f"קובץ חסר: {module_name.replace('.', '/')}.py")
        return
    if problem:
        st.error(f"המסך „{label}” לא נטען. שאר המסכים ממשיכים לעבוד.")
        st.caption(f"פרט טכני: {problem.removeprefix('broken:')}")
        return
    try:
        render()
    except Exception as exc:
        # Type only: exception text may contain request details.
        print(f"[app] {module_name} failed: {type(exc).__name__}: {exc}")
        st.error(f"אירעה תקלה במסך „{label}”. אפשר לנסות שוב או לעבור למסך אחר.")
        st.caption(f"פרט טכני: {type(exc).__name__}")


def _go(page: str) -> None:
    st.session_state["app_page"] = page


def main() -> None:
    st.set_page_config(page_title="מאפיית דמו | הכשרת עובדים", page_icon="🥐", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("app_page", "manager")
    current = st.session_state["app_page"]

    st.title("מאפיית דמו")
    st.caption("הכשרה ותמיכה לעובדי מאפייה. אבטיפוס להדגמה, כל הנתונים הם נתוני דמו.")

    with st.container(horizontal=True):
        for key, (label, *_rest) in PAGES.items():
            st.button(label, key=f"app_nav_{key}", on_click=_go, args=(key,),
                      type="primary" if key == current else "secondary")
    st.divider()
    render_page(current)


if __name__ == "__main__":
    main()

"""Employee screen: read-only catalog + knowledge chat (owner: Leonid).

render_chatbot() is called by app.py (Ilai). Session keys use the "chat_" prefix.
The knowledge is re-read with core.store.read_knowledge() on every rerun, so an
approved manager update shows up on the next question. The employee screen never
writes to the knowledge.

Standalone dev run (before app.py exists):  streamlit run ui/chatbot.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

if __name__ == "__main__":  # standalone run: make the project root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from core.knowledge_chat import DIRECT_LABEL, answer_question, filter_approved_knowledge

AVAILABILITY_LABELS = {"available": "זמין", "unavailable": "לא זמין", "unknown": "לא ידוע"}
STATUS_LABELS = {"answered": "✅ נענה מהמאגר", "insufficient_info": "⚠️ אין מספיק מידע במאגר", "error": "❌ שגיאה"}

# Used only if Or's core/store.py is not in the project yet. Clearly labeled in the UI.
FALLBACK_DEMO_KNOWLEDGE = {
    "business_name": "מאפיית דמו",
    "currency": "ILS",
    "products": [
        {"id": "prod-001", "name": "קרואסון שוקולד", "category": "מאפים", "price": 15,
         "price_unit": "יחידה", "description": "מוצר דמו", "availability": "unknown",
         "allergens": None, "kosher_status": None, "source": "demo-menu"},
    ],
    "promotions": [
        {"id": "promo-001", "title": "מבצע קרואסונים (נתוני דמו)", "details": "2 קרואסוני שוקולד ב-25 ש״ח",
         "product_ids": ["prod-001"], "valid_from": None, "valid_to": None, "active": True,
         "source": "demo-promotion"},
    ],
    "policies": [
        {"id": "policy-001", "title": "טיפול בתלונות",
         "text": "התנצל, ברר את הבעיה ובדוק מול אחראי המשמרת את הפתרון המאושר.", "source": "demo-policy"},
    ],
    "is_demo": True,
}


def _load_knowledge() -> tuple[dict | None, str | None]:
    """Return (knowledge, warning). Never raises."""
    try:
        from core.store import read_knowledge
    except ImportError:
        return FALLBACK_DEMO_KNOWLEDGE, "שכבת המאגר (core/store.py) עדיין לא מחוברת — מוצגים נתוני דמו קבועים מתוך מסך הצ'אט."
    try:
        knowledge = read_knowledge()
    except Exception as exc:  # show a friendly message, not a broken screen
        return None, f"לא הצלחתי לקרוא את מאגר הידע ({type(exc).__name__}). פנו לאחראי המשמרת."
    if not isinstance(knowledge, dict):
        return None, "מאגר הידע החזיר נתונים בפורמט לא צפוי."
    return knowledge, None


def _fmt_price(product: dict, currency: str | None) -> str:
    price = product.get("price")
    if price is None:
        return "לא ידוע"
    # "ש״ח" instead of "₪": the symbol jumps sides next to digits in RTL text.
    symbol = "ש״ח" if currency in (None, "ILS") else currency
    unit = product.get("price_unit")
    return f"{price} {symbol}" + (f" ל{unit}" if unit else "")


def _pill(text: str, kind: str) -> str:
    """Small colored label: kind is ok / no / unknown."""
    return f'<span class="chat-pill chat-pill-{kind}">{html.escape(text)}</span>'


def _cell(value: str | None) -> str:
    """Escaped value, or a grey 'לא ידוע' pill when the store has no verified value."""
    return html.escape(value) if value else _pill("לא ידוע", "unknown")


def _product_row(p: dict, currency: str | None) -> str:
    availability = p.get("availability")
    if availability == "available":
        avail = _pill("זמין", "ok")
    elif availability == "unavailable":
        avail = _pill("לא זמין", "no")
    else:
        avail = _pill("לא ידוע", "unknown")
    allergens = p.get("allergens")
    allergens_text = (", ".join(allergens) or "אין רשומים") if isinstance(allergens, list) else None
    price = _fmt_price(p, currency) if p.get("price") is not None else None
    cells = [
        f"<strong>{_cell(p.get('name'))}</strong>",
        _cell(p.get("category")),
        _cell(price),
        avail,
        _cell(allergens_text),
        _cell(p.get("kosher_status")),
    ]
    # data-label lets the phone layout show each value as "label: value" inside a card.
    return "<tr>" + "".join(
        f'<td data-label="{label}">{c}</td>' for label, c in zip(CATALOG_COLUMNS, cells)
    ) + "</tr>"


CATALOG_COLUMNS = ("מוצר", "קטגוריה", "מחיר", "זמינות", "אלרגנים", "כשרות")
ALL_CATEGORIES = "כל הקטגוריות"


def _render_catalog(approved: dict) -> None:
    query = st.text_input("חיפוש מוצר", key="chat_catalog_query", placeholder="למשל: קרואסון").strip()
    categories = sorted({p.get("category") or "לא ידוע" for p in approved["products"]})
    category = st.selectbox("קטגוריה", [ALL_CATEGORIES, *categories], key="chat_catalog_category")
    products = approved["products"]
    if category != ALL_CATEGORIES:
        products = [p for p in products if (p.get("category") or "לא ידוע") == category]
    if query:
        products = [p for p in products if query in f"{p.get('name', '')} {p.get('category', '')}"]
    if not approved["products"]:
        st.info("אין עדיין מוצרים מאושרים במאגר.")
    elif not products:
        st.info("לא נמצאו מוצרים מתאימים לחיפוש.")
    else:
        st.caption(f"{len(products)} מוצרים")
        head = "".join(f"<th>{h}</th>" for h in CATALOG_COLUMNS)
        body = "".join(_product_row(p, approved.get("currency")) for p in products)
        st.markdown(  # every value is escaped in _cell / _pill
            f'<table class="chat-table" dir="rtl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
            unsafe_allow_html=True,
        )
        st.caption("לא ידוע פירושו שאין במאגר מידע מאומת, ולא שאין. במקרה של ספק פונים לאחראי המשמרת.")

    if approved["promotions"]:
        st.markdown("**מבצעים פעילים**")
        cards = []
        for promo in approved["promotions"]:
            start, end = promo.get("valid_from"), promo.get("valid_to")
            if start or end:
                dates = f"בתוקף מ-{start or 'לא ידוע'} עד {end or 'לא ידוע'}"
            else:
                dates = "אין תאריכי תוקף ידועים"
            cards.append(
                f'<div class="chat-card"><strong>{html.escape(promo.get("title", ""))}</strong>'
                f'<div>{html.escape(promo.get("details", ""))}</div>'
                f'<div class="chat-card-note">{html.escape(dates)}</div></div>'
            )
        st.markdown(f'<div class="chat-cards">{"".join(cards)}</div>', unsafe_allow_html=True)
    if approved["policies"]:
        with st.expander("נהלים"):
            for policy in approved["policies"]:
                st.markdown(f"**{policy.get('title', '')}**: {policy.get('text', '')}")


def _source_names(source_ids: list[str], knowledge: dict) -> list[str]:
    names = {}
    for p in knowledge.get("products") or []:
        names[p.get("id")] = f"מוצר: {p.get('name')}"
    for p in knowledge.get("promotions") or []:
        names[p.get("id")] = f"מבצע: {p.get('title')}"
    for p in knowledge.get("policies") or []:
        names[p.get("id")] = f"נוהל: {p.get('title')}"
    return [names[s] for s in source_ids if s in names]  # unknown IDs are never shown


def _render_message(message: dict, knowledge: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"].replace("\n", "  \n"))  # keep line breaks
        if message["role"] == "assistant":
            caption = STATUS_LABELS.get(message.get("status"), "")
            if message["content"].startswith(DIRECT_LABEL):
                caption += " · מצב גיבוי: חיפוש ישיר, בלי AI"
            sources = _source_names(message.get("source_ids") or [], knowledge)
            if sources:
                caption += " · מקורות: " + ", ".join(sources)
            if caption:
                st.caption(caption)


def _ask(text: str) -> None:
    st.session_state["chat_pending"] = text


def _suggested_questions(approved: dict) -> list[str]:
    """Up to three example questions built from the current store, so they always match it."""
    products = approved["products"]
    priced = next((p for p in products if p.get("price") is not None), None)
    no_allergens = next((p for p in products if p.get("allergens") is None), None)
    questions = []
    if priced:
        questions.append(f"כמה עולה {priced['name']}?")
    if approved["promotions"]:
        questions.append("מה המבצעים היום?")
    if no_allergens:
        questions.append(f"יש אגוזים ב{no_allergens['name']}?")  # shows the "not verified" answer
    return questions


def _render_chat(knowledge: dict) -> None:
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    history = st.session_state["chat_history"]

    if not history:
        suggestions = _suggested_questions(filter_approved_knowledge(knowledge))
        if suggestions:
            st.caption("שאלות לדוגמה, לחצו כדי לשאול:")
            with st.container(horizontal=True):
                for i, text in enumerate(suggestions):
                    st.button(text, key=f"chat_suggest_{i}", on_click=_ask, args=(text,))
    messages_box = st.container()  # keeps the conversation above the input box
    with messages_box:
        for message in history:
            _render_message(message, knowledge)

    question = st.chat_input("כתבו שאלה...", key="chat_input") or st.session_state.pop("chat_pending", None)
    if question:
        user_message = {"role": "user", "content": question}
        with messages_box:
            _render_message(user_message, knowledge)
        with messages_box, st.spinner("מחפש במאגר..."):
            plain_history = [{"role": m["role"], "content": m["content"]} for m in history]
            result = answer_question(question, plain_history, knowledge)
        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "source_ids": result["source_ids"],
            "status": result["status"],
        }
        with messages_box:
            _render_message(assistant_message, knowledge)
        history.extend([user_message, assistant_message])

    if history and st.button("ניקוי השיחה", key="chat_clear"):
        st.session_state["chat_history"] = []
        st.rerun()


# Colors follow the app theme in .streamlit/config.toml (Ilai):
# primary #1F5F58, soft background #EEF4F1, text #20302D. Classes are chat-* only.
CHAT_CSS = """<style>
[data-testid="stChatMessage"] { direction: rtl; text-align: right; }
.stMarkdown ul, .stMarkdown ol { padding-right: 1.5em; padding-left: 0; }
.chat-table { width: 100%; border-collapse: separate; border-spacing: 0; margin: .25rem 0 .5rem;
  border: 1px solid #D5E3DD; border-radius: 12px; overflow: hidden; color: #20302D; }
.chat-table th { background: #EEF4F1; color: #1F5F58; font-weight: 700; text-align: right;
  padding: 10px 12px; border-bottom: 1px solid #D5E3DD; }
.chat-table td { text-align: right; padding: 9px 12px; border-bottom: 1px solid #EEF4F1; }
.chat-table tr:last-child td { border-bottom: none; }
.chat-pill { display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: .85em; white-space: nowrap; }
.chat-pill-ok { background: #DCEFE6; color: #1F5F58; }
.chat-pill-no { background: #F6E3DC; color: #8F3B26; }
.chat-pill-unknown { background: #F1F1EF; color: #6B7572; }
.chat-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: .75rem; margin-bottom: 1rem; }
.chat-card { background: #EEF4F1; border-right: 4px solid #1F5F58; border-radius: 10px; padding: .75rem 1rem; color: #20302D; }
.chat-card-note { color: #5B6B67; font-size: .85em; margin-top: .25rem; }
/* Phones: each product row becomes a card with "label: value" lines. */
@media (max-width: 640px) {
  .chat-table { border: none; border-radius: 0; }
  .chat-table thead { display: none; }
  .chat-table, .chat-table tbody, .chat-table tr, .chat-table td { display: block; width: 100%; }
  .chat-table tr { border: 1px solid #D5E3DD; border-radius: 12px; margin-bottom: .6rem;
    padding: .5rem .85rem; background: #FFFFFF; }
  .chat-table td { display: flex; justify-content: space-between; align-items: center; gap: .75rem;
    padding: 3px 0; border: none; }
  .chat-table td::before { content: attr(data-label); color: #5B6B67; font-size: .85em; flex-shrink: 0; }
  .chat-table td:first-child { font-size: 1.05em; padding-bottom: 6px; margin-bottom: 4px;
    border-bottom: 1px solid #EEF4F1; }
  .chat-table td:first-child::before { content: none; }
  .chat-table td { text-align: left; }
  .chat-table td:first-child { text-align: right; }
  .chat-table td[data-label="קטגוריה"] { display: none; }  /* the category filter above covers it */
  .chat-cards { grid-template-columns: 1fr; }
}
</style>"""
# Only for the standalone dev run; inside app.py the app shell sets RTL for every page.
STANDALONE_RTL_CSS = "<style>.stApp { direction: rtl; } .stApp p, .stApp label, .stApp input { text-align: right; }</style>"


def render_chatbot() -> None:
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    st.subheader("עוזר לעובד")
    st.caption("שאלו על מוצר, מחיר, מבצע או נוהל, או חפשו בקטלוג. התשובות מבוססות רק על המאגר המאושר.")
    knowledge, warning = _load_knowledge()  # re-read on every rerun / question
    if warning:
        st.warning(warning)
    if knowledge is None:
        return
    if knowledge.get("is_demo"):
        st.warning("🧪 נתוני דמו בלבד – לא מייצגים מאפייה אמיתית.")

    approved = filter_approved_knowledge(knowledge)
    chat_tab, catalog_tab = st.tabs(["💬 שאלו את העוזר", "📋 קטלוג ומבצעים"])
    with chat_tab:
        _render_chat(knowledge)
    with catalog_tab:
        _render_catalog(approved)


if __name__ == "__main__":
    st.set_page_config(page_title="עוזר לעובד", page_icon="🥐", layout="wide")
    st.markdown(STANDALONE_RTL_CSS, unsafe_allow_html=True)
    render_chatbot()

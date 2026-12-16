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


def _rtl_table(rows: list[dict]) -> str:
    """Small right-to-left HTML table (st.dataframe is always left-to-right)."""
    headers = list(rows[0])
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row[h]))}</td>" for h in headers) + "</tr>" for row in rows
    )
    return f'<table class="chat-rtl-table" dir="rtl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _render_catalog(approved: dict) -> None:
    query = st.text_input("חיפוש מוצר", key="chat_catalog_query", placeholder="למשל: קרואסון").strip()
    products = approved["products"]
    if query:
        products = [p for p in products if query in f"{p.get('name', '')} {p.get('category', '')}"]
    if not approved["products"]:
        st.info("אין עדיין מוצרים מאושרים במאגר.")
    elif not products:
        st.info("לא נמצאו מוצרים מתאימים לחיפוש.")
    else:
        rows = [
            {
                "מוצר": p.get("name") or "—",
                "קטגוריה": p.get("category") or "—",
                "מחיר": _fmt_price(p, approved.get("currency")),
                "זמינות": AVAILABILITY_LABELS.get(p.get("availability"), "לא ידוע"),
                "אלרגנים": ", ".join(p["allergens"]) if isinstance(p.get("allergens"), list) else "לא ידוע",
                "כשרות": p.get("kosher_status") or "לא ידוע",
            }
            for p in products
        ]
        st.markdown(_rtl_table(rows), unsafe_allow_html=True)  # all values are escaped

    if approved["promotions"]:
        st.markdown("**מבצעים פעילים**")
        for promo in approved["promotions"]:
            start, end = promo.get("valid_from"), promo.get("valid_to")
            if start or end:
                dates = f"מ-{start or 'לא ידוע'} עד {end or 'לא ידוע'}"
            else:
                dates = "אין תאריכי תוקף ידועים"
            st.markdown(f"- **{promo.get('title', '')}**: {promo.get('details', '')}  \n  תוקף: {dates}")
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


def _render_chat(knowledge: dict) -> None:
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    history = st.session_state["chat_history"]

    if not history:
        st.caption("שאלו על מוצר, מחיר, מבצע או נוהל. התשובות מבוססות רק על המאגר המאושר.")
    messages_box = st.container()  # keeps the conversation above the input box
    with messages_box:
        for message in history:
            _render_message(message, knowledge)

    question = st.chat_input("כתבו שאלה...", key="chat_input")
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


RTL_CSS = """<style>
.stApp, .stMarkdown, .stTextInput input, .stChatInput textarea { direction: rtl; text-align: right; }
.stMarkdown ul, .stMarkdown ol { padding-right: 1.5em; padding-left: 0; }
[data-testid="stChatMessage"] { direction: rtl; text-align: right; }
.chat-rtl-table { width: 100%; border-collapse: collapse; margin-bottom: 1em; }
.chat-rtl-table th, .chat-rtl-table td { text-align: right; padding: 6px 10px;
  border-bottom: 1px solid rgba(128, 128, 128, 0.3); }
.chat-rtl-table th { font-weight: 600; }
</style>"""


def render_chatbot() -> None:
    # Hebrew right-to-left layout. Streamlit CSS is page-wide; the whole app is Hebrew RTL.
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    st.header("מאגר הידע ועוזר לעובד")
    knowledge, warning = _load_knowledge()  # re-read on every rerun / question
    if warning:
        st.warning(warning)
    if knowledge is None:
        return
    if knowledge.get("is_demo"):
        st.info("נתוני דמו בלבד — לא מאפייה אמיתית.")

    approved = filter_approved_knowledge(knowledge)
    catalog_tab, chat_tab = st.tabs(["קטלוג", "צ'אט"])
    with catalog_tab:
        _render_catalog(approved)
    with chat_tab:
        _render_chat(knowledge)


if __name__ == "__main__":
    st.set_page_config(page_title="עוזר לעובד", page_icon="🥐")
    render_chatbot()

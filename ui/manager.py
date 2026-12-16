"""Manager UI: feed knowledge -> review an editable draft -> approve to save.

Owner: Or. Called by app.py as render_manager(). All session keys use the "manager_" prefix.
Standalone dev run (from the project root):  python -m streamlit run ui/manager.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import ingestion, store
from core.ingestion import IngestionError

MODE_IMAGE = "📷 תמונת תפריט"
MODE_FILE = "📄 קובץ מוצרים (CSV / JSON)"
MODE_DOC = "📋 מסמך נהלים (TXT / PDF / DOCX)"
MODE_PROMO = "💬 עדכון מבצע בטקסט חופשי"
MODE_MANUAL = "✍️ הזנה ידנית"

AVAILABILITY_HE = {"available": "זמין", "unavailable": "לא זמין", "unknown": "לא ידוע"}
UNKNOWN = "לא ידוע"

# Demo-only sample so the CSV flow can be shown without preparing a file.
DEMO_CSV = (
    "name,category,price,price_unit,availability,allergens\n"
    "קרואסון שוקולד,מאפים מתוקים,5.5,יחידה,available,\n"
    "מאפין אוכמניות,מאפים מתוקים,9,יחידה,,גלוטן; ביצים\n"
)
PROMO_PLACEHOLDER = "לדוגמה: מהיום ועד סוף השבוע – קרואסון שקדים שני ב-50% הנחה"


def render_manager() -> None:
    _inject_rtl()
    st.header("ניהול מאגר הידע")
    st.caption("מצב מנהל להדגמה בלבד – אין כאן מנגנון הרשאות.")

    try:
        knowledge = store.read_knowledge()
    except Exception as e:  # noqa: BLE001 - show a friendly error instead of a broken page
        st.error(f"לא ניתן לטעון את מאגר הידע: {e}")
        return

    if knowledge.get("is_demo"):
        st.warning("🧪 נתוני דמו בלבד – לא מייצגים מאפייה אמיתית.")

    flash = st.session_state.pop("manager_flash", None)
    if flash:
        st.success(flash)

    tab_input, tab_catalog = st.tabs(["הזנת מידע ואישור", "הקטלוג הנוכחי"])
    with tab_input:
        _render_input(knowledge)
        draft = st.session_state.get("manager_draft")
        if draft is not None:
            st.divider()
            _render_review(knowledge, draft)
    with tab_catalog:
        _render_catalog(knowledge)


# ---------------------------------------------------------------------------
# Step 1: input
# ---------------------------------------------------------------------------

def _render_input(knowledge: dict) -> None:
    mode = st.radio("מה מזינים?", [MODE_IMAGE, MODE_FILE, MODE_DOC, MODE_PROMO, MODE_MANUAL],
                    key="manager_mode", horizontal=True)
    try:
        if mode == MODE_IMAGE:
            st.caption("המערכת תחלץ מוצרים ומחירים מתמונת התפריט בעזרת מודל השפה. תבדקו לפני אישור.")
            img = st.file_uploader("תמונת תפריט", type=["png", "jpg", "jpeg", "webp"], key="manager_img")
            if st.button("חלץ טיוטה מהתמונה", key="manager_btn_img", disabled=img is None):
                with st.spinner("מחלץ נתונים מהתמונה…"):
                    _set_draft(ingestion.extract_menu_from_image(
                        img.getvalue(), img.type, knowledge, source=f"תמונת תפריט: {img.name}"))

        elif mode == MODE_FILE:
            st.caption("עמודות נתמכות: id, name, category, price, price_unit, description, "
                       "availability, allergens, kosher_status (או בעברית: שם, מחיר, קטגוריה…).")
            f = st.file_uploader("קובץ מוצרים", type=["csv", "json"], key="manager_file")
            c1, c2 = st.columns(2)
            if c1.button("טען לטיוטה", key="manager_btn_file", disabled=f is None):
                _set_draft(ingestion.parse_products_file(f.getvalue(), f.name))
            if c2.button("טען קובץ CSV לדוגמה (דמו)", key="manager_btn_demo_csv"):
                _set_draft(ingestion.parse_products_file(DEMO_CSV.encode("utf-8"), "demo-products.csv"))

        elif mode == MODE_DOC:
            st.caption("כל פסקה (מופרדת בשורה ריקה) הופכת לנוהל: השורה הראשונה היא הכותרת.")
            f = st.file_uploader("מסמך נהלים", type=["txt", "pdf", "docx"], key="manager_doc")
            pasted = st.text_area("או הדביקו טקסט נהלים", key="manager_doc_text", height=120)
            if st.button("טען לטיוטה", key="manager_btn_doc", disabled=f is None and not pasted.strip()):
                if f is not None:
                    text = ingestion.extract_document_text(f.getvalue(), f.name)
                    _set_draft(ingestion.parse_policies_text(text, f.name))
                else:
                    _set_draft(ingestion.parse_policies_text(pasted, ingestion.MANAGER_SOURCE))

        elif mode == MODE_PROMO:
            st.caption("כתבו את המבצע בשפה חופשית; מודל השפה יחלץ טיוטה מובנית לבדיקה.")
            text = st.text_area("תיאור המבצע", key="manager_promo_text", placeholder=PROMO_PLACEHOLDER)
            if st.button("חלץ טיוטה", key="manager_btn_promo", disabled=not text.strip()):
                with st.spinner("מחלץ את פרטי המבצע…"):
                    _set_draft(ingestion.extract_promotion_from_text(text, knowledge))

        else:
            if st.button("פתח טיוטה ריקה להזנה ידנית", key="manager_btn_manual"):
                _set_draft(ingestion.empty_draft("manual"))

    except IngestionError as e:
        st.error(str(e))
    except Exception as e:  # noqa: BLE001
        st.error(f"שגיאה לא צפויה בעיבוד הקלט: {e}")


def _set_draft(draft: dict) -> None:
    st.session_state["manager_draft"] = draft
    # A new version key resets the data editors so they show the new draft.
    st.session_state["manager_draft_version"] = st.session_state.get("manager_draft_version", 0) + 1


def _clear_draft() -> None:
    st.session_state.pop("manager_draft", None)
    st.session_state["manager_draft_version"] = st.session_state.get("manager_draft_version", 0) + 1


# ---------------------------------------------------------------------------
# Step 2: review, edit, approve
# ---------------------------------------------------------------------------

def _render_review(knowledge: dict, draft: dict) -> None:
    st.subheader("טיוטה לבדיקה – עדיין לא נשמרה במאגר")
    st.caption(f"מקור: {draft.get('source')} · אפשר לערוך תאים, להוסיף שורות ולמחוק שורות. "
               "תא ריק = לא ידוע / ללא שינוי.")
    for w in draft.get("warnings", []):
        st.warning(w)

    version = st.session_state.get("manager_draft_version", 0)
    rows = ingestion.draft_to_rows(draft)
    show_all = draft.get("mode") == "manual"
    edited: dict[str, list[dict]] = {"products": [], "promotions": [], "policies": []}

    if rows["products"] or show_all:
        st.markdown("**מוצרים**")
        edited["products"] = _editor(rows["products"], ingestion.PRODUCT_FIELDS,
                                     f"manager_ed_products_{version}", _product_columns())
    if rows["promotions"] or show_all:
        st.markdown("**מבצעים**")
        edited["promotions"] = _editor(rows["promotions"], ingestion.PROMOTION_FIELDS,
                                       f"manager_ed_promotions_{version}", _promotion_columns(knowledge))
    if rows["policies"] or show_all:
        st.markdown("**נהלים**")
        edited["policies"] = _editor(rows["policies"], ingestion.POLICY_FIELDS,
                                     f"manager_ed_policies_{version}", _policy_columns())

    current = ingestion.rows_to_draft(edited, draft)
    errors = ingestion.validate_draft(current, knowledge)

    if not errors:
        st.markdown("**מה ישתנה במאגר:**")
        for line in ingestion.describe_changes(knowledge, current):
            st.write(line)
    else:
        st.error("לא ניתן לאשר עדיין:\n\n" + "\n".join(f"- {e}" for e in errors))

    c1, c2 = st.columns(2)
    if c1.button("✅ אישור ועדכון המאגר", key="manager_btn_approve", type="primary", disabled=bool(errors)):
        _approve(current)
    if c2.button("🗑️ ביטול טיוטה", key="manager_btn_cancel"):
        _clear_draft()
        st.session_state["manager_flash"] = "הטיוטה בוטלה. המאגר לא השתנה."
        st.rerun()


def _approve(draft: dict) -> None:
    try:
        latest = store.read_knowledge()  # merge onto the freshest approved copy
        errors = ingestion.validate_draft(draft, latest)
        if errors:
            st.error("השמירה בוטלה:\n\n" + "\n".join(f"- {e}" for e in errors))
            return
        store.save_knowledge(ingestion.merge_draft(latest, draft))
    except Exception as e:  # noqa: BLE001
        st.error(f"השמירה נכשלה, המאגר לא השתנה: {e}")
        return
    _clear_draft()
    st.session_state["manager_flash"] = "✅ המאגר עודכן. הצ'אט והסימולציה יראו את המידע החדש."
    st.rerun()


def _editor(rows: list[dict], fields: tuple, key: str, column_config: dict) -> list[dict]:
    df = pd.DataFrame(rows, columns=list(fields))
    if "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
    if "active" in df.columns:
        df["active"] = df["active"].astype("boolean")
    edited = st.data_editor(df, key=key, num_rows="dynamic", use_container_width=True,
                            hide_index=True, column_config=column_config)
    # NaN / pd.NA -> None so normalization treats them as "unknown".
    return edited.astype(object).where(edited.notna(), None).to_dict("records")


def _product_columns() -> dict:
    return {
        "id": st.column_config.TextColumn("מזהה (ריק = חדש)"),
        "name": st.column_config.TextColumn("שם", required=True),
        "category": st.column_config.TextColumn("קטגוריה"),
        "price": st.column_config.NumberColumn("מחיר ₪", min_value=0, step=0.5),
        "price_unit": st.column_config.TextColumn("יחידה"),
        "description": st.column_config.TextColumn("תיאור"),
        "availability": st.column_config.SelectboxColumn(
            "זמינות", options=["", "available", "unavailable", "unknown"]),
        "allergens": st.column_config.TextColumn("אלרגנים (מופרד בפסיקים)"),
        "kosher_status": st.column_config.TextColumn("כשרות"),
        "source": st.column_config.TextColumn("מקור"),
    }


def _promotion_columns(knowledge: dict) -> dict:
    ids = ", ".join(f"{p['id']}={p['name']}" for p in knowledge.get("products", []))
    return {
        "id": st.column_config.TextColumn("מזהה (ריק = חדש)"),
        "title": st.column_config.TextColumn("כותרת", required=True),
        "details": st.column_config.TextColumn("תנאי המבצע", required=True),
        "product_ids": st.column_config.TextColumn("מזהי מוצרים", help=ids),
        "valid_from": st.column_config.TextColumn("מתאריך (YYYY-MM-DD)"),
        "valid_to": st.column_config.TextColumn("עד תאריך (YYYY-MM-DD)"),
        "active": st.column_config.CheckboxColumn("פעיל", default=True),
        "source": st.column_config.TextColumn("מקור"),
    }


def _policy_columns() -> dict:
    return {
        "id": st.column_config.TextColumn("מזהה (ריק = חדש)"),
        "title": st.column_config.TextColumn("כותרת", required=True),
        "text": st.column_config.TextColumn("תוכן הנוהל", required=True, width="large"),
        "source": st.column_config.TextColumn("מקור"),
    }


# ---------------------------------------------------------------------------
# Current catalog (read-only view)
# ---------------------------------------------------------------------------

def _render_catalog(knowledge: dict) -> None:
    origin = "עותק מעודכן (אחרי אישורי מנהל)" if store.is_runtime_copy_active() else "נתוני הדמו המקוריים"
    st.caption(f"{knowledge.get('business_name')} · מטבע: {knowledge.get('currency')} · מקור: {origin}")

    st.markdown(f"**מוצרים ({len(knowledge['products'])})**")
    categories = sorted({p.get("category") or UNKNOWN for p in knowledge["products"]})
    chosen = st.selectbox("סינון לפי קטגוריה", ["כל הקטגוריות", *categories], key="manager_cat_filter")
    products = [p for p in knowledge["products"]
                if chosen == "כל הקטגוריות" or (p.get("category") or UNKNOWN) == chosen]
    # Name and price first so they stay visible on narrow (phone) screens.
    st.dataframe(pd.DataFrame([{
        "שם": p["name"],
        "מחיר": UNKNOWN if p.get("price") is None else f"{p['price']} ₪",
        "יחידה": p.get("price_unit") or UNKNOWN,
        "זמינות": AVAILABILITY_HE.get(p.get("availability"), UNKNOWN),
        "אלרגנים": _allergens_text(p.get("allergens")),
        "כשרות": p.get("kosher_status") or UNKNOWN,
        "קטגוריה": p.get("category") or UNKNOWN,
        "מזהה": p["id"],
        "מקור": p.get("source"),
    } for p in products]), hide_index=True, use_container_width=True)

    st.markdown("**מבצעים**")
    names = {p["id"]: p["name"] for p in knowledge["products"]}
    st.dataframe(pd.DataFrame([{
        "כותרת": p["title"], "פעיל": "כן" if p.get("active") else "לא", "תנאים": p["details"],
        "מוצרים": ", ".join(names.get(i, i) for i in p.get("product_ids", [])) or "—",
        "תוקף": _validity_text(p), "מזהה": p["id"], "מקור": p.get("source"),
    } for p in knowledge["promotions"]]), hide_index=True, use_container_width=True)

    st.markdown("**נהלים**")
    st.dataframe(pd.DataFrame([{
        "כותרת": p["title"], "תוכן": p["text"], "מזהה": p["id"], "מקור": p.get("source"),
    } for p in knowledge["policies"]]), hide_index=True, use_container_width=True)

    with st.expander("איפוס לנתוני הדמו"):
        st.caption("מוחק את כל העדכונים שאושרו בהדגמה וחוזר לנתוני הדמו המקוריים.")
        sure = st.checkbox("אני בטוח/ה", key="manager_reset_confirm")
        if st.button("איפוס", key="manager_btn_reset", disabled=not sure):
            try:
                store.reset_to_seed()
            except Exception as e:  # noqa: BLE001
                st.error(f"האיפוס נכשל: {e}")
                return
            st.session_state["manager_flash"] = "המאגר אופס לנתוני הדמו."
            st.session_state.pop("manager_reset_confirm", None)
            st.rerun()


def _allergens_text(allergens) -> str:
    if allergens is None:
        return f"{UNKNOWN} – לא להבטיח שהמוצר בטוח"
    return ", ".join(allergens) if allergens else "רשימה ריקה"


def _validity_text(promo: dict) -> str:
    start, end = promo.get("valid_from"), promo.get("valid_to")
    if not start and not end:
        return "אין תאריכי תוקף ידועים"
    return f"{start or '?'} – {end or '?'}"


def _inject_rtl() -> None:
    st.markdown(
        "<style>.stApp, .stMarkdown, .stTextArea textarea, .stTextInput input, label, "
        ".stAlert, .stRadio, .stCaption {direction: rtl; text-align: right;}</style>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="ניהול מאגר – דמו", layout="wide")
    render_manager()

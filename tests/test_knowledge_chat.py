"""Tests for core/llm.py and core/knowledge_chat.py (owner: Leonid).

Unit tests replace the LLM with a fake; the fake is a test double only and is
never used by the app. The real smoke test runs only when OPENAI_API_KEY and
OPENAI_MODEL are set.

Run:  python -m pytest tests/test_knowledge_chat.py -v
"""

import copy
import json
import os
import re

import pytest

from core import knowledge_chat, llm
from core.knowledge_chat import answer_question

KNOWLEDGE = {
    "business_name": "מאפיית דמו",
    "currency": "ILS",
    "products": [
        {"id": "prod-001", "name": "קרואסון שוקולד", "category": "מאפים", "price": 15,
         "price_unit": "יחידה", "description": "מוצר דמו", "availability": "unknown",
         "allergens": None, "kosher_status": None, "source": "demo-menu"},
        {"id": "prod-002", "name": "לחם מחמצת", "category": "לחמים", "price": 22,
         "price_unit": "כיכר", "description": "מוצר דמו", "availability": "available",
         "allergens": ["גלוטן"], "kosher_status": "כשר פרווה (דמו)", "source": "demo-menu"},
    ],
    "promotions": [
        {"id": "promo-001", "title": "מבצע קרואסונים (נתוני דמו)", "details": "2 קרואסוני שוקולד ב-25 ש״ח",
         "product_ids": ["prod-001"], "valid_from": None, "valid_to": None, "active": True,
         "source": "demo-promotion"},
        {"id": "promo-old", "title": "מבצע שפג", "details": "לחם ב-10 ש״ח", "product_ids": ["prod-002"],
         "valid_from": "2020-01-01", "valid_to": "2020-01-31", "active": True, "source": "demo-promotion"},
        {"id": "promo-off", "title": "מבצע כבוי", "details": "לחם ב-12 ש״ח", "product_ids": ["prod-002"],
         "valid_from": None, "valid_to": None, "active": False, "source": "demo-promotion"},
    ],
    "policies": [
        {"id": "policy-001", "title": "טיפול בתלונות",
         "text": "התנצל, ברר את הבעיה ובדוק מול אחראי המשמרת את הפתרון המאושר.", "source": "demo-policy"},
    ],
    "is_demo": True,
}


def sent_knowledge(user_message: str) -> dict:
    """Extract the APPROVED_KNOWLEDGE JSON that was sent to the model."""
    match = re.search(r"APPROVED_KNOWLEDGE[^\n]*\n(.*?)\n\nRECENT_CONVERSATION", user_message, re.DOTALL)
    return json.loads(match.group(1))


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace complete_json; set fake_llm.reply to a dict or a function(system, user)."""
    calls = []

    class Fake:
        reply = None

    def fake_complete_json(system, user, *, image=None, mime_type=None):
        calls.append({"system": system, "user": user})
        return Fake.reply(system, user) if callable(Fake.reply) else Fake.reply

    monkeypatch.setattr(llm, "complete_json", fake_complete_json)
    Fake.calls = calls
    return Fake


def test_approved_promotion_question_returns_answer_and_source(fake_llm):
    fake_llm.reply = {"answer": "יש מבצע: 2 קרואסוני שוקולד ב-25 ש״ח.", "source_ids": ["promo-001"], "status": "answered"}
    result = answer_question("יש מבצע על קרואסונים?", [], KNOWLEDGE)
    assert result["status"] == "answered"
    assert result["source_ids"] == ["promo-001"]
    assert "25" in result["answer"]
    assert result["answer"] == "יש מבצע: 2 קרואסוני שוקולד ב-25 ש״ח."  # no extra notes on a plain answer


def test_inactive_and_expired_promotions_are_not_sent_to_model(fake_llm):
    fake_llm.reply = {"answer": "x", "source_ids": [], "status": "insufficient_info"}
    answer_question("מה המבצעים?", [], KNOWLEDGE)
    sent_ids = [p["id"] for p in sent_knowledge(fake_llm.calls[0]["user"])["promotions"]]
    assert sent_ids == ["promo-001"]


def test_knowledge_update_is_reflected_in_next_question(fake_llm):
    def reply_from_data(system, user):
        promos = sent_knowledge(user)["promotions"]
        return {"answer": promos[-1]["details"], "source_ids": [promos[-1]["id"]], "status": "answered"}

    fake_llm.reply = reply_from_data
    first = answer_question("מה המבצע?", [], KNOWLEDGE)

    updated = copy.deepcopy(KNOWLEDGE)
    updated["promotions"].append(
        {"id": "promo-new", "title": "מבצע לחם", "details": "לחם מחמצת ב-18 ש״ח", "product_ids": ["prod-002"],
         "valid_from": None, "valid_to": "2099-12-31", "active": True, "source": "manager-update"})
    second = answer_question("מה המבצע?", [], updated)

    assert first["source_ids"] == ["promo-001"]
    assert second["source_ids"] == ["promo-new"]
    assert "18" in second["answer"]


def test_unknown_allergen_returns_insufficient_info_even_if_model_claims_safe(fake_llm):
    fake_llm.reply = {"answer": "הקרואסון ללא אגוזים.", "source_ids": ["prod-001"], "status": "answered"}
    result = answer_question("יש אגוזים בקרואסון שוקולד?", [], KNOWLEDGE)
    assert result["status"] == "insufficient_info"
    assert "ללא אגוזים" not in result["answer"]
    assert "מנהל" in result["answer"]


def test_verified_allergen_answer_keeps_safety_note(fake_llm):
    fake_llm.reply = {"answer": "לחם מחמצת מכיל גלוטן.", "source_ids": ["prod-002"], "status": "answered"}
    result = answer_question("יש גלוטן בלחם מחמצת?", [], KNOWLEDGE)
    assert result["status"] == "answered"
    assert knowledge_chat.NOTE_ALLERGENS in result["answer"]


def test_nonexistent_source_id_is_not_returned(fake_llm):
    fake_llm.reply = {"answer": "קרואסון שוקולד עולה 15 ש״ח.", "source_ids": ["prod-001", "prod-999"], "status": "answered"}
    result = answer_question("כמה עולה קרואסון שוקולד?", [], KNOWLEDGE)
    assert result["source_ids"] == ["prod-001"]


def test_answer_with_only_fake_sources_is_rejected(fake_llm):
    fake_llm.reply = {"answer": "עוגת גבינה עולה 40 ש״ח.", "source_ids": ["prod-999"], "status": "answered"}
    result = answer_question("כמה עולה עוגת גבינה?", [], KNOWLEDGE)
    assert result["status"] == "insufficient_info"
    assert result["source_ids"] == []


def test_invented_price_is_rejected(fake_llm):
    fake_llm.reply = {"answer": "קרואסון שוקולד עולה 12 ש״ח.", "source_ids": ["prod-001"], "status": "answered"}
    result = answer_question("כמה עולה קרואסון שוקולד?", [], KNOWLEDGE)
    assert result["status"] == "insufficient_info"
    assert "12" not in result["answer"]


def test_unknown_kosher_status_is_not_answered(fake_llm):
    fake_llm.reply = {"answer": "כן, כשר חלבי.", "source_ids": ["prod-001"], "status": "answered"}
    result = answer_question("הקרואסון כשר?", [], KNOWLEDGE)
    assert result["status"] == "insufficient_info"


def test_training_question_is_not_treated_as_kosher(fake_llm):
    fake_llm.reply = {"answer": "התנצל וברר את הבעיה.", "source_ids": ["policy-001"], "status": "answered"}
    result = answer_question("מה עושים בתלונה לפי ההכשרה?", [], KNOWLEDGE)
    assert result["status"] == "answered"


def test_no_api_key_raises_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "_load_dotenv_once", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "some-model")
    with pytest.raises(llm.LLMUnavailableError, match="OPENAI_API_KEY"):
        llm.complete_json("system", "user")


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.setattr(llm, "_load_dotenv_once", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_no_api_key_unknown_question_gives_error_not_a_fake_answer(no_api_key):
    result = answer_question("כמה עולה פיצה?", [], KNOWLEDGE)
    assert result["status"] == "error"
    assert result["source_ids"] == []
    assert "OPENAI_API_KEY" in result["answer"]


def test_no_api_key_uses_labeled_direct_search(no_api_key):
    result = answer_question("כמה עולה קרואסון שוקולד?", [], KNOWLEDGE)
    assert result["answer"].startswith(knowledge_chat.DIRECT_LABEL)  # never shown as live AI
    assert result["status"] == "answered"
    assert "15" in result["answer"]
    assert result["source_ids"] == ["prod-001", "promo-001"]


def test_direct_search_unknown_allergens_is_insufficient(no_api_key):
    result = answer_question("יש אגוזים בקרואסון שוקולד?", [], KNOWLEDGE)
    assert result["status"] == "insufficient_info"
    assert "מנהל" in result["answer"]
    assert "ללא" not in result["answer"]


def test_direct_search_known_allergens_keeps_safety_note(no_api_key):
    result = answer_question("יש גלוטן בלחם מחמצת?", [], KNOWLEDGE)
    assert result["status"] == "answered"
    assert "גלוטן" in result["answer"]
    assert knowledge_chat.NOTE_ALLERGENS in result["answer"]


def test_direct_search_lists_only_active_promotions(no_api_key):
    result = answer_question("מה המבצעים?", [], KNOWLEDGE)
    assert result["source_ids"] == ["promo-001"]  # expired and inactive ones are hidden
    assert "10" not in result["answer"] and "12 ש" not in result["answer"]


def test_direct_search_finds_policy(no_api_key):
    result = answer_question("מה עושים כשלקוח מגיש תלונה?", [], KNOWLEDGE)
    assert result["source_ids"] == ["policy-001"]


def test_direct_search_unknown_kosher_is_insufficient(no_api_key):
    result = answer_question("הקרואסון שוקולד כשר?", [], KNOWLEDGE)
    assert result["status"] == "insufficient_info"


def test_direct_search_works_on_real_seed(no_api_key):
    """Whatever Or's seed holds: a product named in the question is found, with its real price."""
    from core.store import read_knowledge
    knowledge = read_knowledge()
    product = next(p for p in knowledge["products"] if p.get("price") is not None)
    result = answer_question(f"כמה עולה {product['name']}?", [], knowledge)
    assert result["answer"].startswith(knowledge_chat.DIRECT_LABEL)
    assert product["id"] in result["source_ids"]
    assert str(product["price"]) in result["answer"]
    valid = {i["id"] for key in ("products", "promotions", "policies") for i in knowledge[key]}
    assert set(result["source_ids"]) <= valid


def test_shared_promotion_is_listed_once(no_api_key):
    knowledge = copy.deepcopy(KNOWLEDGE)
    knowledge["products"].append(dict(knowledge["products"][0], id="prod-003", name="קרואסון שוקולד גדול"))
    knowledge["promotions"][0]["product_ids"] = ["prod-001", "prod-003"]
    result = answer_question("כמה עולה קרואסון שוקולד?", [], knowledge)
    assert result["answer"].count("מבצע פעיל") == 1
    assert result["source_ids"].count("promo-001") == 1


def test_situation_question_prefers_policy_over_promotions(no_api_key):
    knowledge = copy.deepcopy(KNOWLEDGE)
    knowledge["policies"].append({"id": "policy-002", "title": "טיפול בפער במחיר או במבצע",
                                  "text": "בודקים מול המאגר ומערבים את אחראי המשמרת.", "source": "demo-policy"})
    result = answer_question("לקוח אומר שהמחיר בקופה שונה מהמבצע", [], knowledge)
    assert result["source_ids"] == ["policy-002"]


def test_date_in_another_format_is_not_read_as_a_price():
    assert knowledge_chat._numbers("בתוקף עד 31.12.2026") == {"31", "12", "2026"}
    assert knowledge_chat._numbers("עד 31/12/2026") == knowledge_chat._numbers('"valid_to": "2026-12-31"')
    assert knowledge_chat._numbers("2 ב-25.5 ש״ח") == {"2", "25.5"}


def test_parse_json_handles_fences_and_rejects_non_objects():
    assert llm._parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(llm.LLMUnavailableError):
        llm._parse_json_object("[1, 2]")
    with pytest.raises(llm.LLMUnavailableError):
        llm._parse_json_object("not json")


@pytest.mark.skipif(
    not (os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_MODEL")),
    reason="real API smoke test: set OPENAI_API_KEY and OPENAI_MODEL to run",
)
def test_real_api_smoke():
    result = answer_question("כמה עולה קרואסון שוקולד?", [], KNOWLEDGE)
    assert result["status"] in ("answered", "insufficient_info")
    assert set(result["source_ids"]) <= {"prod-001", "prod-002", "promo-001", "policy-001"}



def test_model_gets_no_source_field_and_policy_line_is_kept(fake_llm):
    knowledge = copy.deepcopy(KNOWLEDGE)
    knowledge["products"][0]["source"] = "נתוני בדיקה סינתטיים בלבד"
    fake_llm.reply = {
        "answer": "יש מבצע: 2 קרואסוני שוקולד ב-25 ש״ח.\n\n"
                  f"{knowledge_chat.POLICY_PREFIX} {knowledge['policies'][0]['title']}: פועלים לפי הנוהל.",
        "source_ids": ["promo-001", knowledge["policies"][0]["id"]], "status": "answered"}
    result = answer_question("יש מבצע על קרואסונים?", [], knowledge)
    sent = fake_llm.calls[-1]["user"]
    assert "סינתטיים" not in sent and '"source"' not in sent
    assert knowledge["products"][0]["name"] in sent
    assert knowledge_chat.POLICY_PREFIX in knowledge_chat.SYSTEM_PROMPT
    assert result["status"] == "answered"
    assert result["answer"].split("\n")[0] == "יש מבצע: 2 קרואסוני שוקולד ב-25 ש״ח."
    assert knowledge_chat.POLICY_PREFIX in result["answer"]


def test_allergen_note_is_skipped_when_the_allergen_policy_is_cited(monkeypatch):
    knowledge = copy.deepcopy(KNOWLEDGE)
    knowledge["products"][0]["allergens"] = ["גלוטן"]
    knowledge["policies"].append({"id": "policy-003", "title": "בירור אלרגנים ומידע שאינו ודאי", "text": "בודקים באריזה."})
    reply = {"answer": "במאגר רשום גלוטן.", "source_ids": ["prod-001"], "status": "answered"}
    monkeypatch.setattr(llm, "complete_json", lambda system, user, **kw: dict(reply))
    assert knowledge_chat.NOTE_ALLERGENS in answer_question("יש גלוטן?", [], knowledge)["answer"]
    reply["source_ids"] = ["prod-001", "policy-003"]
    reply["answer"] += f"\n\n{knowledge_chat.POLICY_PREFIX} בירור אלרגנים: בודקים באריזה."
    result = answer_question("יש גלוטן?", [], knowledge)
    assert result["status"] == "answered"
    assert knowledge_chat.NOTE_ALLERGENS not in result["answer"]

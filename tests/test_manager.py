"""Tests for the knowledge store and ingestion (Or). Run: python -m pytest tests/test_manager.py

core.llm is mocked here only (via sys.modules), never in the app itself.
"""

import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from core import ingestion, store
from core.ingestion import IngestionError

SEED = Path(__file__).resolve().parent.parent / "data" / "knowledge.json"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Point the store at a tmp copy of the seed so tests never touch real data files."""
    seed = tmp_path / "knowledge.json"
    shutil.copy(SEED, seed)
    monkeypatch.setattr(store, "SEED_PATH", seed)
    monkeypatch.setattr(store, "RUNTIME_PATH", tmp_path / "knowledge.runtime.json")
    return tmp_path


def _fake_llm(monkeypatch, complete_json):
    """Install a mock core.llm module exposing the agreed contract."""
    module = types.ModuleType("core.llm")

    class LLMUnavailableError(Exception):
        pass

    module.LLMUnavailableError = LLMUnavailableError
    module.complete_json = lambda system, user, **kw: complete_json(module, system, user, **kw)
    monkeypatch.setitem(sys.modules, "core.llm", module)
    import core
    monkeypatch.setattr(core, "llm", module, raising=False)
    return module


def _approve(draft):
    """What the UI's approve button does."""
    knowledge = store.read_knowledge()
    assert ingestion.validate_draft(draft, knowledge) == []
    store.save_knowledge(ingestion.merge_draft(knowledge, draft))


# (a) read_knowledge returns a valid fixture --------------------------------

def test_read_knowledge_returns_valid_seed():
    k = store.read_knowledge()
    assert store.validate_knowledge(k) == []
    assert k["is_demo"] is True
    assert {"business_name", "currency", "products", "promotions", "policies"} <= k.keys()
    assert any(p["id"] == "prod-001" for p in k["products"])


def test_read_knowledge_returns_fresh_copy():
    k = store.read_knowledge()
    k["products"].clear()
    assert store.read_knowledge()["products"]


# (b) a draft promotion does not change the store ---------------------------

def test_promotion_draft_does_not_change_store(monkeypatch):
    before = store.read_knowledge()
    _fake_llm(monkeypatch, lambda m, s, u, **kw: {"promotions": [{
        "title": "שני ב-50%", "details": "קרואסון חמאה שני ב-50% הנחה",
        "product_ids": ["prod-002"], "valid_from": None, "valid_to": None, "active": True}]})

    draft = ingestion.extract_promotion_from_text("קרואסון חמאה שני ב-50%", before)
    assert len(draft["promotions"]) == 1
    merged = ingestion.merge_draft(before, draft)  # preview only
    assert len(merged["promotions"]) == len(before["promotions"]) + 1
    assert store.read_knowledge() == before
    assert not store.is_runtime_copy_active()


# (c) after approval the promotion is saved and re-read ---------------------

def test_approved_promotion_is_saved_and_reread(monkeypatch):
    before = store.read_knowledge()
    _fake_llm(monkeypatch, lambda m, s, u, **kw: {"promotions": [{
        "title": "שני ב-50%", "details": "מוצר שני ב-50% הנחה",
        "product_ids": ["prod-002", "prod-999"], "active": True}]})
    draft = ingestion.extract_promotion_from_text("מוצר שני ב-50%", before)
    assert any("prod-999" in w for w in draft["warnings"])  # invented id dropped
    _approve(draft)

    k = store.read_knowledge()
    promo = next(p for p in k["promotions"] if p["title"] == "שני ב-50%")
    assert promo["product_ids"] == ["prod-002"]
    assert promo["source"] == ingestion.MANAGER_SOURCE
    assert promo["id"] not in {p["id"] for p in before["promotions"]}
    assert k["products"] == before["products"]  # catalog untouched by a promotion


def test_csv_updates_price_by_id_without_duplicates():
    before = store.read_knowledge()
    first, second = before["products"][0], before["products"][1]
    csv_bytes = (f"id,name,price\n{first['id']},{first['name']},999\n"
                 f",{second['name']},777\n"  # no id -> matched by name
                 ",מאפין אוכמניות,14\n").encode("utf-8")
    _approve(ingestion.parse_products_file(csv_bytes, "prices.csv"))
    k = store.read_knowledge()
    assert len(k["products"]) == len(before["products"]) + 1
    by_id = {p["id"]: p for p in k["products"]}
    assert by_id[first["id"]]["price"] == 999 and by_id[first["id"]]["source"] == "prices.csv"
    assert by_id[second["id"]]["price"] == 777
    muffin = next(p for p in k["products"] if p["name"] == "מאפין אוכמניות")
    assert muffin["id"] not in {p["id"] for p in before["products"]}
    assert muffin["availability"] == "unknown"
    assert muffin["allergens"] is None  # missing stays unknown, not "none"


def test_policies_document_is_split_and_saved():
    text = "החזרות\nמוצר פגום מוחלף מול אחראי משמרת.\n\nניקיון: מנקים את הוויטרינה בסוף משמרת."
    draft = ingestion.parse_policies_text(text, "procedures.txt")
    assert [p["title"] for p in draft["policies"]] == ["החזרות", "ניקיון"]
    before = len(store.read_knowledge()["policies"])
    _approve(draft)
    assert len(store.read_knowledge()["policies"]) == before + 2


# (d) invalid input never overwrites data -----------------------------------

def test_invalid_knowledge_is_rejected_and_store_unchanged():
    before = store.read_knowledge()
    bad = store.read_knowledge()
    bad["products"].append(dict(bad["products"][0]))  # duplicate id
    bad["products"][1]["price"] = "free"
    bad["promotions"][0]["product_ids"] = ["prod-404"]
    with pytest.raises(store.KnowledgeValidationError) as exc:
        store.save_knowledge(bad)
    assert len(exc.value.errors) >= 3
    assert store.read_knowledge() == before
    assert not store.is_runtime_copy_active()


def test_bad_files_raise_and_do_not_touch_store():
    before = store.read_knowledge()
    with pytest.raises(IngestionError):
        ingestion.parse_products_file(b"{not json", "x.json")
    with pytest.raises(IngestionError):
        ingestion.parse_products_file("price\n5\n".encode(), "x.csv")  # no name column
    with pytest.raises(IngestionError):
        ingestion.parse_products_file(b"a", "x.exe")
    assert store.read_knowledge() == before


def test_incomplete_draft_cannot_be_approved():
    k = store.read_knowledge()
    draft = ingestion.empty_draft()
    draft["promotions"].append({"id": None, "title": "מבצע", "details": None, "product_ids": [],
                                "valid_from": None, "valid_to": None, "active": True, "source": "x"})
    assert ingestion.validate_draft(draft, k)
    assert ingestion.validate_draft(ingestion.empty_draft(), k)
    draft["promotions"][0].update(details="ok", valid_from="31/12/2026")
    assert any("valid_from" in e for e in ingestion.validate_draft(draft, k))


def test_corrupt_runtime_file_falls_back_to_seed(isolated_store):
    (isolated_store / "knowledge.runtime.json").write_text("{broken", encoding="utf-8")
    assert store.read_knowledge()["business_name"] == "מאפיית דמו"


def test_invalid_price_in_csv_becomes_unknown_with_warning():
    draft = ingestion.parse_products_file("name,price\nבייגל,abc\n".encode(), "p.csv")
    assert draft["products"][0]["price"] is None
    assert draft["warnings"]


# (e) no LLM key -> clear message, no invented data -------------------------

def test_llm_unavailable_gives_clear_error_and_no_data(monkeypatch):
    def unavailable(module, system, user, **kw):
        raise module.LLMUnavailableError("OPENAI_API_KEY is not set")

    _fake_llm(monkeypatch, unavailable)
    before = store.read_knowledge()
    with pytest.raises(IngestionError) as exc:
        ingestion.extract_promotion_from_text("מבצע כלשהו", before)
    assert "לא זמין" in str(exc.value) and "לא נוצרו נתונים" in str(exc.value)
    with pytest.raises(IngestionError):
        ingestion.extract_menu_from_image(b"\x89PNG", "image/png", before)
    assert store.read_knowledge() == before


def test_missing_llm_module_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "core.llm", None)  # import fails
    with pytest.raises(IngestionError) as exc:
        ingestion.extract_promotion_from_text("מבצע", store.read_knowledge())
    assert "לא זמין" in str(exc.value)


def test_image_extraction_ignores_availability_and_ids(monkeypatch):
    _fake_llm(monkeypatch, lambda m, s, u, **kw: {"products": [
        {"id": "prod-001", "name": "בייגל", "price": "9", "availability": "available"}]})
    draft = ingestion.extract_menu_from_image(b"img", "image/png", store.read_knowledge())
    p = draft["products"][0]
    assert p["id"] is None and p["availability"] is None and p["price"] == 9


def test_rows_roundtrip_keeps_lists():
    draft = ingestion.parse_products_file("name,allergens\nבייגל,גלוטן; שומשום\n".encode(), "p.csv")
    rebuilt = ingestion.rows_to_draft(ingestion.draft_to_rows(draft), draft)
    assert rebuilt["products"][0]["allergens"] == ["גלוטן", "שומשום"]
    assert json.dumps(rebuilt, ensure_ascii=False)

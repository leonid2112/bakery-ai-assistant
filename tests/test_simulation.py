"""Tests for core/simulation.py (Anita). Uses a mocked LLM wrapper only.

Run:  python -m pytest tests/test_simulation.py -q
"""

import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core import simulation as sim  # noqa: E402

# Demo fixture only (matches the shared data contract) - not real bakery data.
KNOWLEDGE = {
    "business_name": "מאפיית דמו",
    "currency": "ILS",
    "products": [
        {"id": "prod-001", "name": "קרואסון שוקולד", "category": "מאפים", "price": 15,
         "price_unit": "יחידה", "description": "מוצר דמו", "availability": "unknown",
         "allergens": None, "kosher_status": None, "source": "demo-menu"},
    ],
    "promotions": [
        {"id": "promo-001", "title": "מבצע קרואסונים (נתוני דמו)",
         "details": "2 קרואסוני שוקולד ב-25 ש״ח", "product_ids": ["prod-001"],
         "valid_from": None, "valid_to": None, "active": True, "source": "demo-promotion"},
        {"id": "promo-002", "title": "מבצע ישן (דמו)", "details": "לא בתוקף",
         "product_ids": ["prod-001"], "valid_from": None, "valid_to": None,
         "active": False, "source": "demo-promotion"},
    ],
    "policies": [
        {"id": "policy-001", "title": "טיפול בתלונות",
         "text": "התנצל, ברר את הבעיה ובדוק מול אחראי המשמרת את הפתרון המאושר.",
         "source": "demo-policy"},
    ],
    "is_demo": True,
}


class FakeLLM:
    """Mock of core.llm.complete_json. Returns queued responses, records calls."""

    def __init__(self, responses=None, default=None):
        self.responses = list(responses or [])
        self.default = default or {"customer_message": "תודה, להתראות.", "end_conversation": False}
        self.calls = []

    def __call__(self, system, user):
        self.calls.append({"system": system, "user": user})
        return copy.deepcopy(self.responses.pop(0) if self.responses else self.default)


@pytest.fixture
def fake(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(sim, "_complete_json", llm)
    return llm


def _start(fake, scenario="recommendation", weaknesses=None):
    fake.responses.append({"customer_message": "שלום, אני מחפש משהו לארוחת בוקר עד 50 ש״ח."})
    return sim.start_simulation(scenario, KNOWLEDGE, weaknesses)


# --- start ---------------------------------------------------------------

def test_start_returns_contract_state_with_customer_message(fake):
    state = _start(fake)
    assert set(state) == {"scenario_id", "messages", "turn_count", "finished"}
    assert state["scenario_id"] == "recommendation"
    assert state["messages"] == [{"role": "customer",
                                  "content": "שלום, אני מחפש משהו לארוחת בוקר עד 50 ש״ח."}]
    assert state["turn_count"] == 0 and state["finished"] is False


@pytest.mark.parametrize("scenario", sim.SCENARIO_IDS)
def test_all_three_scenarios_start(fake, scenario):
    assert _start(fake, scenario)["scenario_id"] == scenario


def test_unknown_scenario_rejected_without_llm_call(fake):
    with pytest.raises(sim.SimulationError):
        sim.start_simulation("haggling", KNOWLEDGE)
    assert fake.calls == []


def test_weaknesses_focus_goes_into_prompt(fake):
    _start(fake, weaknesses=["sales", "not_a_metric"])
    system = fake.calls[0]["system"]
    assert "Training focus" in system and "additional product" in system


def test_only_active_promotions_sent_to_model(fake):
    _start(fake, "promotion")
    assert "promo-001" in fake.calls[0]["user"]
    assert "promo-002" not in fake.calls[0]["user"]


def test_bad_model_output_raises_clear_error(fake):
    fake.responses.append({"something_else": 1})
    with pytest.raises(sim.SimulationError):
        sim.start_simulation("complaint", KNOWLEDGE)


def test_llm_unavailable_propagates_for_ui_retry(monkeypatch):
    class LLMUnavailableError(Exception):
        pass

    def boom(system, user):
        raise LLMUnavailableError("no key")

    monkeypatch.setattr(sim, "_complete_json", boom)
    with pytest.raises(LLMUnavailableError):
        sim.start_simulation("complaint", KNOWLEDGE)


# --- advance -------------------------------------------------------------

def test_advance_does_not_mutate_and_keeps_role_order(fake):
    state = _start(fake)
    before = copy.deepcopy(state)
    fake.responses.append({"customer_message": "ומה יש במבצע?", "end_conversation": False})
    new = sim.advance_simulation(state, "  בוקר טוב! לכמה אנשים?  ", KNOWLEDGE)
    assert state == before  # old state untouched
    assert [m["role"] for m in new["messages"]] == ["customer", "employee", "customer"]
    assert new["messages"][1]["content"] == "בוקר טוב! לכמה אנשים?"
    assert new["turn_count"] == 1 and new["finished"] is False
    assert "Employee: בוקר טוב! לכמה אנשים?" in fake.calls[-1]["user"]


def test_finishes_after_five_employee_messages(fake):
    state = _start(fake)
    for i in range(sim.MAX_EMPLOYEE_TURNS):
        assert state["finished"] is False
        state = sim.advance_simulation(state, f"תשובה {i + 1}", KNOWLEDGE)
    assert state["turn_count"] == 5 and state["finished"] is True
    assert len(state["messages"]) == 11
    roles = [m["role"] for m in state["messages"]]
    assert roles == ["customer", "employee"] * 5 + ["customer"]
    assert "LAST reply" in fake.calls[-1]["system"]


def test_no_turns_added_after_finish(fake):
    state = _start(fake)
    fake.responses.append({"customer_message": "מעולה, תודה!", "end_conversation": True})
    state = sim.advance_simulation(state, "הנה ההמלצה שלי", KNOWLEDGE)
    assert state["finished"] is True and state["turn_count"] == 1
    n_calls = len(fake.calls)
    again = sim.advance_simulation(state, "עוד משהו?", KNOWLEDGE)
    assert again == state and again is not state
    assert len(fake.calls) == n_calls


def test_empty_employee_message_rejected(fake):
    state = _start(fake)
    with pytest.raises(sim.SimulationError):
        sim.advance_simulation(state, "   ", KNOWLEDGE)


def test_invalid_state_rejected(fake):
    with pytest.raises(sim.SimulationError):
        sim.advance_simulation({"scenario_id": "complaint"}, "שלום", KNOWLEDGE)


def test_customer_prompt_forbids_inventing_business_facts(fake):
    _start(fake)
    assert "Never state them as facts" in fake.calls[0]["system"]


# --- evaluate ------------------------------------------------------------

GOOD_EVAL = {
    "scores": {"product_knowledge": 85, "customer_service": 90, "sales": 55, "problem_solving": 75},
    "strengths": ["שאל לכמה אנשים מיועדת הארוחה"],
    "improvements": ["לא הוצע מוצר משלים"],
    "summary": "שיחה נעימה ומדויקת.",
    "weaknesses": ["customer_service"],      # model must not control these
    "recommended_scenario": "complaint",
    "extra_field": "should be dropped",
}


def _finished_state(fake):
    state = _start(fake)
    fake.responses.append({"customer_message": "תודה!", "end_conversation": True})
    return sim.advance_simulation(state, "אני ממליץ על קרואסון שוקולד ב-15 ש״ח", KNOWLEDGE)


def test_evaluate_output_matches_schema(fake):
    state = _finished_state(fake)
    fake.responses.append(GOOD_EVAL)
    ev = sim.evaluate_simulation(state, KNOWLEDGE)
    assert set(ev) == {"scores", "strengths", "improvements", "weaknesses",
                       "recommended_scenario", "summary"}
    assert set(ev["scores"]) == set(sim.METRICS)
    assert all(isinstance(v, int) and 0 <= v <= 100 for v in ev["scores"].values())
    assert set(ev["weaknesses"]) <= set(sim.METRICS)
    assert ev["recommended_scenario"] in sim.SCENARIO_IDS
    assert all(isinstance(s, str) for s in ev["strengths"] + ev["improvements"])
    assert sim.PRACTICE_DISCLAIMER in ev["summary"]


def test_example_from_spec_recommends_sales_practice(fake):
    # Mirrors the example card: 85/90/55/75 -> weak in sales -> recommendation.
    state = _finished_state(fake)
    fake.responses.append(GOOD_EVAL)
    ev = sim.evaluate_simulation(state, KNOWLEDGE)
    assert ev["weaknesses"] == ["sales"]
    assert ev["recommended_scenario"] == "recommendation"
    assert ev["improvements"][0].startswith("נקודה לשיפור – יכולת מכירה")


@pytest.mark.parametrize("weak,expected", [
    ("sales", "recommendation"),
    ("product_knowledge", "promotion"),
    ("customer_service", "complaint"),
    ("problem_solving", "complaint"),
])
def test_recommendation_matches_weakest_metric(fake, weak, expected):
    state = _finished_state(fake)
    scores = {m: 90 for m in sim.METRICS}
    scores[weak] = 40
    fake.responses.append({"scores": scores, "strengths": [], "improvements": [], "summary": ""})
    ev = sim.evaluate_simulation(state, KNOWLEDGE)
    assert ev["weaknesses"][0] == weak
    assert ev["recommended_scenario"] == expected


def test_scores_are_clamped_and_rounded(fake):
    state = _finished_state(fake)
    fake.responses.append({"scores": {"product_knowledge": 140, "customer_service": -5,
                                      "sales": 72.6, "problem_solving": 50}})
    ev = sim.evaluate_simulation(state, KNOWLEDGE)
    assert ev["scores"] == {"product_knowledge": 100, "customer_service": 0,
                            "sales": 73, "problem_solving": 50}


def test_missing_score_is_an_error_not_a_made_up_number(fake):
    state = _finished_state(fake)
    fake.responses.append({"scores": {"product_knowledge": 80}})
    with pytest.raises(sim.SimulationError):
        sim.evaluate_simulation(state, KNOWLEDGE)


def test_empty_conversation_is_not_scored(fake):
    state = _start(fake)
    n_calls = len(fake.calls)
    with pytest.raises(sim.InsufficientConversationError):
        sim.evaluate_simulation(state, KNOWLEDGE)
    assert len(fake.calls) == n_calls  # no silent scoring via the model


def test_evaluator_gets_knowledge_and_anti_guessing_criteria(fake):
    state = _finished_state(fake)
    fake.responses.append(GOOD_EVAL)
    sim.evaluate_simulation(state, KNOWLEDGE)
    call = fake.calls[-1]
    assert "inventing a price" in call["system"]
    assert '"allergens": null' in call["user"]
    assert "Employee: אני ממליץ על קרואסון שוקולד" in call["user"]


def test_example_state_is_json_serializable(fake):
    # The UI keeps state in st.session_state; it must stay plain JSON.
    json.dumps(_finished_state(fake), ensure_ascii=False)

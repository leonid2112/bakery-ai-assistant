"""DEV ONLY canned backend, also used by the automated tests. Not AI.
The app uses it only when HIT_DEV_MOCK=1 and the real module is missing."""
import copy

KNOWLEDGE = {
    "business_name": "מאפיית דמו", "currency": "ILS", "is_demo": True,
    "products": [{
        "id": "prod-001", "name": "קרואסון שוקולד", "category": "מאפים", "price": 15,
        "price_unit": "יחידה", "description": "מוצר דמו", "availability": "unknown",
        "allergens": None, "kosher_status": None, "source": "demo-menu"}],
    "promotions": [{
        "id": "promo-001", "title": "מבצע קרואסונים (נתוני דמו)",
        "details": "2 קרואסוני שוקולד ב-25 ש״ח", "product_ids": ["prod-001"],
        "valid_from": None, "valid_to": None, "active": True, "source": "demo-promotion"}],
    "policies": [{
        "id": "policy-001", "title": "טיפול בתלונות",
        "text": "התנצל, ברר את הבעיה ובדוק מול אחראי המשמרת את הפתרון המאושר.",
        "source": "demo-policy"}],
}
OPENERS = {
    "recommendation": "היי, אני מחפש משהו מתוק לקפה. על מה את/ה ממליץ/ה?",
    "complaint": "שלום, קניתי פה קרואסון הבוקר והוא היה יבש. אני די מאוכזב.",
    "promotion": "ראיתי שיש מבצע על קרואסונים. מה הוא כולל?",
}


def read_knowledge():
    return copy.deepcopy(KNOWLEDGE)


def start_simulation(scenario_id, knowledge, weaknesses=None):
    return {"scenario_id": scenario_id, "turn_count": 0, "finished": False,
            "messages": [{"role": "customer", "content": OPENERS[scenario_id]}]}


def advance_simulation(state, employee_message, knowledge):
    new = copy.deepcopy(state)
    new["turn_count"] += 1
    new["finished"] = new["turn_count"] >= 5
    new["messages"] += [
        {"role": "employee", "content": employee_message},
        {"role": "customer", "content": f"[תגובת בדיקה {new['turn_count']}] הבנתי, ומה עוד?"}]
    return new


def evaluate_simulation(state, knowledge):
    return {"scores": {"product_knowledge": 70, "customer_service": 80,
                       "sales": 55, "problem_solving": 65},
            "strengths": ["דוגמה קבועה לחוזקה"], "improvements": ["דוגמה קבועה לשיפור"],
            "weaknesses": ["sales"], "recommended_scenario": "promotion",
            "summary": "משוב בדיקה קבוע מראש, לא ניתוח של השיחה."}

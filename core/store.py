"""Knowledge store: read/validate/save the shared bakery knowledge dict.

Owner: Or.

- data/knowledge.json            -> demo seed, tracked in Git, never written at runtime.
- data/knowledge.runtime.json    -> runtime copy written after manager approval (add to .gitignore).

read_knowledge() always re-reads from disk, so other components see approved
updates immediately. save_knowledge() validates first and writes atomically
(temp file + os.replace), so a failed or partial write never corrupts the store.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Module-level so tests can monkeypatch them to a tmp dir.
SEED_PATH: Path = _DATA_DIR / "knowledge.json"
RUNTIME_PATH: Path = _DATA_DIR / "knowledge.runtime.json"

AVAILABILITY_VALUES = ("available", "unavailable", "unknown")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class KnowledgeValidationError(ValueError):
    """Raised when a knowledge dict does not match the shared data contract."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


# ---------------------------------------------------------------------------
# Public contract
# ---------------------------------------------------------------------------

def read_knowledge() -> dict:
    """Return the current approved knowledge (runtime copy if valid, else seed).

    Always reads from disk and returns a fresh dict, so callers may mutate it freely.
    """
    if Path(RUNTIME_PATH).exists():
        try:
            data = _load_json(RUNTIME_PATH)
            if not validate_knowledge(data):
                return data
        except (OSError, json.JSONDecodeError):
            pass  # corrupt runtime file -> fall back to the seed
    data = _load_json(SEED_PATH)
    errors = validate_knowledge(data)
    if errors:
        raise KnowledgeValidationError(errors)
    return data


def save_knowledge(knowledge: dict) -> None:
    """Validate and atomically persist approved knowledge. Call only after manager approval."""
    errors = validate_knowledge(knowledge)
    if errors:
        raise KnowledgeValidationError(errors)

    target = Path(RUNTIME_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".knowledge-", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


# ---------------------------------------------------------------------------
# Helpers (safe for other modules to use, but not part of the shared contract)
# ---------------------------------------------------------------------------

def reset_to_seed() -> None:
    """Drop the runtime copy so the demo seed is served again."""
    if Path(RUNTIME_PATH).exists():
        os.remove(RUNTIME_PATH)


def is_runtime_copy_active() -> bool:
    return Path(RUNTIME_PATH).exists()


def validate_knowledge(knowledge: dict) -> list[str]:
    """Return a list of contract violations (empty list = valid)."""
    if not isinstance(knowledge, dict):
        return ["knowledge must be a dict"]

    errors: list[str] = []
    for key in ("business_name", "currency"):
        if not _nonempty_str(knowledge.get(key)):
            errors.append(f"'{key}' must be a non-empty string")
    if not isinstance(knowledge.get("is_demo"), bool):
        errors.append("'is_demo' must be a boolean")
    for key in ("products", "promotions", "policies"):
        if not isinstance(knowledge.get(key), list):
            errors.append(f"'{key}' must be a list")
    if errors:
        return errors

    product_ids = _check_items(knowledge["products"], "product", errors, _check_product)
    _check_items(
        knowledge["promotions"], "promotion", errors,
        lambda p, label, errs: _check_promotion(p, label, errs, product_ids),
    )
    _check_items(knowledge["policies"], "policy", errors, _check_policy)
    return errors


# ---------------------------------------------------------------------------
# Internal validation
# ---------------------------------------------------------------------------

def _load_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _check_items(items: list, kind: str, errors: list[str], check) -> set[str]:
    seen: set[str] = set()
    for i, item in enumerate(items):
        label = f"{kind}[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{label} must be an object")
            continue
        item_id = item.get("id")
        if not _nonempty_str(item_id):
            errors.append(f"{label}: 'id' is required")
        else:
            label = f"{kind} '{item_id}'"
            if item_id in seen:
                errors.append(f"{label}: duplicate id")
            seen.add(item_id)
        if not _nonempty_str(item.get("source")):
            errors.append(f"{label}: 'source' is required")
        check(item, label, errors)
    return seen


def _check_product(p: dict, label: str, errors: list[str]) -> None:
    if not _nonempty_str(p.get("name")):
        errors.append(f"{label}: 'name' is required")
    price = p.get("price")
    if price is not None:
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            errors.append(f"{label}: 'price' must be a number or null")
        elif price < 0 or price != price:  # negative or NaN
            errors.append(f"{label}: 'price' must be >= 0")
    for key in ("category", "price_unit", "description"):
        if p.get(key) is not None and not isinstance(p.get(key), str):
            errors.append(f"{label}: '{key}' must be a string or null")
    if p.get("availability") not in AVAILABILITY_VALUES:
        errors.append(f"{label}: 'availability' must be one of {AVAILABILITY_VALUES}")
    allergens = p.get("allergens")
    if allergens is not None and not (
        isinstance(allergens, list) and all(_nonempty_str(a) for a in allergens)
    ):
        errors.append(f"{label}: 'allergens' must be a list of strings or null")
    if p.get("kosher_status") is not None and not _nonempty_str(p.get("kosher_status")):
        errors.append(f"{label}: 'kosher_status' must be a non-empty string or null")


def _check_promotion(p: dict, label: str, errors: list[str], product_ids: set[str]) -> None:
    if not _nonempty_str(p.get("title")):
        errors.append(f"{label}: 'title' is required")
    if not _nonempty_str(p.get("details")):
        errors.append(f"{label}: 'details' (terms) are required")
    ids = p.get("product_ids")
    if not isinstance(ids, list):
        errors.append(f"{label}: 'product_ids' must be a list")
    else:
        for pid in ids:
            if pid not in product_ids:
                errors.append(f"{label}: product_id '{pid}' does not exist")
    if not isinstance(p.get("active"), bool):
        errors.append(f"{label}: 'active' must be a boolean")
    parsed = {}
    for key in ("valid_from", "valid_to"):
        value = p.get(key)
        if value is None:
            continue
        parsed[key] = _parse_date(value)
        if parsed[key] is None:
            errors.append(f"{label}: '{key}' must be YYYY-MM-DD or null")
    if parsed.get("valid_from") and parsed.get("valid_to") and parsed["valid_from"] > parsed["valid_to"]:
        errors.append(f"{label}: 'valid_from' is after 'valid_to'")


def _check_policy(p: dict, label: str, errors: list[str]) -> None:
    if not _nonempty_str(p.get("title")):
        errors.append(f"{label}: 'title' is required")
    if not _nonempty_str(p.get("text")):
        errors.append(f"{label}: 'text' is required")


def _parse_date(value) -> date | None:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


"""
conversation_memory.py – Multi-turn Conversation State & Context Resolution.

Tracks per-conversation memory in SQLite:
  - current_intent, current_product, selected_variant (size/colour)
  - displayed_products (for "second one", "cheaper one", "its price")
  - pending_quantity, pending_payment_type, pending_clarification
  - customer preferences (budget, preferred colour/size)
"""

import json
import re
from pathlib import Path
from typing import Optional

import db

DEFAULT_STATE = {
    "current_intent": None,
    "current_product": None,
    "selected_variant": {"size": None, "colour": None},
    "displayed_products": [],
    "pending_quantity": None,
    "pending_payment_type": None,
    "pending_clarification": None,
    "preferences": {"max_price": None, "colour": None, "size": None},
    "order_status": None,
}


def ensure_state_column(db_path: Optional[Path] = None):
    with db.get_conn(db_path) as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(conversations)").fetchall()}
        if "state_json" not in cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN state_json TEXT NOT NULL DEFAULT '{}';")


def load_state(conversation_id: int, seller_id: str, db_path: Optional[Path] = None) -> dict:
    ensure_state_column(db_path)
    with db.get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT state_json FROM conversations WHERE conversation_id = ? AND seller_id = ?",
            (int(conversation_id), seller_id),
        ).fetchone()
    base = json.loads(json.dumps(DEFAULT_STATE))
    if row and row["state_json"]:
        try:
            saved = json.loads(row["state_json"])
            base.update(saved)
        except Exception:
            pass
    return base


def save_state(conversation_id: int, seller_id: str, state: dict, db_path: Optional[Path] = None):
    ensure_state_column(db_path)
    with db.get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                "UPDATE conversations SET state_json = ? WHERE conversation_id = ? AND seller_id = ?",
                (json.dumps(state, default=str), int(conversation_id), seller_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


_ORDINAL_MAP = {
    "first": 0, "1st": 0, "pehla": 0, "pehle": 0, "one": 0,
    "second": 1, "2nd": 1, "doosra": 1, "dusra": 1, "two": 1,
    "third": 2, "3rd": 2, "teesra": 2, "tisra": 2, "three": 2,
    "fourth": 3, "4th": 3,
    "last": -1, "aakhri": -1,
}


def resolve_reference(message: str, state: dict) -> dict:
    """
    Resolve contextual references to previously shown products or pending orders:
      - "Show me the second one" -> displayed_products[1]
      - "What is its price?" -> current_product
      - "Okay, I want two" -> current_product + qty=2
      - "Cheaper ones" -> sort displayed_products or filter by price
    Returns dict with keys: referenced_product, ask_cheaper, is_pronoun_ref, extracted_qty
    """
    t = message.lower().strip()
    displayed = state.get("displayed_products") or []
    current_prod = state.get("current_product")

    referenced_product = None
    is_pronoun_ref = False

    # 1. Ordinal references ("second one", "2nd", "doosra", "last one")
    for word, idx in _ORDINAL_MAP.items():
        if re.search(rf"\b{re.escape(word)}\s*(?:one|option|item|product|wala|wali)?\b", t):
            # Guard against "I want two" where "two" is a quantity, not "second one"
            if word in {"one", "two", "three"} and not re.search(rf"\bthe\s+{word}\b|\b{word}\s+(?:one|option|wala)\b", t):
                continue
            if displayed and (-len(displayed) <= idx < len(displayed)):
                referenced_product = displayed[idx]
                is_pronoun_ref = True
                break

    # 2. Pronoun / demonstrative references ("its price", "this one", "that one", "ye wala")
    if not referenced_product and current_prod:
        if re.search(r"\b(its|it|this\s+one|that\s+one|this\s+product|ye\s+wala|yeh|isko|iska|iski)\b", t):
            referenced_product = current_prod
            is_pronoun_ref = True

    # 3. Quantity extraction for follow-ups ("okay I want two", "make it 5", "send 3")
    extracted_qty = None
    m_num = re.search(r"\b(\d+)\b", t)
    if m_num and not re.search(r"(?:under|below|less\s+than|₹|rs\.?)\s*\d+", t):
        extracted_qty = int(m_num.group(1))
    else:
        word_nums = {"ek": 1, "one": 1, "two": 2, "do": 2, "three": 3, "teen": 3, "four": 4, "five": 5, "ten": 10}
        for w, v in word_nums.items():
            if re.search(rf"\b(?:want|need|give|send|make\s+it|order|chahiye)\s+{w}\b", t) or t == w:
                extracted_qty = v
                break

    ask_cheaper = bool(re.search(r"\b(cheaper|cheapest|lower\s+price|less\s+expensive|budget|sasta|kam\s+rate)\b", t))

    return {
        "referenced_product": referenced_product or current_prod,
        "explicit_ordinal_hit": referenced_product is not None and is_pronoun_ref,
        "is_pronoun_ref": is_pronoun_ref,
        "extracted_qty": extracted_qty,
        "ask_cheaper": ask_cheaper,
    }

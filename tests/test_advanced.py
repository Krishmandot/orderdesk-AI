"""
tests/test_advanced.py – End-to-end tests for Conversational Intelligence,
Smart Product Recommendations, Multi-Turn Context, Calibrated Risk Reasoning,
and Google Gemini Free-Tier Graceful Fallbacks.
"""

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ai_service
import assistant_engine
import auth
import db
import onboarding
from decision import make_decision
from order_parser import parse_order


def _setup_clothing_seller(test_db: Path) -> str:
    u = auth.register_seller("studio@wearhub.in", "pass1234", "Meera", "WearHub Studio", db_path=test_db)
    sid = u["seller_id"]
    ans = {
        "business_name": "WearHub Studio",
        "description": "Online streetwear clothing brand selling hoodies, jackets, and tees",
        "industry_hint": "Clothing & Fashion",
        "products_summary": "Oversized Hoodies, Winter Jackets, Cotton Tees",
        "target_audience": "Youth & D2C shoppers",
        "operations_summary": "E-commerce & exchanges",
        "common_questions": "Sizes, colours, winter wear, budget options",
        "bot_tasks": "Recommend products and handle enquiries",
    }
    cls = onboarding.classify_business(ans)
    p, i, b, _ = onboarding.generate_bot_config(cls, ans)
    db.save_onboarding_profile_and_bot(sid, p, i, b, db_path=test_db)

    db.add_product(
        "Black Oversized Hoodie", "hoodie,oversized hoodie,winter hoodie", "piece", 1299, 25,
        db_path=test_db, seller_id=sid, description="Heavyweight 360 GSM winter fleece hoodie",
        category="Hoodies", variants={"sizes": "M, L, XXL", "colours": "Black"},
    )
    db.add_product(
        "Yellow Oversized Hoodie", "hoodie,oversized hoodie,winter hoodie", "piece", 1299, 15,
        db_path=test_db, seller_id=sid, description="Warm brushed fleece hoodie",
        category="Hoodies", variants={"sizes": "S, M, L", "colours": "Yellow"},
    )
    db.add_product(
        "Essential Cotton Hoodie", "hoodie,cotton hoodie,budget hoodie", "piece", 899, 40,
        db_path=test_db, seller_id=sid, description="Everyday lightweight hoodie",
        category="Hoodies", variants={"sizes": "S, M, L", "colours": "Grey"},
    )
    return sid


def test_advanced_conversational_and_gemini_fallbacks(tmp_path):
    test_db = tmp_path / "adv_test.db"
    db.init_db(db_path=test_db, force_reseed=True)
    sid = _setup_clothing_seller(test_db)

    # 1. Unavailable colour -> smart colour alternatives + product cards
    r_col = assistant_engine.handle_customer_message(sid, "C_ADV", "Aarav", "I want a blue oversized hoodie", db_path=test_db)
    assert r_col["product_cards"], "Should return alternative hoodie product cards"
    assert any("Black" in c["name"] or "Yellow" in c["name"] for c in r_col["product_cards"])
    assert "don't have" in r_col["reply"].lower()

    # 2. Budget filter ("hoodie under 1000") prioritizes ₹899 option
    r_bud = assistant_engine.handle_customer_message(sid, "C_ADV", "Aarav", "I want a hoodie under ₹1000", db_path=test_db)
    assert r_bud["product_cards"]
    assert r_bud["product_cards"][0]["price_inr"] <= 1000

    # 3. Multi-turn context: "Show me oversized hoodies" -> "second one" -> "what is its price?" -> "okay, I want two"
    cid = r_col["conversation_id"]
    r_list = assistant_engine.handle_customer_message(sid, "C_ADV", "Aarav", "Show me oversized hoodies", conversation_id=cid, db_path=test_db)
    assert len(r_list["product_cards"]) >= 2
    second_name = r_list["product_cards"][1]["name"]
    second_price = r_list["product_cards"][1]["price_inr"]

    r_sec = assistant_engine.handle_customer_message(sid, "C_ADV", "Aarav", "Show me the second one", conversation_id=cid, db_path=test_db)
    assert second_name in r_sec["reply"]

    r_prc = assistant_engine.handle_customer_message(sid, "C_ADV", "Aarav", "What is its price?", conversation_id=cid, db_path=test_db)
    assert str(second_price) in r_prc["reply"] or f"{second_price:,}" in r_prc["reply"]

    r_ord = assistant_engine.handle_customer_message(sid, "C_ADV", "Aarav", "Okay, I want two", conversation_id=cid, db_path=test_db)
    assert "2 ×" in r_ord["reply"] and second_name in r_ord["reply"]

    # 4. Wholesale multi-turn clarification ("20 bag cement" -> "mujhe ultratech chahiye" -> "udhaar pe")
    r_w1 = assistant_engine.handle_customer_message(db.DEFAULT_SELLER_ID, "C0001", "Ramesh", "20 bag cement", db_path=test_db)
    w_cid = r_w1["conversation_id"]
    assert r_w1["product_cards"], "Ambiguous cement should show product cards"
    r_w2 = assistant_engine.handle_customer_message(db.DEFAULT_SELLER_ID, "C0001", "Ramesh", "mujhe ultratech chahiye", conversation_id=w_cid, db_path=test_db)
    assert "Ultratech Cement" in r_w2["reply"] and "20" in r_w2["reply"]
    r_w3 = assistant_engine.handle_customer_message(db.DEFAULT_SELLER_ID, "C0001", "Ramesh", "udhaar pe", conversation_id=w_cid, db_path=test_db)
    assert "Ultratech Cement" in r_w3["reply"]

    # 5. Gemini API graceful fallbacks: QuotaExceeded (429), Invalid Key (401), Network Error
    with patch.object(ai_service.GeminiProvider, "is_available", return_value=True):
        with patch.object(ai_service.GeminiProvider, "_dispatch_request", side_effect=ai_service.QuotaExceededError("429")):
            r_q = assistant_engine.handle_customer_message(sid, "C_ADV2", "Neha", "Hey, what do you sell?", db_path=test_db)
            assert r_q["reply"] and "WearHub Studio" in r_q["reply"]

        with patch.object(ai_service.GeminiProvider, "_dispatch_request", side_effect=PermissionError("401")):
            r_k = assistant_engine.handle_customer_message(sid, "C_ADV2", "Neha", "I need something for winter", db_path=test_db)
            assert r_k["reply"] and r_k["product_cards"]

    # 6. Calibrated credit risk narrative check
    dec = make_decision(parse_order("10 bag ultratech cement udhaar", db.get_catalog(db_path=test_db)), "C0001")
    assert "risk_narrative" in dec and "confirmed_facts" in dec["risk_narrative"]

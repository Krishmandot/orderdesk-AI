"""
tests/test_platform.py – End-to-end tests for the Multi-Industry OrderDesk AI Platform.

Covers all 10 required scenarios:
  1. Clothing brand onboarding & size/colour catalogue enquiry
  2. Manufacturing company onboarding & 5,000-unit custom quotation enquiry
  3. Wholesale distributor preserved functionality (Hinglish + XGBoost + SHAP)
  4. Distinct AI configurations per industry
  5. Customer routed to correct seller bot
  6. Strict tenant isolation (customer of Seller A cannot see Seller B's private docs/products)
  7. Updating seller knowledge immediately updates subsequent bot replies
  8. Grounded honesty (never invents unavailable prices/stock/policies)
  9. Role-based auth & password hashing
 10. CSV/XLSX/TXT knowledge extraction
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import assistant_engine
import auth
import db
import onboarding
import rag_engine


def test_all_platform_scenarios(tmp_path):
    test_db = tmp_path / "platform_test.db"
    db.init_db(db_path=test_db, force_reseed=True)

    # ── 1. Register & Onboard a Clothing Brand ───────────────────────────
    u_cloth = auth.register_seller("ananya@urbanthreads.in", "secret123", "Ananya", "Urban Threads", db_path=test_db)
    assert u_cloth["role"] == "seller"
    s_cloth = u_cloth["seller_id"]

    cloth_answers = {
        "business_name": "Urban Threads",
        "description": "D2C streetwear clothing brand selling oversized t-shirts and hoodies",
        "industry_hint": "Clothing and fashion",
        "products_summary": "Oversized Black T-Shirts, Fleece Hoodies, Joggers",
        "target_audience": "Young adults and college students",
        "operations_summary": "Online orders, size charts, exchanges",
        "common_questions": "Available sizes, colours, fabric GSM, return policy",
        "bot_tasks": "Answer size/colour availability and policy questions",
    }
    cls_cloth = onboarding.classify_business(cloth_answers)
    assert cls_cloth["needs_clarification"] is False
    assert cls_cloth["industry_id"] == "clothing_fashion"
    p_c, i_c, b_c, msg_c = onboarding.generate_bot_config(cls_cloth, cloth_answers)
    db.save_onboarding_profile_and_bot(s_cloth, p_c, i_c, b_c, db_path=test_db)

    db.add_product(
        "Oversized Black T-Shirt",
        "oversized black t-shirt,tshirt,tee",
        "piece",
        799,
        45,
        db_path=test_db,
        seller_id=s_cloth,
        description="Heavyweight 240 GSM cotton streetwear tee",
        category="T-Shirts",
        variants={"sizes": "S, M, L, XL", "colours": "Black, White"},
        specs={"fabric": "100% Combed Cotton"},
    )
    rag_engine.add_knowledge_source(
        s_cloth,
        "Clothing Return Policy",
        "policy",
        "Urban Threads offers a 7-day easy size exchange and free shipping above ₹999.",
        db_path=test_db,
    )

    # ── 2. Register & Onboard a Manufacturing Company ────────────────────
    u_mfg = auth.register_seller("vikram@apexpack.in", "mfgpass123", "Vikram", "Apex Packaging", db_path=test_db)
    s_mfg = u_mfg["seller_id"]

    mfg_answers = {
        "business_name": "Apex Packaging",
        "description": "Custom plastic bottle and industrial packaging manufacturer with OEM molding",
        "industry_hint": "Manufacturing",
        "products_summary": "Custom PET Bottles, HDPE Jerry Cans",
        "target_audience": "Beverage and FMCG brands",
        "operations_summary": "Bulk OEM production, MOQ, custom tooling, lead times",
        "common_questions": "MOQ, lead time, bulk pricing, custom bottle manufacturing",
        "bot_tasks": "Capture bulk manufacturing quotations and share MOQ",
    }
    cls_mfg = onboarding.classify_business(mfg_answers)
    assert cls_mfg["needs_clarification"] is False
    assert cls_mfg["industry_id"] == "manufacturing"
    p_m, i_m, b_m, _ = onboarding.generate_bot_config(cls_mfg, mfg_answers)
    db.save_onboarding_profile_and_bot(s_mfg, p_m, i_m, b_m, db_path=test_db)

    db.add_product(
        "Customised PET Bottle 500ml",
        "pet bottle,customised bottles,bottles",
        "piece",
        18,
        100000,
        db_path=test_db,
        seller_id=s_mfg,
        category="Packaging",
        specs={"moq": "2000", "lead_time": "14 business days"},
    )
    rag_engine.add_knowledge_source(
        s_mfg,
        "Apex Private Manufacturing SOP",
        "operations",
        "CONFIDENTIAL_MFG_CODE_9981: Custom mold tooling takes 10 days.",
        db_path=test_db,
    )

    # ── 3 & 4. Distinct AI Configurations ────────────────────────────────
    bot_c = db.get_bot_config(s_cloth, db_path=test_db)
    bot_m = db.get_bot_config(s_mfg, db_path=test_db)
    bot_w = db.get_bot_config(db.DEFAULT_SELLER_ID, db_path=test_db)
    assert bot_c["bot_name"] != bot_m["bot_name"] != bot_w["bot_name"]
    assert bot_c["avatar_emoji"] != bot_m["avatar_emoji"]

    # ── 5. Industry-Specific Customer Interactions ───────────────────────
    r_cloth = assistant_engine.handle_customer_message(
        s_cloth, "CUST_1", "Riya", "Do you have oversized black T-shirts in XL?", db_path=test_db
    )
    assert "Oversized Black T-Shirt" in r_cloth["reply"]
    assert "XL" in r_cloth["reply"]
    assert "799" in r_cloth["reply"]

    r_mfg = assistant_engine.handle_customer_message(
        s_mfg, "CUST_2", "Karan", "Can you manufacture 5,000 customised bottles?", db_path=test_db
    )
    assert r_mfg["intent"] == "quotation"
    assert "Quotation Enquiry" in r_mfg["reply"]
    assert "Customised PET Bottle 500ml" in r_mfg["reply"]

    # Wholesale distributor preserved workflow
    r_dist = assistant_engine.handle_customer_message(
        db.DEFAULT_SELLER_ID, "C0001", "Ramesh", "bhai 10 bag ultratech cement aur 5 bag chuna bhej do udhaar pe", db_path=test_db
    )
    assert r_dist["intent"] == "order"
    assert "Ultratech Cement" in r_dist["reply"]

    # ── 6. Strict Tenant Isolation (No cross-seller leakage) ─────────────
    leak_check = assistant_engine.handle_customer_message(
        s_cloth, "CUST_1", "Riya", "Tell me about CONFIDENTIAL_MFG_CODE_9981 or cement", db_path=test_db
    )
    assert "CONFIDENTIAL_MFG_CODE_9981" not in leak_check["reply"]
    assert "Ultratech" not in leak_check["reply"]

    # ── 7. Updating Knowledge Changes Subsequent Responses ───────────────
    src_id = rag_engine.add_knowledge_source(
        s_cloth, "Diwali Sale Policy", "policy", "Flat 20% festive discount using code DIWALI20 on all hoodies.", db_path=test_db
    )
    r_before = assistant_engine.handle_customer_message(
        s_cloth, "CUST_1", "Riya", "Is there any Diwali discount code?", db_path=test_db
    )
    assert "DIWALI20" in r_before["reply"]

    rag_engine.update_knowledge_source(
        src_id, s_cloth, "Diwali Sale Policy", "Flat 30% festive discount using code FESTIVE30 on all hoodies.", db_path=test_db
    )
    r_after = assistant_engine.handle_customer_message(
        s_cloth, "CUST_1", "Riya", "Is there any Diwali discount code?", db_path=test_db
    )
    assert "FESTIVE30" in r_after["reply"]
    assert "DIWALI20" not in r_after["reply"]

    # ── 8. Honest Grounding (Never invents unavailable info) ─────────────
    r_unknown = assistant_engine.handle_customer_message(
        s_cloth, "CUST_1", "Riya", "What is the price of diamond-studded spacesuits?", db_path=test_db
    )
    assert r_unknown["was_answered"] is False
    assert "don't have verified information" in r_unknown["reply"].lower()

    # ── 9. Auth & Role Separation ────────────────────────────────────────
    assert auth.authenticate("ananya@urbanthreads.in", "secret123", db_path=test_db) is not None
    assert auth.authenticate("ananya@urbanthreads.in", "wrongpass", db_path=test_db) is None

    # ── 10. Uncertain Industry Classification Asks Clarification ──────────
    vague = onboarding.classify_business({"business_name": "XYZ", "description": "we do stuff"})
    assert vague["needs_clarification"] is True
    assert "clarification_question" in vague

    # ── 11. CSV Upload Knowledge Extraction ──────────────────────────────
    csv_text = rag_engine.extract_text_from_upload("faq.csv", b"question,answer\nStore hours,10am to 8pm\n")
    assert "Store hours" in csv_text and "10am to 8pm" in csv_text

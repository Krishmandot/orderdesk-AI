"""
tests/test_orderdesk.py – Unit and integration tests for OrderDesk AI.

Run: pytest -v
"""

import sys
from pathlib import Path

import pandas as pd

try:
    import pytest
except ImportError:  # Allow running directly without pytest installed
    class _DummyPytest:
        @staticmethod
        def fixture(*args, **kwargs):
            return lambda fn: fn
    pytest = _DummyPytest()

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db
from decision import make_decision
from order_parser import parse_order


@pytest.fixture(scope="module")
def catalog():
    db.init_db()
    return db.get_catalog()


# ── Parser tests ─────────────────────────────────────────────────────────
def test_headline_example_no_phantom_do(catalog):
    """'bhej do' must NOT be parsed as quantity 2."""
    res = parse_order("bhai 20 bag ultratech cement aur 10 bag chuna bhej do udhaar pe", catalog)
    assert res["payment_type"] == "credit"
    assert len(res["items"]) == 2
    pids = [(i["product_id"], i["quantity"]) for i in res["items"]]
    assert pids == [("P001", 20), ("P004", 10)]
    assert res["order_total"] == 20 * 380 + 10 * 90  # 8500, NOT 9260


def test_specific_product_disambiguation(catalog):
    """Specific brands/variants/sizes must resolve to their exact product IDs."""
    cases = [
        ("10 bag white cement", "P018"),
        ("10 bag ambuja cement", "P002"),
        ("10 bag acc cement", "P003"),
        ("100 piece fly ash brick", "P014"),
        ("50 kg tmt 12mm", "P012"),
        ("10 ton coarse sand", "P017"),
        ("100 sqft paver", "P022"),
    ]
    for msg, expected_pid in cases:
        res = parse_order(msg, catalog)
        assert len(res["items"]) == 1, f"Failed count for: {msg}"
        assert res["items"][0]["product_id"] == expected_pid, f"Wrong product for: {msg}"


def test_generic_cement_asks_clarification(catalog):
    """Generic '20 bag cement' is ambiguous across Ultratech/Ambuja/ACC and must ask."""
    res = parse_order("20 bag cement udhaar", catalog)
    assert len(res["items"]) == 1
    assert res["clarifications"], "Generic 'cement' should trigger clarification"


def test_payment_negation(catalog):
    """'udhaar nahi, cash denge' must be classified as cash, not credit."""
    res = parse_order("20 bag ultratech cement udhaar nahi, cash denge", catalog)
    assert res["payment_type"] == "cash"


def test_tank_capacity_not_parsed_as_qty(catalog):
    """'2 piece pvc tank 1000 litre' must have qty=2, NOT 1000."""
    res = parse_order("2 piece pvc tank 1000 litre cash", catalog)
    assert len(res["items"]) == 1
    assert res["items"][0]["product_id"] == "P027"
    assert res["items"][0]["quantity"] == 2


def test_negative_and_scientific_and_oversized_qty(catalog):
    res_neg = parse_order("-5 bag ultratech cement cash", catalog)
    assert res_neg["has_invalid_qty"] is True

    res_sci = parse_order("1e6 bag ultratech cement cash", catalog)
    assert res_sci["has_invalid_qty"] is True

    res_big = parse_order("999999 bag ultratech cement cash", catalog)
    assert res_big["has_invalid_qty"] is True


def test_devanagari_and_gurmukhi(catalog):
    res_hi = parse_order("बीस बोरी चूना उधार", catalog)
    assert res_hi["payment_type"] == "credit"
    assert res_hi["items"][0]["product_id"] == "P004"
    assert res_hi["items"][0]["quantity"] == 20

    res_pa = parse_order("ਵੀਹ ਬੋਰੀ ਚੂਨਾ ਉਧਾਰ", catalog)
    assert res_pa["payment_type"] == "credit"
    assert res_pa["items"][0]["product_id"] == "P004"
    assert res_pa["items"][0]["quantity"] == 20


# ── Decision engine safety tests ─────────────────────────────────────────
def test_unknown_payment_blocked(catalog):
    parsed = parse_order("20 bag ultratech cement", catalog)
    assert parsed["payment_type"] == "unknown"
    dec = make_decision(parsed, "C0001")
    assert dec["decision"] == "MANUAL_REVIEW"


def test_stock_shortage_blocked(catalog):
    parsed = parse_order("9999 bag ultratech cement cash", catalog)
    dec = make_decision(parsed, "C0001")
    assert dec["decision"] == "MANUAL_REVIEW"
    assert len(dec["stock_issues"]) == 1


def test_insufficient_data_customer_manual_review(catalog):
    """Customers with < 3 paid invoices must get MANUAL_REVIEW, not a risk score."""
    with db.get_conn() as conn:
        row = conn.execute(
            """
            SELECT c.customer_id FROM customers c
            LEFT JOIN invoices i ON c.customer_id = i.customer_id AND i.status = 'paid'
            GROUP BY c.customer_id
            HAVING COUNT(i.invoice_id) < ?
            LIMIT 1
            """,
            (config.MIN_INVOICES,),
        ).fetchone()
    assert row is not None, "Synthetic data should include <3-invoice customers"
    parsed = parse_order("10 bag chuna udhaar", catalog)
    dec = make_decision(parsed, row["customer_id"])
    assert dec["decision"] == "MANUAL_REVIEW"
    assert dec["has_risk_data"] is False


# ── SQLite transactional stock decrement test ────────────────────────────
def test_sqlite_stock_decrement_transaction(tmp_path):
    tmp_db = tmp_path / "test_orderdesk.db"
    db.init_db(db_path=tmp_db, force_reseed=True)

    before = db.get_catalog(db_path=tmp_db)
    p004_before = int(before[before["product_id"] == "P004"]["stock_qty"].iloc[0])

    oid = db.confirm_order_transaction(
        customer_id="C0001",
        customer_name="Test Customer",
        items=[{"product_id": "P004", "product_name": "Lime / Chuna", "quantity": 10, "unit": "bag", "matched": True}],
        order_total=900,
        payment_type="cash",
        decision="APPROVE",
        approved_amount=900,
        advance_req=0,
        operator="pytest",
        db_path=tmp_db,
    )
    assert oid >= 1

    after = db.get_catalog(db_path=tmp_db)
    p004_after = int(after[after["product_id"] == "P004"]["stock_qty"].iloc[0])
    assert p004_after == p004_before - 10


def test_flexible_order_formats(catalog):
    # Product before quantity across clauses
    r1 = parse_order("ultratech cement 20 bag, chuna 10 bag udhaar", catalog)
    assert [(i["product_id"], i["quantity"]) for i in r1["items"]] == [("P001", 20), ("P004", 10)]
    assert r1["payment_type"] == "credit"

    # Multi-line numbered WhatsApp list + price/phone noise ignored
    msg = "1) 15 bag ambuja cement\n2) 5 ton river sand\nCall 9876543210, Rs 5000 advance"
    r2 = parse_order(msg, catalog)
    assert [(i["product_id"], i["quantity"]) for i in r2["items"]] == [("P002", 15), ("P005", 5)]
    assert r2["payment_type"] == "cash"

    # English number words + x-multiplier notation
    r3 = parse_order("Need twenty bag white cement and chuna x10 cash", catalog)
    assert [(i["product_id"], i["quantity"]) for i in r3["items"]] == [("P018", 20), ("P004", 10)]
    assert r3["payment_type"] == "cash"

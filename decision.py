"""
decision.py – Hardened Credit Risk & Decision Engine for OrderDesk AI.

- Loads joblib model, scaler, and SHAP TreeExplainer once.
- Reads thresholds from config.py.
- Computes customer features & unpaid outstanding balance live from SQLite.
- Separates model predictions from confirmed financial facts and produces
  evidence-based business risk explanations + human-override support.
"""

from typing import Optional

import joblib
import numpy as np
import pandas as pd

import config
import db

_MODEL_BUNDLE = None

_FEATURE_LABELS = {
    "avg_days_late": lambda v: f"average payment delay of {v:.1f} days",
    "std_days_late": lambda v: f"payment delay variability of {v:.1f} days",
    "pct_on_time": lambda v: f"on-time payment rate of {v*100:.0f}%",
    "pct_very_late": lambda v: f"{v*100:.0f}% of past invoices paid 20+ days late",
    "avg_invoice_amount": lambda v: f"average invoice size of ₹{v:,.0f}",
    "outstanding_pct_limit": lambda v: f"credit utilisation at {v*100:.0f}% of limit",
    "recent_late_count": lambda v: f"{int(v)} of the last 5 invoices paid late",
    "order_frequency": lambda v: f"order frequency of {v:.1f} invoices/month",
    "business_age": lambda v: f"{int(v)} years in business",
    "invoice_count": lambda v: f"{int(v)} completed paid invoices",
}


def load_model_bundle(force_reload: bool = False):
    """Load calibrated model, scaler, SHAP explainer, and feature names once."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None or force_reload:
        model = joblib.load(config.MODELS_DIR / "risk_model.joblib")
        scaler_path = config.MODELS_DIR / "risk_scaler.joblib"
        scaler = joblib.load(scaler_path) if scaler_path.exists() else model.named_steps["scaler"]
        explainer = joblib.load(config.MODELS_DIR / "shap_explainer.joblib")
        feat_names = joblib.load(config.MODELS_DIR / "feature_names.joblib")
        _MODEL_BUNDLE = (model, scaler, explainer, feat_names)
    return _MODEL_BUNDLE


def get_risk_score(customer_id: str) -> tuple[float, str, list[str], bool, dict, dict]:
    """
    Score a customer live from SQLite invoices using the trained model + SHAP.
    Returns (score, label, shap_reason_codes, has_enough_data, live_features, risk_narrative_dict).
    """
    feats = db.get_live_customer_features(customer_id)
    if feats is None:
        return (
            0.5,
            "Medium",
            ["Customer record not found – manual review required."],
            False,
            {},
            {"summary": "No customer ledger found.", "suggested_action": "Verify customer KYC and request advance payment.", "limitation": "No historical data."},
        )

    if feats["has_enough_data"] == 0:
        return (
            0.5,
            "Insufficient Data",
            [
                f"Insufficient payment history: only {feats['invoice_count']} paid invoice(s) on record "
                f"(minimum {config.MIN_INVOICES} required for automated credit scoring)."
            ],
            False,
            feats,
            {
                "summary": f"New or low-history customer ({feats['invoice_count']} paid invoices). Automated risk scoring is disabled.",
                "suggested_action": "Request advance/COD for initial orders or review references manually.",
                "limitation": "Model requires at least 3 historical invoices.",
            },
        )

    model, scaler, explainer, feat_names = load_model_bundle()
    X_df = pd.DataFrame([{col: feats[col] for col in feat_names}])
    score = float(model.predict_proba(X_df)[0, 1])

    if score < config.RISK_LOW:
        label = "Low"
    elif score < config.RISK_MEDIUM:
        label = "Medium"
    elif score < config.RISK_HIGH:
        label = "Elevated"
    else:
        label = "High"

    X_scaled = scaler.transform(X_df)
    shap_vals = np.asarray(explainer.shap_values(X_scaled)).reshape(-1)

    pairs = list(zip(feat_names, shap_vals, [feats[c] for c in feat_names]))
    if score >= config.RISK_LOW:
        pairs.sort(key=lambda x: -x[1])
    else:
        pairs.sort(key=lambda x: x[1])

    reasons = []
    top_phrases = []
    for fname, sval, fval in pairs[:3]:
        desc = _FEATURE_LABELS.get(fname, lambda v: f"{fname}={v:.2f}")(fval)
        direction = "increases risk" if sval > 0 else "reduces risk"
        reasons.append(f"{desc.capitalize()} ({direction}, SHAP {sval:+.2f})")
        top_phrases.append(desc)

    if score >= config.RISK_MEDIUM:
        summary = (
            f"This customer has a higher predicted likelihood of delayed payment ({score*100:.0f}% — {label}), "
            f"mainly driven by {top_phrases[0]} and {top_phrases[1]}."
        )
        action = "Review available credit exposure or require partial/full advance before dispatch."
    elif score >= config.RISK_LOW:
        summary = (
            f"This customer shows moderate delayed-payment risk ({score*100:.0f}% — {label}), "
            f"influenced by {top_phrases[0]}."
        )
        action = "Consider capping credit exposure or confirming payment timeline."
    else:
        summary = (
            f"This customer has a low predicted likelihood of late payment ({score*100:.0f}% — {label}), "
            f"supported by {top_phrases[0]}."
        )
        action = "Eligible for standard credit approval within available credit limit."

    narrative = {
        "summary": summary,
        "confirmed_facts": (
            f"Confirmed ledger: ₹{feats['outstanding_balance']:,} unpaid out of ₹{feats['credit_limit']:,} limit "
            f"(₹{feats['available_credit']:,} available across {feats['invoice_count']} paid invoices)."
        ),
        "suggested_action": action,
        "limitation": "Model score is a statistical estimate from past invoices, not a guaranteed credit outcome; human override is always supported.",
    }

    return score, label, reasons, True, feats, narrative


def make_decision(parsed_order: dict, customer_id: str, credit_limit: Optional[int] = None) -> dict:
    order_total = int(parsed_order.get("order_total", 0))
    payment_type = parsed_order.get("payment_type", "unknown")
    items = parsed_order.get("items", [])
    clarifications = parsed_order.get("clarifications", [])
    has_invalid_qty = parsed_order.get("has_invalid_qty", False)

    unmatched_items = [i for i in items if not i.get("matched")]
    ambiguous_items = [i for i in items if i.get("clarification")]
    stock_issues = [
        f"{item['product_name']}: only {item['stock_qty']} {item['unit']} in stock "
        f"(requested {int(item['quantity'])})"
        for item in items
        if item.get("matched") and not item.get("stock_ok", True)
    ]

    score, label, reasons, has_data, feats, narrative = get_risk_score(customer_id)
    eff_limit = int(feats.get("credit_limit", credit_limit or 0))
    outstanding = int(feats.get("outstanding_balance", 0))
    available_credit = int(feats.get("available_credit", eff_limit - outstanding))

    block_reasons = []
    if not items:
        block_reasons.append("No valid order items detected.")
    if has_invalid_qty:
        block_reasons.append("Order contains invalid or oversized quantity.")
    if unmatched_items:
        block_reasons.append("One or more items could not be matched to the catalog.")
    if ambiguous_items or clarifications:
        block_reasons.append("Product ambiguity requires customer clarification.")
    if stock_issues:
        block_reasons.append("Insufficient stock for one or more requested items.")
    if payment_type == "unknown":
        block_reasons.append("Payment type (cash vs credit/udhaar) was not specified.")

    if block_reasons:
        combined_reasons = block_reasons + (reasons if payment_type == "credit" else [])
        reply = (
            "I need a quick confirmation before processing this order:\n"
            + "\n".join(f"• {r}" for r in block_reasons)
            + "\n"
            + _item_summary(items)
            + (_stock_note(stock_issues) if stock_issues else "")
        )
        return {
            "decision": "MANUAL_REVIEW",
            "risk_score": round(score, 3) if has_data else None,
            "risk_label": label,
            "reason_codes": combined_reasons,
            "risk_narrative": narrative,
            "approved_amount": 0,
            "advance_required": 0,
            "outstanding_balance": outstanding,
            "available_credit": available_credit,
            "reply_message": reply,
            "stock_issues": stock_issues,
            "has_risk_data": has_data,
            "order_total": order_total,
        }

    if payment_type == "cash":
        reply = f"Got it! Your cash order is confirmed for ₹{order_total:,}.\n" + _item_summary(items)
        return {
            "decision": "APPROVE",
            "risk_score": 0.0,
            "risk_label": "N/A (Cash)",
            "reason_codes": ["Cash payment – no credit exposure."],
            "risk_narrative": {"summary": "Cash order — no credit exposure.", "suggested_action": "Proceed to dispatch."},
            "approved_amount": order_total,
            "advance_required": 0,
            "outstanding_balance": outstanding,
            "available_credit": available_credit,
            "reply_message": reply,
            "stock_issues": [],
            "has_risk_data": True,
            "order_total": order_total,
        }

    if not has_data:
        reply = (
            "Since this is a newer account without enough payment history yet, I've flagged this for a quick owner review.\n"
            + _item_summary(items)
        )
        return {
            "decision": "MANUAL_REVIEW",
            "risk_score": None,
            "risk_label": "Insufficient Data",
            "reason_codes": reasons,
            "risk_narrative": narrative,
            "approved_amount": 0,
            "advance_required": 0,
            "outstanding_balance": outstanding,
            "available_credit": available_credit,
            "reply_message": reply,
            "stock_issues": [],
            "has_risk_data": False,
            "order_total": order_total,
        }

    if available_credit <= 0:
        adv_req = order_total
        reply = (
            f"Your credit limit is currently fully utilised (₹{outstanding:,} unpaid out of ₹{eff_limit:,}). "
            f"We can dispatch this with an advance payment of ₹{adv_req:,}.\n"
            + _item_summary(items)
        )
        return {
            "decision": "ADVANCE_PAYMENT",
            "risk_score": round(score, 3),
            "risk_label": label,
            "reason_codes": [f"Available credit is ₹{available_credit:,} (unpaid ₹{outstanding:,})."] + reasons,
            "risk_narrative": narrative,
            "approved_amount": 0,
            "advance_required": adv_req,
            "outstanding_balance": outstanding,
            "available_credit": available_credit,
            "reply_message": reply,
            "stock_issues": [],
            "has_risk_data": True,
            "order_total": order_total,
        }

    if score < config.RISK_LOW:
        if order_total <= available_credit:
            decision = "APPROVE"
            approved_amount = order_total
            advance_req = 0
            reply = f"Great, your credit order is approved for ₹{approved_amount:,}!\n" + _item_summary(items)
        else:
            decision = "REDUCE_CREDIT"
            approved_amount = available_credit
            advance_req = order_total - approved_amount
            reply = (
                f"This order (₹{order_total:,}) exceeds your available credit of ₹{available_credit:,}. "
                f"We can approve ₹{approved_amount:,} on credit with ₹{advance_req:,} in advance.\n"
                + _item_summary(items)
            )
    elif score < config.RISK_MEDIUM:
        cap = int(available_credit * 0.70)
        approved_amount = min(order_total, cap)
        advance_req = max(0, order_total - approved_amount)
        decision = "REDUCE_CREDIT"
        reply = (
            f"We can approve up to ₹{approved_amount:,} on credit for this order"
            + (f" with ₹{advance_req:,} in advance" if advance_req else "")
            + ".\n"
            + _item_summary(items)
        )
    elif score < config.RISK_HIGH:
        advance_req = int(round(order_total * config.ADVANCE_PAYMENT_PCT))
        remaining = order_total - advance_req
        if remaining > available_credit:
            approved_amount = max(0, available_credit)
            advance_req = order_total - approved_amount
        else:
            approved_amount = remaining
        decision = "ADVANCE_PAYMENT"
        reply = (
            f"For this order, we'll need an advance payment of ₹{advance_req:,} before dispatch, "
            f"with the remaining ₹{approved_amount:,} on credit.\n"
            + _item_summary(items)
        )
    else:
        decision = "MANUAL_REVIEW"
        approved_amount = 0
        advance_req = 0
        reply = (
            "I've sent this order to the business owner for a quick credit review before dispatch.\n"
            + _item_summary(items)
        )

    return {
        "decision": decision,
        "risk_score": round(score, 3),
        "risk_label": label,
        "reason_codes": reasons,
        "risk_narrative": narrative,
        "approved_amount": approved_amount,
        "advance_required": advance_req,
        "outstanding_balance": outstanding,
        "available_credit": available_credit,
        "reply_message": reply,
        "stock_issues": [],
        "has_risk_data": True,
        "order_total": order_total,
    }


def _item_summary(items: list) -> str:
    lines = []
    for item in items:
        if item.get("matched"):
            lines.append(
                f"• {item['product_name']} × {item['quantity']} {item['unit']} = ₹{item.get('line_total', 0):,}"
            )
    return "\n".join(lines)


def _stock_note(stock_issues: list) -> str:
    return "\nStock note:\n" + "\n".join(f"• {s}" for s in stock_issues)

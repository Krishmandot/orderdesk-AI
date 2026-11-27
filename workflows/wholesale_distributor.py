"""
workflows/wholesale_distributor.py – Industry module for Wholesale Distributors.

Preserves and integrates the original OrderDesk AI capabilities:
  - Hinglish / Hindi / English / Punjabi order parsing (order_parser.py)
  - XGBoost + SHAP credit risk scoring & safety blocks (decision.py)
  - Audit logging (db.record_decision_audit)
"""

from pathlib import Path
from typing import Optional

import db
from decision import make_decision
from order_parser import parse_order
from workflows.base import apply_tone_and_length, format_grounded_rag_answer


def handle(
    seller_id: str,
    customer_id: str,
    customer_name: str,
    message: str,
    profile: dict,
    bot_config: dict,
    rag_res: dict,
    intent: str,
    db_path: Optional[Path] = None,
) -> dict:
    catalog = db.get_catalog(db_path=db_path, seller_id=seller_id)

    # If the customer is asking a policy/FAQ question (and not placing an order), use RAG first
    if intent in {"policy_enquiry", "catalog_enquiry"} and not any(ch.isdigit() for ch in message):
        reply, answered = format_grounded_rag_answer(message, rag_res, profile, bot_config)
        return {"reply": reply, "intent": intent, "was_answered": answered, "metadata": {}}

    # Otherwise, run the OrderDesk Hinglish/Hindi/Punjabi order parser
    parsed = parse_order(message, catalog)
    matched_items = [i for i in parsed["items"] if i.get("matched")]

    if not parsed["items"] and not matched_items:
        # Not an order with quantities -> answer via RAG from distributor's catalogue & policies
        reply, answered = format_grounded_rag_answer(message, rag_res, profile, bot_config)
        return {"reply": reply, "intent": intent, "was_answered": answered, "metadata": {}}

    # Run credit risk & safety decision engine (only for wholesale distributor!)
    result = make_decision(parsed, customer_id)

    audit_id = db.record_decision_audit(
        customer_id=customer_id,
        raw_message=message,
        parsed_order=parsed,
        decision=result["decision"],
        risk_score=result["risk_score"],
        reason_codes=result["reason_codes"],
        operator="bot",
        db_path=db_path,
        seller_id=seller_id,
    )

    reply = result["reply_message"]
    if parsed["clarifications"]:
        reply += "\n\n❓ " + "\n❓ ".join(parsed["clarifications"])

    return {
        "reply": apply_tone_and_length(reply, bot_config),
        "intent": "order",
        "was_answered": True,
        "metadata": {
            "audit_id": audit_id,
            "parsed": parsed,
            "decision_result": result,
        },
    }

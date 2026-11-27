"""
workflows/generic.py – Dynamic Grounded Workflow for any other industry.

Works for IT/Software, Healthcare, Education, Real Estate, Electronics,
Food & Beverage, Beauty, Logistics, Agencies, B2B Services, and custom businesses.
"""

from pathlib import Path
from typing import Optional

import db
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
    conversation_id: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> dict:
    if intent in {"quotation", "order"}:
        enq_id = db.record_enquiry(
            seller_id=seller_id,
            conversation_id=conversation_id,
            customer_id=customer_id,
            customer_name=customer_name,
            enquiry_type=intent,
            details={"raw_message": message},
            db_path=db_path,
        )
        extra = f"📋 I've logged your request as **Enquiry #{enq_id}** for {profile.get('business_name', 'our team')}."
        reply, answered = format_grounded_rag_answer(message, rag_res, profile, bot_config, extra_note=extra)
        return {
            "reply": reply,
            "intent": intent,
            "was_answered": True,
            "metadata": {"enquiry_id": enq_id},
        }

    if intent == "catalog_enquiry" and not rag_res.get("products") and not rag_res.get("services"):
        # List top products/services from this seller's catalogue
        cat_df = db.get_catalog(db_path=db_path, seller_id=seller_id)
        svc_df = db.get_services(seller_id=seller_id, db_path=db_path)
        lines = [f"Here is an overview of what **{profile.get('business_name', 'we')}** offer:"]
        for _, p in cat_df.head(5).iterrows():
            lines.append(f"• **{p['name']}** — ₹{int(p['price_inr']):,} / {p['unit']} (Stock: {p['stock_qty']})")
        for _, s in svc_df.head(5).iterrows():
            lines.append(f"• **{s['name']}** — ₹{int(s['price_inr']):,} ({s['duration_or_sla'] or s['category']})")
        if len(lines) > 1:
            return {
                "reply": apply_tone_and_length("\n".join(lines), bot_config),
                "intent": intent,
                "was_answered": True,
                "metadata": {},
            }

    reply, answered = format_grounded_rag_answer(message, rag_res, profile, bot_config)
    return {"reply": reply, "intent": intent, "was_answered": answered, "metadata": {}}

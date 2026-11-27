"""
workflows/manufacturing.py – Industry module for Manufacturing & Textile Production.

Handles bulk / custom manufacturing enquiries, MOQ checks, lead times,
specification collection, and logs structured quotation enquiries in SQLite.
"""

import json
import re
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
    qty_match = re.search(r"\b(\d[\d,]*)\b", message)
    requested_qty = int(qty_match.group(1).replace(",", "")) if qty_match else None

    if intent in {"quotation", "order"} or requested_qty is not None:
        products = rag_res.get("products", [])
        lines = []
        moq_ok = True

        if products:
            p = products[0]
            specs = json.loads(p.get("specs_json") or "{}")
            moq = int(specs.get("moq", 0)) if str(specs.get("moq", "")).isdigit() else 0
            lead_time = specs.get("lead_time", "Confirmed upon quotation")

            lines.append(f"Thank you for your manufacturing enquiry regarding **{p['name']}**.")
            lines.append(f"• **Indicative Unit Price:** ₹{int(p['price_inr']):,} / {p['unit']}")
            if moq > 0:
                lines.append(f"• **Minimum Order Quantity (MOQ):** {moq:,} {p['unit']}")
                if requested_qty is not None and requested_qty < moq:
                    moq_ok = False
                    lines.append(f"⚠️ Your requested quantity ({requested_qty:,}) is below our MOQ of {moq:,}.")
            lines.append(f"• **Estimated Lead Time:** {lead_time}")
        else:
            lines.append(f"Thank you for reaching out to **{profile.get('business_name', 'our manufacturing team')}** regarding a custom/bulk order.")

        if rag_res.get("chunks"):
            lines.append(f"\n📄 *From {rag_res['chunks'][0]['title']}:*\n{rag_res['chunks'][0]['content']}")

        # Record structured manufacturing quotation enquiry
        enq_id = db.record_enquiry(
            seller_id=seller_id,
            conversation_id=conversation_id,
            customer_id=customer_id,
            customer_name=customer_name,
            enquiry_type="manufacturing_quotation",
            details={
                "raw_message": message,
                "requested_qty": requested_qty,
                "moq_ok": moq_ok,
                "matched_product": products[0]["name"] if products else None,
            },
            db_path=db_path,
        )

        lines.append(
            f"\n📋 I have logged this as **Quotation Enquiry #{enq_id}**. "
            "To prepare an exact quote, please share:\n"
            "1. Material / grade / dimensions\n"
            "2. Branding / custom packaging requirements\n"
            "3. Target delivery location & timeline"
        )
        return {
            "reply": apply_tone_and_length("\n".join(lines), bot_config),
            "intent": "quotation",
            "was_answered": True,
            "metadata": {"enquiry_id": enq_id, "requested_qty": requested_qty},
        }

    reply, answered = format_grounded_rag_answer(message, rag_res, profile, bot_config)
    return {"reply": reply, "intent": intent, "was_answered": answered, "metadata": {}}

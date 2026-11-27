"""
workflows/clothing.py – Industry module for Clothing & Fashion Brands.

Handles size (XS-XXL), colour, fabric, collection, availability, and
return/exchange policy enquiries using the seller's actual catalogue & RAG.
"""

import json
import re
from pathlib import Path
from typing import Optional

import db
from workflows.base import apply_tone_and_length, format_grounded_rag_answer

_SIZE_TOKENS = {"xs", "s", "m", "l", "xl", "xxl", "2xl", "3xl", "small", "medium", "large", "oversized"}
_COLOUR_TOKENS = {"black", "white", "blue", "navy", "red", "green", "grey", "gray", "pink", "beige", "olive", "brown", "yellow"}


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
    msg_tokens = set(re.findall(r"[a-z0-9]+", message.lower()))
    asked_sizes = msg_tokens & _SIZE_TOKENS
    asked_colours = msg_tokens & _COLOUR_TOKENS

    products = rag_res.get("products", [])
    if not products and (asked_sizes or asked_colours or intent in {"availability", "pricing", "catalog_enquiry", "order"}):
        # Also scan seller's full product table if RAG didn't hit
        cat_df = db.get_catalog(db_path=db_path, seller_id=seller_id)
        if not cat_df.empty:
            for _, row in cat_df.iterrows():
                r_dict = row.to_dict()
                hay = (r_dict["name"] + " " + r_dict["aliases"] + " " + r_dict["category"]).lower()
                if any(tok in hay for tok in msg_tokens if len(tok) > 2):
                    products.append(r_dict)

    if products and (asked_sizes or asked_colours or intent in {"availability", "pricing", "order"}):
        lines = []
        for p in products[:4]:
            variants = json.loads(p.get("variants_json") or "{}")
            specs = json.loads(p.get("specs_json") or "{}")
            avail_sizes = [s.strip().lower() for s in str(variants.get("sizes", "")).split(",") if s.strip()]
            avail_colours = [c.strip().lower() for c in str(variants.get("colours", "")).split(",") if c.strip()]

            size_note = ""
            if asked_sizes and avail_sizes:
                matched_sz = [s.upper() for s in asked_sizes if s in avail_sizes]
                if matched_sz:
                    size_note = f"✅ Size {', '.join(matched_sz)} available"
                else:
                    size_note = f"❌ Requested size not listed (available: {', '.join(s.upper() for s in avail_sizes)})"
            elif avail_sizes:
                size_note = f"Sizes: {', '.join(s.upper() for s in avail_sizes)}"

            colour_note = ""
            if asked_colours and avail_colours:
                matched_col = [c.title() for c in asked_colours if c in avail_colours]
                if matched_col:
                    colour_note = f"✅ Colour {', '.join(matched_col)} available"
                else:
                    colour_note = f"❌ Requested colour not listed (available: {', '.join(c.title() for c in avail_colours)})"
            elif avail_colours:
                colour_note = f"Colours: {', '.join(c.title() for c in avail_colours)}"

            fabric = specs.get("fabric", "")
            fabric_str = f" | Fabric: {fabric}" if fabric else ""
            stock_str = f"In stock ({p['stock_qty']} pcs)" if p["stock_qty"] > 0 else "Out of stock"

            info_bits = [f"₹{int(p['price_inr']):,}", stock_str]
            if size_note:
                info_bits.append(size_note)
            if colour_note:
                info_bits.append(colour_note)
            lines.append(f"• **{p['name']}** — " + " | ".join(info_bits) + fabric_str)

        if intent == "order":
            lines.append("\nWould you like me to reserve this order? Please confirm your delivery address and preferred payment method.")

        if rag_res.get("chunks"):
            lines.append(f"\n📄 *{rag_res['chunks'][0]['title']}:* {rag_res['chunks'][0]['content']}")

        return {
            "reply": apply_tone_and_length("\n".join(lines), bot_config),
            "intent": intent,
            "was_answered": True,
            "metadata": {"matched_products": [p["product_id"] for p in products[:4]]},
        }

    reply, answered = format_grounded_rag_answer(message, rag_res, profile, bot_config)
    return {"reply": reply, "intent": intent, "was_answered": answered, "metadata": {}}

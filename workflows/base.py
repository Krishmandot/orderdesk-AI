"""
workflows/base.py – Shared intent detection, tone adaptation, and grounded RAG formatting.

Never invents product prices, stock availability, policies, or delivery promises.
"""

import json
import re
from typing import Optional


def detect_intent(message: str) -> str:
    t = message.lower()
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["human", "owner", "manager", "agent", "complaint", "refund issue", "speak to someone"]):
        return "escalation"
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["manufacture", "custom", "moq", "bulk quote", "quotation", "quote", "5,000", "5000", "oem", "factory"]):
        return "quotation"
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["return", "exchange", "refund", "shipping", "delivery", "policy", "warranty", "timing", "hours"]):
        return "policy_enquiry"
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["price", "cost", "rate", "kitna", "how much", "charges", "fee"]):
        return "pricing"
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["stock", "available", "availability", "do you have", "size", "xl", "xxl", "colour", "color", "in stock"]):
        return "availability"
    if re.search(r"\b\d+\b", t) and any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["order", "buy", "bhej", "send", "need", "want", "chahiye", "udhaar", "cash"]):
        return "order"
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in ["product", "service", "catalog", "catalogue", "menu", "course", "offer", "what do you"]):
        return "catalog_enquiry"
    return "general"


def apply_tone_and_length(text: str, bot_config: dict) -> str:
    tone = (bot_config.get("tone") or "Professional").lower()
    length = (bot_config.get("response_length") or "Balanced").lower()

    if "concise" in length or "short" in length:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        text = "\n".join(lines[:6])

    if "friendly" in tone or "conversational" in tone:
        if not text.startswith(("Hi", "Hello", "Hey", "Sure", "Of course", "✅", "🔎", "⚠️")):
            text = "Sure! " + text
    return text


def format_grounded_rag_answer(
    query: str,
    rag_res: dict,
    profile: dict,
    bot_config: dict,
    extra_note: Optional[str] = None,
) -> tuple[str, bool]:
    """
    Build a strictly grounded response from retrieved products, services, FAQs, and knowledge chunks.
    Returns (reply_text, was_answered).
    """
    parts = []
    found_anything = False

    if rag_res.get("faqs"):
        found_anything = True
        for f in rag_res["faqs"][:2]:
            parts.append(f"**{f.get('q', 'FAQ')}**\n{f.get('a', '')}")

    if rag_res.get("products"):
        found_anything = True
        lines = ["Here is what we have in our catalogue:"]
        for p in rag_res["products"][:4]:
            variants = json.loads(p.get("variants_json") or "{}")
            specs = json.loads(p.get("specs_json") or "{}")
            detail_bits = [f"₹{int(p['price_inr']):,} / {p['unit']}", f"Stock: {p['stock_qty']}"]
            if variants.get("sizes"):
                detail_bits.append(f"Sizes: {variants['sizes']}")
            if variants.get("colours"):
                detail_bits.append(f"Colours: {variants['colours']}")
            if specs.get("moq"):
                detail_bits.append(f"MOQ: {specs['moq']}")
            lines.append(f"• **{p['name']}** — " + " | ".join(detail_bits))
            if p.get("description"):
                lines.append(f"  _{p['description']}_")
        parts.append("\n".join(lines))

    if rag_res.get("services"):
        found_anything = True
        lines = ["Here are our relevant services:"]
        for s in rag_res["services"][:3]:
            sla = f" ({s['duration_or_sla']})" if s.get("duration_or_sla") else ""
            price_str = f"₹{int(s['price_inr']):,}" if s.get("price_inr") else "Custom quote"
            lines.append(f"• **{s['name']}** — {price_str}{sla}\n  _{s.get('description', '')}_")
        parts.append("\n".join(lines))

    if rag_res.get("chunks"):
        found_anything = True
        for ch in rag_res["chunks"][:2]:
            parts.append(f"📄 *From {ch['title']}:*\n{ch['content']}")

    if extra_note:
        parts.append(extra_note)

    if not found_anything:
        bname = profile.get("business_name", "our team")
        support_note = bot_config.get("support_instructions") or "Please share your contact details or ask for a human representative."
        reply = (
            f"I don't have verified information on that specific detail in {bname}'s knowledge base yet, "
            f"and I don't want to guess.\n\n"
            f"{support_note}"
        )
        return apply_tone_and_length(reply, bot_config), False

    reply = "\n\n".join(parts)
    return apply_tone_and_length(reply, bot_config), True

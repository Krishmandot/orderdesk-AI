"""
assistant_engine.py – Natural Conversational AI Business Assistant Engine.

Combines:
  - Multi-turn conversation memory (conversation_memory.py)
  - Hybrid semantic + attribute product search & smart alternatives (recommendation_engine.py)
  - Google Gemini Free-Tier API with structured tool calling (ai_service.py)
  - Graceful local conversational fallback (never crashes, never invents data)
  - Industry-specific workflows (wholesale distributor, clothing, manufacturing, generic)
"""

import json
import re
import time
from pathlib import Path
from typing import Optional

import ai_service
import config
import conversation_memory as mem
import db
import rag_engine
import recommendation_engine as rec
from decision import make_decision
from order_parser import parse_order
from workflows.base import apply_tone_and_length, detect_intent


# ── Gemini Function / Tool Declarations ──────────────────────────────────
GEMINI_TOOLS = [
    {
        "name": "search_products",
        "description": "Search this seller's actual product catalogue and return matching in-stock items and smart alternatives.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Product name, category, colour, size, or use-case"},
                "max_price": {"type": "INTEGER", "description": "Optional maximum budget in INR"},
                "colour": {"type": "STRING", "description": "Optional requested colour"},
                "size": {"type": "STRING", "description": "Optional requested size"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "check_inventory",
        "description": "Verify real-time stock and price for a specific product_id.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "product_id": {"type": "STRING"},
                "quantity": {"type": "INTEGER"},
            },
            "required": ["product_id"],
        },
    },
    {
        "name": "get_business_policies",
        "description": "Retrieve verified policies, FAQs, shipping, returns, or manufacturing details from this seller's knowledge base.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"query": {"type": "STRING"}},
            "required": ["query"],
        },
    },
    {
        "name": "create_enquiry",
        "description": "Log a custom manufacturing, bulk quotation, or service enquiry for the business owner.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "enquiry_type": {"type": "STRING"},
                "summary": {"type": "STRING"},
            },
            "required": ["enquiry_type", "summary"],
        },
    },
    {
        "name": "initiate_order",
        "description": "Validate stock and initiate an order for a confirmed product_id, quantity, and payment_type ('cash' or 'credit').",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "product_id": {"type": "STRING"},
                "quantity": {"type": "INTEGER"},
                "payment_type": {"type": "STRING"},
            },
            "required": ["product_id", "quantity", "payment_type"],
        },
    },
]


def handle_customer_message(
    seller_id: str,
    customer_id: str,
    customer_name: str,
    message: str,
    conversation_id: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> dict:
    t0 = time.perf_counter()
    profile = db.get_business_profile(seller_id, db_path=db_path)
    bot_config = db.get_bot_config(seller_id, db_path=db_path)

    if not profile or not bot_config:
        raise ValueError(f"Seller '{seller_id}' has not completed onboarding.")

    if conversation_id is None:
        conv = db.get_or_create_conversation(seller_id, customer_id, customer_name, db_path=db_path)
        conversation_id = conv["conversation_id"]
    else:
        with db.get_conn(db_path) as conn:
            conv_row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ? AND seller_id = ?",
                (int(conversation_id), seller_id),
            ).fetchone()
            if not conv_row:
                raise PermissionError("Conversation does not belong to this seller.")
            conv = dict(conv_row)

    history = db.get_conversation_messages(conversation_id, seller_id, db_path=db_path)
    state = mem.load_state(conversation_id, seller_id, db_path=db_path)
    intent = detect_intent(message)
    db.add_message(conversation_id, seller_id, "customer", message, intent=intent, db_path=db_path)

    if conv.get("status") == "human_takeover":
        return {
            "conversation_id": conversation_id,
            "reply": None,
            "product_cards": [],
            "suggested_followups": [],
            "human_takeover": True,
            "intent": intent,
            "was_answered": True,
        }

    if intent == "escalation":
        db.update_conversation_status(conversation_id, seller_id, "escalated", assigned_to="seller", db_path=db_path)
        reply = (
            f"Of course — I've connected your chat with the {profile['business_name']} team. "
            "Someone will jump in shortly to help you directly."
        )
        db.add_message(conversation_id, seller_id, "bot", reply, intent="escalation", db_path=db_path)
        db.record_analytics_event(seller_id, "escalation", intent, True, int((time.perf_counter() - t0) * 1000), db_path=db_path)
        return {
            "conversation_id": conversation_id,
            "reply": reply,
            "product_cards": [],
            "suggested_followups": [],
            "intent": "escalation",
            "was_answered": True,
            "human_takeover": False,
        }

    # ── Resolve multi-turn contextual references ─────────────────────────
    ref = mem.resolve_reference(message, state)
    collected_cards: list[dict] = []
    extra_meta: dict = {}
    was_answered = True
    suggested_followups: list[str] = []

    # ── Try Gemini Free-Tier Tool-Calling Engine first (if configured) ───
    provider = ai_service.get_ai_provider()
    gemini_reply = None

    if provider.is_available():
        def _execute_tool(fn_name: str, args: dict) -> dict:
            nonlocal collected_cards, extra_meta
            if fn_name == "search_products":
                sr = rec.search_and_recommend(
                    seller_id,
                    args.get("query", message),
                    db_path=db_path,
                    override_max_price=args.get("max_price"),
                    override_colour=args.get("colour"),
                    override_size=args.get("size"),
                )
                cards = sr["exact_matches"] or sr["alternatives"]
                if cards:
                    collected_cards = cards
                    state["displayed_products"] = cards
                    state["current_product"] = cards[0]
                return sr

            if fn_name == "check_inventory":
                cat = db.get_catalog(db_path=db_path, seller_id=seller_id)
                row = cat[cat["product_id"] == args.get("product_id")]
                if row.empty:
                    return {"found": False}
                p = row.iloc[0].to_dict()
                qty = int(args.get("quantity") or 1)
                return {
                    "found": True,
                    "product_id": p["product_id"],
                    "name": p["name"],
                    "price_inr": int(p["price_inr"]),
                    "stock_qty": int(p["stock_qty"]),
                    "in_stock": int(p["stock_qty"]) >= qty,
                }

            if fn_name == "get_business_policies":
                rag_r = rag_engine.retrieve_knowledge(seller_id, args.get("query", message), top_k=4, db_path=db_path)
                return {"chunks": rag_r["chunks"], "faqs": rag_r["faqs"], "services": rag_r["services"]}

            if fn_name == "create_enquiry":
                eid = db.record_enquiry(
                    seller_id, conversation_id, customer_id, customer_name,
                    args.get("enquiry_type", "general"),
                    {"summary": args.get("summary", message), "raw_message": message},
                    db_path=db_path,
                )
                extra_meta["enquiry_id"] = eid
                return {"enquiry_id": eid, "status": "logged"}

            if fn_name == "initiate_order":
                cat = db.get_catalog(db_path=db_path, seller_id=seller_id)
                pid = args.get("product_id")
                qty = int(args.get("quantity") or 1)
                pay = str(args.get("payment_type", "unknown")).lower()
                row = cat[cat["product_id"] == pid]
                if row.empty:
                    return {"error": "Product not found"}
                p = row.iloc[0]
                if qty <= 0 or qty > config.MAX_ORDER_QTY:
                    return {"error": "Invalid quantity"}
                if int(p["stock_qty"]) < qty:
                    return {"stock_ok": False, "available_stock": int(p["stock_qty"])}
                parsed = {
                    "payment_type": pay,
                    "items": [{
                        "product_id": pid,
                        "product_name": p["name"],
                        "quantity": qty,
                        "unit": p["unit"],
                        "unit_price": int(p["price_inr"]),
                        "line_total": qty * int(p["price_inr"]),
                        "matched": True,
                        "stock_ok": True,
                        "stock_qty": int(p["stock_qty"]),
                    }],
                    "clarifications": [],
                    "order_total": qty * int(p["price_inr"]),
                    "has_invalid_qty": False,
                }
                if profile.get("industry_id") == "wholesale_distributor":
                    dec = make_decision(parsed, customer_id)
                    aid = db.record_decision_audit(
                        customer_id, message, parsed, dec["decision"], dec["risk_score"], dec["reason_codes"], "bot",
                        db_path=db_path, seller_id=seller_id,
                    )
                    extra_meta.update({"audit_id": aid, "decision_result": dec})
                    return {"decision": dec["decision"], "approved_amount": dec["approved_amount"], "reply_hint": dec["reply_message"]}
                eid = db.record_enquiry(
                    seller_id, conversation_id, customer_id, customer_name, "order_request", parsed, db_path=db_path
                )
                extra_meta["enquiry_id"] = eid
                return {"status": "order_logged", "enquiry_id": eid, "order_total": parsed["order_total"]}

            return {"error": f"Unknown tool {fn_name}"}

        sys_prompt = _build_system_prompt(profile, bot_config, state)
        try:
            gemini_reply = provider.generate_with_tools(
                system_instruction=sys_prompt,
                history=history,
                user_message=message,
                tool_declarations=GEMINI_TOOLS,
                tool_executor=_execute_tool,
            )
        except Exception:
            gemini_reply = None

    if gemini_reply:
        reply = gemini_reply
        product_cards = collected_cards
    else:
        # ── Natural Local Conversational Engine (Zero-API / Quota Fallback) ──
        local_out = _local_conversational_turn(
            seller_id, customer_id, customer_name, conversation_id,
            message, profile, bot_config, state, ref, intent, db_path=db_path
        )
        reply = local_out["reply"]
        product_cards = local_out.get("product_cards", [])
        suggested_followups = local_out.get("suggested_followups", [])
        was_answered = local_out.get("was_answered", True)
        extra_meta.update(local_out.get("metadata", {}))

    if product_cards:
        state["displayed_products"] = product_cards
        state["current_product"] = product_cards[0]
    state["current_intent"] = intent
    mem.save_state(conversation_id, seller_id, state, db_path=db_path)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    extra_meta["product_cards"] = product_cards
    extra_meta["suggested_followups"] = suggested_followups

    db.add_message(
        conversation_id,
        seller_id,
        "bot",
        reply,
        intent=intent,
        confidence=1.0 if was_answered else 0.35,
        metadata=extra_meta,
        db_path=db_path,
    )
    db.record_analytics_event(seller_id, "bot_reply", intent, was_answered, elapsed_ms, db_path=db_path)

    summary = f"Intent: {intent} | Last: {message[:85]}"
    db.update_conversation_status(conversation_id, seller_id, "open" if was_answered else "escalated", summary=summary, db_path=db_path)

    return {
        "conversation_id": conversation_id,
        "reply": reply,
        "product_cards": product_cards,
        "suggested_followups": suggested_followups,
        "intent": intent,
        "was_answered": was_answered,
        "metadata": extra_meta,
        "human_takeover": False,
    }


def _build_system_prompt(profile: dict, bot_config: dict, state: dict) -> str:
    return (
        f"{bot_config['system_instructions']}\n"
        f"Business: {profile['business_name']} ({profile['primary_industry']}).\n"
        f"Tone: {bot_config['tone']} | Languages: {bot_config['languages']} | Length: {bot_config['response_length']}.\n"
        f"Current conversation context: {json.dumps({'current_product': state.get('current_product'), 'pending_quantity': state.get('pending_quantity'), 'preferences': state.get('preferences')}, default=str)}\n"
        "Rules:\n"
        "- Speak naturally like a helpful human sales assistant (no robotic phrases).\n"
        "- ALWAYS use the provided tools to check actual catalogue products, stock, prices, and policies.\n"
        "- NEVER invent prices, stock, sizes, colours, or policies.\n"
        "- If a requested colour/size/product is unavailable, explain politely and present the verified alternatives returned by search_products.\n"
    )


def _local_conversational_turn(
    seller_id: str,
    customer_id: str,
    customer_name: str,
    conversation_id: int,
    message: str,
    profile: dict,
    bot_config: dict,
    state: dict,
    ref: dict,
    intent: str,
    db_path: Optional[Path] = None,
) -> dict:
    """
    Natural, context-aware conversational engine when Gemini API key is absent or quota-limited.
    """
    t = message.lower().strip()
    ind_id = profile.get("industry_id", "generic")
    cat_df = db.get_catalog(db_path=db_path, seller_id=seller_id)

    # 1. Greeting / small-talk ("Hey, what do you sell?")
    if re.fullmatch(r"(?:hi|hello|hey|namaste|hii+|hola)[\s!?.]*", t) or re.search(r"\bwhat\s+do\s+you\s+sell\b", t):
        sample_cards = [rec._parse_product_card(r.to_dict(), "exact") for _, r in cat_df.head(3).iterrows()]
        if sample_cards:
            names = ", ".join(c["name"] for c in sample_cards)
            reply = f"Hey! Welcome to {profile['business_name']}. We have {names} and more — what are you looking for today?"
        else:
            reply = f"Hey! Welcome to {profile['business_name']}. How can I help you today?"
        return {
            "reply": apply_tone_and_length(reply, bot_config),
            "product_cards": sample_cards,
            "suggested_followups": ["Show me your bestsellers", "What are your prices?"],
            "was_answered": True,
        }

    # 2. Check if customer is answering a pending clarification (e.g., "mujhe ultratech chahiye" after "20 kg cement")
    if state.get("pending_clarification") and state.get("pending_quantity"):
        # Merge pending quantity + customer's clarification choice
        qty = state["pending_quantity"]
        pay = state.get("pending_payment_type") or "unknown"
        merged_msg = f"{qty} {message}" + (f" {pay}" if pay != "unknown" and pay not in t else "")
        parsed = parse_order(merged_msg, cat_df)
        matched = [i for i in parsed["items"] if i.get("matched")]
        if matched and not parsed["clarifications"]:
            state["pending_clarification"] = None
            state["pending_quantity"] = None
            if ind_id == "wholesale_distributor":
                if parsed["payment_type"] == "unknown":
                    state["pending_quantity"] = qty
                    state["current_product"] = rec._parse_product_card(
                        cat_df[cat_df["product_id"] == matched[0]["product_id"]].iloc[0].to_dict(), "exact"
                    )
                    return {
                        "reply": f"Got it — {qty} {matched[0]['unit']} of {matched[0]['product_name']} (₹{matched[0]['line_total']:,}). Would you like to pay by cash or credit (udhaar)?",
                        "product_cards": [state["current_product"]],
                        "suggested_followups": ["Cash", "Udhaar pe"],
                        "was_answered": True,
                    }
                dec = make_decision(parsed, customer_id)
                aid = db.record_decision_audit(
                    customer_id, merged_msg, parsed, dec["decision"], dec["risk_score"], dec["reason_codes"], "bot",
                    db_path=db_path, seller_id=seller_id,
                )
                return {
                    "reply": apply_tone_and_length(dec["reply_message"], bot_config),
                    "product_cards": [],
                    "was_answered": True,
                    "metadata": {"audit_id": aid, "decision_result": dec},
                }

    # 3. Contextual follow-up on previously displayed products ("second one", "what is its price?", "cheaper ones", "okay I want two")
    if ref.get("explicit_ordinal_hit") and ref.get("referenced_product"):
        p = ref["referenced_product"]
        state["current_product"] = p
        if "price" in t or "cost" in t or "how much" in t or "kitna" in t:
            return {
                "reply": f"The **{p['name']}** is ₹{p['price_inr']:,} per {p['unit']}, and we currently have {p['stock_qty']} in stock.",
                "product_cards": [p],
                "suggested_followups": [f"Order 1 {p['name']}", "Show cheaper options"],
                "was_answered": True,
            }
        if ref.get("extracted_qty"):
            return _handle_contextual_order(
                seller_id, customer_id, customer_name, conversation_id,
                p, ref["extracted_qty"], message, profile, bot_config, state, db_path=db_path
            )
        return {
            "reply": f"Here are the details for **{p['name']}** — ₹{p['price_inr']:,} per {p['unit']} ({p['stock_qty']} available). {p.get('description', '')}",
            "product_cards": [p],
            "suggested_followups": [f"Order 2 {p['name']}", "Check other colours"],
            "was_answered": True,
        }

    # "Okay, I want two" / "make it 5" / "cash" on current_product
    if state.get("current_product") and (ref.get("extracted_qty") or t in {"cash", "udhaar", "udhaar pe", "credit"}):
        p = state["current_product"]
        qty = ref.get("extracted_qty") or state.get("pending_quantity")
        if qty and not any(w in t for w in ["under", "below", "budget"]):
            # Ensure message doesn't name a *different* product
            other_sr = rec.search_and_recommend(seller_id, message, max_results=1, db_path=db_path)
            if not other_sr["exact_matches"] or other_sr["exact_matches"][0]["product_id"] == p["product_id"] or ref.get("is_pronoun_ref"):
                return _handle_contextual_order(
                    seller_id, customer_id, customer_name, conversation_id,
                    p, qty, message, profile, bot_config, state, db_path=db_path
                )

    # "Show me the cheaper ones"
    if ref.get("ask_cheaper") and state.get("displayed_products"):
        sorted_cards = sorted(state["displayed_products"], key=lambda x: x["price_inr"])
        if sorted_cards:
            cheapest = sorted_cards[0]
            return {
                "reply": f"The most affordable option is **{cheapest['name']}** at ₹{cheapest['price_inr']:,}. Here they are sorted from lowest price:",
                "product_cards": sorted_cards,
                "suggested_followups": [f"Tell me about {cheapest['name']}", f"Order 1 {cheapest['name']}"],
                "was_answered": True,
            }

    # 4. Wholesale Distributor Order Flow (Hinglish/Hindi/Punjabi/English)
    if ind_id == "wholesale_distributor" and (any(ch.isdigit() for ch in message) or intent == "order"):
        parsed = parse_order(message, cat_df)
        matched = [i for i in parsed["items"] if i.get("matched")]
        if parsed["clarifications"] and parsed["items"]:
            # Natural clarification + save pending quantity in memory!
            first_item = parsed["items"][0]
            state["pending_quantity"] = first_item["quantity"]
            state["pending_payment_type"] = parsed["payment_type"]
            state["pending_clarification"] = parsed["clarifications"][0]
            sr = rec.search_and_recommend(seller_id, message, max_results=4, db_path=db_path)
            cards = sr["exact_matches"] or sr["alternatives"]
            return {
                "reply": f"Sure! For {first_item['quantity']} {first_item['unit']}, which specific option would you like? You can pick one below and let me know if it's cash or credit.",
                "product_cards": cards,
                "suggested_followups": [c["name"] for c in cards[:3]],
                "was_answered": True,
            }
        if matched:
            if parsed["payment_type"] == "unknown":
                first = matched[0]
                state["pending_quantity"] = first["quantity"]
                state["pending_clarification"] = "payment_type"
                p_card = rec._parse_product_card(cat_df[cat_df["product_id"] == first["product_id"]].iloc[0].to_dict(), "exact")
                return {
                    "reply": f"Got it — {first['quantity']} {first['unit']} of **{first['product_name']}** comes to ₹{first['line_total']:,}. Would you like to pay by cash or credit (udhaar)?",
                    "product_cards": [p_card],
                    "suggested_followups": ["Cash", "Udhaar pe"],
                    "was_answered": True,
                }
            dec = make_decision(parsed, customer_id)
            aid = db.record_decision_audit(
                customer_id, message, parsed, dec["decision"], dec["risk_score"], dec["reason_codes"], "bot",
                db_path=db_path, seller_id=seller_id,
            )
            return {
                "reply": apply_tone_and_length(dec["reply_message"], bot_config),
                "product_cards": [],
                "was_answered": True,
                "metadata": {"audit_id": aid, "decision_result": dec},
            }

    # 5. Manufacturing Bulk / Custom Quotation Enquiry
    if ind_id in {"manufacturing", "textile_manufacturing"} and (intent == "quotation" or re.search(r"\b\d[\d,]{2,}\b", message)):
        sr = rec.search_and_recommend(seller_id, message, max_results=3, db_path=db_path)
        cards = sr["exact_matches"] or sr["alternatives"]
        qty_m = re.search(r"\b(\d[\d,]*)\b", message)
        req_qty = int(qty_m.group(1).replace(",", "")) if qty_m else None
        eid = db.record_enquiry(
            seller_id, conversation_id, customer_id, customer_name, "manufacturing_quotation",
            {"raw_message": message, "requested_qty": req_qty}, db_path=db_path,
        )
        if cards:
            p = cards[0]
            moq = p["specs"].get("moq", "N/A")
            lt = p["specs"].get("lead_time", "Confirmed upon quote")
            reply = (
                f"We can definitely help with that! Based on our **{p['name']}** (indicative ₹{p['price_inr']:,}/{p['unit']}, "
                f"MOQ {moq}, lead time {lt}), I've logged **Quotation Enquiry #{eid}**.\n\n"
                "Could you share your material grade, custom branding details, and target delivery date?"
            )
        else:
            reply = (
                f"I've logged your custom manufacturing request as **Quotation Enquiry #{eid}** for {profile['business_name']}. "
                "Could you share the material specs, dimensions, and target delivery timeline?"
            )
        return {
            "reply": apply_tone_and_length(reply, bot_config),
            "product_cards": cards,
            "was_answered": True,
            "metadata": {"enquiry_id": eid},
        }

    # 6. Policy / FAQ / RAG Knowledge Lookup
    rag_res = rag_engine.retrieve_knowledge(seller_id, message, top_k=4, db_path=db_path)
    if intent == "policy_enquiry" or rag_res["faqs"] or rag_res["chunks"]:
        if rag_res["faqs"] or rag_res["chunks"]:
            parts = []
            for f in rag_res["faqs"][:2]:
                parts.append(f"**{f.get('q', '')}**\n{f.get('a', '')}")
            for ch in rag_res["chunks"][:2]:
                parts.append(ch["content"])
            return {
                "reply": apply_tone_and_length("\n\n".join(parts), bot_config),
                "product_cards": [],
                "was_answered": True,
            }

    # 7. Hybrid Product Search + Smart Alternative Recommendations
    sr = rec.search_and_recommend(seller_id, message, max_results=4, db_path=db_path)
    exact = sr["exact_matches"]
    alts = sr["alternatives"]
    missing = sr["missing_attributes"]

    if exact:
        if len(exact) == 1:
            p = exact[0]
            reply = (
                f"Yes! We have **{p['name']}** available at ₹{p['price_inr']:,} per {p['unit']} "
                f"({p['stock_qty']} in stock)."
            )
            if p["colours"]:
                reply += f" Available colours: {p['colours']}."
            if p["sizes"]:
                reply += f" Sizes: {p['sizes']}."
        else:
            reply = f"Here are {len(exact)} matching options from {profile['business_name']}:"
        return {
            "reply": apply_tone_and_length(reply, bot_config),
            "product_cards": exact,
            "suggested_followups": ["Show me the cheaper ones", f"Order 1 {exact[0]['name']}"],
            "was_answered": True,
        }

    if alts:
        miss_desc = []
        if missing.get("colour"):
            miss_desc.append(f"in **{missing['colour']}**")
        if missing.get("size"):
            miss_desc.append(f"in size **{missing['size']}**")
        if missing.get("max_price"):
            miss_desc.append(f"under ₹{missing['max_price']:,}")
        miss_str = " ".join(miss_desc)
        if miss_str:
            reply = (
                f"We don't have that exact option {miss_str} right now, "
                f"but here are the closest available alternatives from {profile['business_name']}:"
            )
        else:
            reply = "I didn't find an exact match, but these available options might work well for you:"
        return {
            "reply": apply_tone_and_length(reply, bot_config),
            "product_cards": alts,
            "suggested_followups": [f"What is the price of {alts[0]['name']}?", "Show more details"],
            "was_answered": True,
        }

    # 8. Honest grounded fallback (never invent unavailable info)
    return {
        "reply": (
            f"I checked {profile['business_name']}'s catalogue and knowledge base, and I don't have verified information on that right now. "
            "Could you tell me a bit more about what you're looking for, or would you like me to connect you with the owner?"
        ),
        "product_cards": [],
        "suggested_followups": ["Show available products", "Speak to the owner"],
        "was_answered": False,
    }


def _handle_contextual_order(
    seller_id: str,
    customer_id: str,
    customer_name: str,
    conversation_id: int,
    product_card: dict,
    qty: int,
    message: str,
    profile: dict,
    bot_config: dict,
    state: dict,
    db_path: Optional[Path] = None,
) -> dict:
    if qty <= 0 or qty > config.MAX_ORDER_QTY:
        return {"reply": f"Please choose a quantity between 1 and {config.MAX_ORDER_QTY:,}.", "product_cards": [product_card], "was_answered": True}
    if qty > product_card["stock_qty"]:
        return {
            "reply": f"We currently only have {product_card['stock_qty']} {product_card['unit']} of **{product_card['name']}** in stock. Would you like to order {product_card['stock_qty']} instead?",
            "product_cards": [product_card],
            "was_answered": True,
        }
    total = qty * product_card["price_inr"]
    if profile.get("industry_id") == "wholesale_distributor":
        pay = "credit" if any(w in message.lower() for w in ["udhaar", "udhar", "credit"]) else ("cash" if "cash" in message.lower() else "unknown")
        if pay == "unknown":
            state["pending_quantity"] = qty
            return {
                "reply": f"Got it — {qty} {product_card['unit']} of **{product_card['name']}** comes to ₹{total:,}. Would you like to pay by cash or credit (udhaar)?",
                "product_cards": [product_card],
                "suggested_followups": ["Cash", "Udhaar pe"],
                "was_answered": True,
            }
        parsed = {
            "payment_type": pay,
            "items": [{
                "product_id": product_card["product_id"],
                "product_name": product_card["name"],
                "quantity": qty,
                "unit": product_card["unit"],
                "unit_price": product_card["price_inr"],
                "line_total": total,
                "matched": True,
                "stock_ok": True,
                "stock_qty": product_card["stock_qty"],
            }],
            "clarifications": [],
            "order_total": total,
            "has_invalid_qty": False,
        }
        dec = make_decision(parsed, customer_id)
        aid = db.record_decision_audit(
            customer_id, message, parsed, dec["decision"], dec["risk_score"], dec["reason_codes"], "bot",
            db_path=db_path, seller_id=seller_id,
        )
        state["pending_quantity"] = None
        return {"reply": dec["reply_message"], "product_cards": [product_card], "was_answered": True, "metadata": {"audit_id": aid, "decision_result": dec}}

    eid = db.record_enquiry(
        seller_id, conversation_id, customer_id, customer_name, "order_request",
        {"product_id": product_card["product_id"], "product_name": product_card["name"], "quantity": qty, "total_inr": total},
        db_path=db_path,
    )
    state["pending_quantity"] = None
    return {
        "reply": f"Awesome! I've noted your order for **{qty} × {product_card['name']}** (Total: ₹{total:,}, Reference #{eid}). Please share your delivery details to confirm!",
        "product_cards": [product_card],
        "was_answered": True,
        "metadata": {"enquiry_id": eid},
    }

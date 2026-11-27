"""
onboarding.py – Intelligent Industry Detection, Clarification & Dynamic Bot Configurator.

Classifies any natural-language business description into its primary industry,
business model, workflows, terminology, and dynamic product/service fields.
Supports 20+ industries plus dynamic custom classification for uncommon businesses.
"""

import json
import os
import re
import urllib.request
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db

# Rich industry templates (used for semantic matching & dynamic capability seeding,
# never hard-restricting the seller to only these 20).
INDUSTRY_CATALOG = {
    "clothing_fashion": {
        "name": "Clothing & Fashion Brand",
        "category": "Apparel & Fashion",
        "avatar": "👕",
        "keywords": "clothing fashion apparel shirt t-shirt hoodie jeans dress kurti saree wear collection size chart fabric cotton xl l m s colour color exchange return",
        "terminology": ["collections", "sizes", "colours", "size chart", "fabric", "fit", "exchange", "returns", "shipping"],
        "workflows": ["clothing_catalogue_enquiry", "size_colour_availability", "returns_shipping_policy", "order_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "sizes", "colours", "fabric", "description"],
        "suggested_questions": [
            "Do you have oversized black T-shirts in XL?",
            "What sizes and colours are available in hoodies?",
            "What is your return and exchange policy?",
        ],
    },
    "textile_manufacturing": {
        "name": "Textile Manufacturing",
        "category": "Textile & Garment Production",
        "avatar": "🧵",
        "keywords": "textile fabric yarn weaving dyeing knitting gsm cotton polyester roll loom bulk meter garment factory",
        "terminology": ["GSM", "fabric roll", "yarn", "dyeing", "MOQ", "lead time", "sampling", "bulk pricing"],
        "workflows": ["manufacturing_quotation", "moq_and_capacity", "spec_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "moq", "gsm_or_spec", "lead_time", "description"],
        "suggested_questions": [
            "What is your MOQ for custom cotton fabric rolls?",
            "What GSM options and lead times do you offer?",
        ],
    },
    "manufacturing": {
        "name": "Manufacturing Company",
        "category": "Industrial & Custom Manufacturing",
        "avatar": "🏭",
        "keywords": "manufacture manufacturing factory oem odm custom bottles packaging plastic metal cnc molding production capacity moq bulk raw material lead time quotation",
        "terminology": ["MOQ", "production capacity", "raw materials", "lead time", "custom tooling", "bulk pricing", "quotation", "delivery schedule"],
        "workflows": ["manufacturing_quotation", "moq_and_capacity", "spec_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "moq", "specifications", "lead_time", "customisation"],
        "suggested_questions": [
            "Can you manufacture 5,000 customised units?",
            "What is your minimum order quantity (MOQ) and lead time?",
            "Do you offer bulk pricing and custom specifications?",
        ],
    },
    "wholesale_distributor": {
        "name": "Wholesale Distribution",
        "category": "B2B Trade & Supply",
        "avatar": "🏗️",
        "keywords": "wholesale distributor distribution bulk supply dealer trader godown cement steel sand hardware kirana fmcg udhaar credit limit dispatch",
        "terminology": ["udhaar", "credit limit", "bulk order", "dispatch", "godown", "unit price", "stock"],
        "workflows": ["hinglish_order_parsing", "credit_risk_scoring", "shap_explanation", "stock_reservation"],
        "product_fields": ["name", "unit", "price_inr", "stock_qty", "aliases", "category"],
        "suggested_questions": [
            "bhai 20 bag ultratech cement aur 10 bag chuna bhej do udhaar pe",
            "What is the current stock and rate?",
            "What payment methods and credit terms do you support?",
        ],
    },
    "retail_store": {
        "name": "Retail Store",
        "category": "Retail & Consumer Goods",
        "avatar": "🏬",
        "keywords": "retail shop store supermarket mart kirana local store walk-in billing delivery home delivery",
        "terminology": ["store hours", "availability", "price", "home delivery", "offers"],
        "workflows": ["product_enquiry", "availability_check", "order_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "variants", "description"],
        "suggested_questions": ["Is this item currently in stock?", "Do you offer home delivery?"],
    },
    "electronics": {
        "name": "Electronics Business",
        "category": "Electronics & Appliances",
        "avatar": "🔌",
        "keywords": "electronics mobile laptop phone charger gadget appliance tv led speaker warranty repair specification model",
        "terminology": ["warranty", "specifications", "model", "compatibility", "service centre"],
        "workflows": ["product_enquiry", "spec_enquiry", "warranty_support"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "specifications", "warranty", "description"],
        "suggested_questions": ["What are the specifications and warranty?", "Is this model in stock?"],
    },
    "furniture": {
        "name": "Furniture Business",
        "category": "Home & Office Furniture",
        "avatar": "🛋️",
        "keywords": "furniture sofa bed table chair wardrobe wood teak engineered custom dimensions assembly delivery",
        "terminology": ["dimensions", "material", "finish", "assembly", "delivery"],
        "workflows": ["product_enquiry", "custom_quote", "delivery_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "dimensions", "material", "colours"],
        "suggested_questions": ["What are the dimensions and wood material?", "Do you do custom sizes?"],
    },
    "construction": {
        "name": "Construction Company",
        "category": "Construction & Contracting",
        "avatar": "👷",
        "keywords": "construction builder contractor civil renovation architecture turnkey project site quotation",
        "terminology": ["project quote", "site visit", "timeline", "BOQ", "materials"],
        "workflows": ["service_enquiry", "project_quotation"],
        "product_fields": ["name", "category", "price_inr", "specifications", "description"],
        "suggested_questions": ["Can we schedule a site visit for a quote?", "What services do you cover?"],
    },
    "real_estate": {
        "name": "Real Estate Business",
        "category": "Property & Real Estate",
        "avatar": "🏢",
        "keywords": "real estate property flat apartment plot commercial rent lease buy sell bhk sqft site visit",
        "terminology": ["carpet area", "BHK", "possession", "site visit", "RERA", "pricing"],
        "workflows": ["property_enquiry", "site_visit_booking"],
        "product_fields": ["name", "category", "price_inr", "location", "specifications", "description"],
        "suggested_questions": ["What properties are available?", "Can I book a site visit?"],
    },
    "food_beverage": {
        "name": "Food & Beverage Business",
        "category": "Food, Cafe & Catering",
        "avatar": "🍽️",
        "keywords": "food restaurant cafe bakery catering menu snacks sweets tiffin beverage orderveg non-veg delivery",
        "terminology": ["menu", "ingredients", "allergens", "catering", "delivery time"],
        "workflows": ["menu_enquiry", "order_enquiry", "catering_quote"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "variants", "description"],
        "suggested_questions": ["What is on today's menu?", "Do you take bulk catering orders?"],
    },
    "beauty_cosmetics": {
        "name": "Beauty & Cosmetics",
        "category": "Skincare, Makeup & Personal Care",
        "avatar": "💄",
        "keywords": "beauty cosmetics skincare makeup serum cream lipstick haircare salon skin type ingredients shades",
        "terminology": ["skin type", "shades", "ingredients", "cruelty-free", "usage"],
        "workflows": ["product_enquiry", "recommendation_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "shades_or_variants", "ingredients", "description"],
        "suggested_questions": ["Which product suits oily/sensitive skin?", "What shades are in stock?"],
    },
    "healthcare": {
        "name": "Healthcare Service",
        "category": "Clinic, Pharmacy & Wellness",
        "avatar": "🩺",
        "keywords": "healthcare clinic doctor dental pharmacy lab test diagnostic appointment consultation medicine",
        "terminology": ["appointments", "timings", "specialists", "consultation fee", "reports"],
        "workflows": ["service_enquiry", "appointment_enquiry"],
        "product_fields": ["name", "category", "price_inr", "timings", "description"],
        "suggested_questions": ["What are your clinic timings and consultation fees?", "How do I book an appointment?"],
    },
    "education": {
        "name": "Educational Institution",
        "category": "Coaching, Courses & Training",
        "avatar": "🎓",
        "keywords": "education coaching institute school college course training batch fees syllabus admission online",
        "terminology": ["courses", "batch timings", "fees", "syllabus", "admissions"],
        "workflows": ["course_enquiry", "admission_enquiry"],
        "product_fields": ["name", "category", "price_inr", "duration", "description"],
        "suggested_questions": ["What courses and batch timings are available?", "What is the fee structure?"],
    },
    "automobile": {
        "name": "Automobile Business",
        "category": "Vehicles, Spares & Service",
        "avatar": "🚗",
        "keywords": "automobile car bike vehicle spare parts servicing garage tyre battery dealership test drive",
        "terminology": ["vehicle model", "spare parts", "servicing", "warranty", "pricing"],
        "workflows": ["product_enquiry", "service_booking"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "compatibility", "description"],
        "suggested_questions": ["Do you have spare parts for my vehicle model?", "How do I book a service?"],
    },
    "logistics": {
        "name": "Logistics & Transportation",
        "category": "Freight, Courier & Supply Chain",
        "avatar": "🚚",
        "keywords": "logistics transport freight courier shipping fleet cargo tracking warehouse delivery rates",
        "terminology": ["freight rates", "transit time", "serviceable pin codes", "tracking", "FTL/PTL"],
        "workflows": ["service_enquiry", "shipping_quote"],
        "product_fields": ["name", "category", "price_inr", "sla", "description"],
        "suggested_questions": ["What are your shipping rates and transit times?", "Which cities do you cover?"],
    },
    "digital_agency": {
        "name": "Digital Agency",
        "category": "Marketing, Design & Branding",
        "avatar": "📣",
        "keywords": "digital agency marketing seo social media ads branding design content video campaign retainer",
        "terminology": ["retainer", "deliverables", "campaign", "timeline", "portfolio"],
        "workflows": ["service_enquiry", "proposal_enquiry"],
        "product_fields": ["name", "category", "price_inr", "deliverables", "description"],
        "suggested_questions": ["What digital marketing packages do you offer?", "How can we start a project?"],
    },
    "it_software": {
        "name": "IT & Software Company",
        "category": "SaaS, Web & App Development",
        "avatar": "💻",
        "keywords": "software it saas web app development cloud ai api integration maintenance support pricing plans",
        "terminology": ["plans", "SLA", "integrations", "tech stack", "demo", "onboarding"],
        "workflows": ["service_enquiry", "demo_enquiry"],
        "product_fields": ["name", "category", "price_inr", "sla", "description"],
        "suggested_questions": ["What pricing plans or services do you offer?", "Can I book a product demo?"],
    },
    "b2b_services": {
        "name": "B2B Service Provider",
        "category": "Consulting, Legal, Accounting & Ops",
        "avatar": "💼",
        "keywords": "b2b consulting accounting tax gst audit legal hr staffing facility management compliance",
        "terminology": ["retainer", "scope", "SLA", "compliance", "consultation"],
        "workflows": ["service_enquiry", "consultation_booking"],
        "product_fields": ["name", "category", "price_inr", "sla", "description"],
        "suggested_questions": ["What services do you provide for businesses?", "What are your consultation charges?"],
    },
    "ecommerce": {
        "name": "E-Commerce Business",
        "category": "Online D2C & Marketplace",
        "avatar": "🛒",
        "keywords": "ecommerce e-commerce d2c online store shipping cod tracking returns refund catalog",
        "terminology": ["shipping", "COD", "order tracking", "returns", "discounts"],
        "workflows": ["product_enquiry", "returns_shipping_policy", "order_enquiry"],
        "product_fields": ["name", "category", "price_inr", "stock_qty", "variants", "description"],
        "suggested_questions": ["Do you offer Cash on Delivery?", "What is your return & shipping policy?"],
    },
}


def classify_business(answers: dict) -> dict:
    """
    Analyse natural-language onboarding answers and classify the business.
    Uses Gemini API if GEMINI_API_KEY is set, else TF-IDF + keyword semantic matcher.
    Returns classification dict; sets needs_clarification=True if description is too vague.
    """
    combined_text = " ".join(
        str(answers.get(k, "")).strip()
        for k in ["business_name", "description", "industry_hint", "products_summary", "target_audience", "operations_summary", "common_questions", "bot_tasks"]
    ).strip()

    if len(combined_text) < 15:
        return {
            "needs_clarification": True,
            "clarification_question": "Your description is very brief. Could you describe what products or services you sell and who your typical customers are?",
        }

    # Optional LLM classification if GEMINI_API_KEY is configured
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            llm_res = _classify_with_gemini(answers, api_key)
            if llm_res:
                return llm_res
        except Exception:
            pass

    # Offline TF-IDF semantic classification across all industry templates
    ids = list(INDUSTRY_CATALOG.keys())
    corpus = [INDUSTRY_CATALOG[k]["name"] + " " + INDUSTRY_CATALOG[k]["category"] + " " + INDUSTRY_CATALOG[k]["keywords"] for k in ids]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(corpus + [combined_text.lower()])
    sims = cosine_similarity(mat[-1], mat[:-1]).flatten()

    ranked = sorted(zip(ids, sims), key=lambda x: -x[1])
    top_id, top_score = ranked[0]
    second_id, second_score = ranked[1]

    hint = str(answers.get("industry_hint", "")).strip()

    # If the description has almost zero signal and no explicit industry hint, ask for clarification
    if top_score < 0.04 and len(hint) < 3:
        return {
            "needs_clarification": True,
            "clarification_question": (
                "I want to configure your assistant accurately, but I'm not fully certain of your industry yet. "
                "Do you mainly sell physical products (retail/wholesale/brand), manufacture custom goods, or provide services?"
            ),
        }

    # If top score is very low even with a hint, dynamically create a custom industry profile
    if top_score < 0.05 and hint:
        custom_id = "custom_" + re.sub(r"[^a-z0-9]+", "_", hint.lower()).strip("_")[:30]
        return {
            "needs_clarification": False,
            "industry_id": custom_id,
            "name": hint.title(),
            "category": hint.title(),
            "business_model": _infer_business_model(combined_text),
            "avatar": "✨",
            "terminology": [w for w in re.findall(r"[a-zA-Z]{4,}", answers.get("products_summary", ""))[:8]],
            "workflows": ["product_enquiry", "service_enquiry", "custom_quote"],
            "product_fields": ["name", "category", "price_inr", "stock_qty", "specifications", "description"],
            "suggested_questions": [
                f"What products or services does {answers.get('business_name', 'your business')} offer?",
                "What are your prices and availability?",
            ],
            "confidence": round(float(top_score), 3),
        }

    tpl = INDUSTRY_CATALOG[top_id]
    return {
        "needs_clarification": False,
        "industry_id": top_id,
        "name": tpl["name"],
        "category": tpl["category"],
        "business_model": _infer_business_model(combined_text),
        "avatar": tpl["avatar"],
        "terminology": tpl["terminology"],
        "workflows": tpl["workflows"],
        "product_fields": tpl["product_fields"],
        "suggested_questions": tpl["suggested_questions"],
        "confidence": round(float(top_score), 3),
        "runner_up": INDUSTRY_CATALOG[second_id]["name"],
    }


def _infer_business_model(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ["wholesale", "bulk", "dealer", "distributor", "b2b", "oem", "manufactur"]):
        return "B2B / Bulk & Trade"
    if any(w in t for w in ["service", "consulting", "agency", "clinic", "repair", "course", "saas"]):
        return "Service / Consultation"
    if any(w in t for w in ["online", "d2c", "ecommerce", "website"]):
        return "D2C / E-Commerce"
    return "B2C / Retail & Direct"


def _classify_with_gemini(answers: dict, api_key: str) -> Optional[dict]:
    prompt = (
        "Classify this business into JSON with keys: "
        '{"needs_clarification": bool, "clarification_question": str, "industry_id": str, '
        '"name": str, "category": str, "business_model": str, "avatar": str, '
        '"terminology": [str], "workflows": [str], "product_fields": [str], "suggested_questions": [str]}.\n'
        f"Known industry_ids if matching: {', '.join(INDUSTRY_CATALOG.keys())}.\n"
        f"Business details: {json.dumps(answers)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["candidates"][0]["content"]["parts"][0]["text"]
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    res = json.loads(m.group(0))
    res.setdefault("confidence", 0.9)
    return res


def generate_bot_config(classification: dict, answers: dict) -> tuple[dict, dict, dict, str]:
    """
    Build structured industry_data, profile_data, bot_data, and personalised onboarding message.
    """
    bname = answers.get("business_name", "Our Business").strip()
    ind_name = classification["name"]
    ind_id = classification["industry_id"]

    industry_data = {
        "industry_id": ind_id,
        "name": ind_name,
        "category": classification["category"],
        "terminology": classification.get("terminology", []),
        "workflows": classification.get("workflows", []),
        "product_fields": classification.get("product_fields", ["name", "category", "price_inr", "stock_qty", "description"]),
    }

    profile_data = {
        "business_name": bname,
        "description": answers.get("description", "").strip(),
        "primary_industry": ind_name,
        "business_category": classification["category"],
        "business_model": classification.get("business_model", "B2C / Direct"),
        "products_summary": answers.get("products_summary", "").strip(),
        "target_audience": answers.get("target_audience", "").strip(),
        "operations_summary": answers.get("operations_summary", "").strip(),
        "common_questions": answers.get("common_questions", "").strip(),
        "bot_tasks": answers.get("bot_tasks", "").strip(),
        "onboarding_answers": answers,
    }

    bot_name = f"{bname.split()[0]} Assistant"
    welcome_msg = (
        f"Hello! Welcome to {bname}.\n\n"
        f"I'm {bot_name}, your AI assistant. I can help you explore our products, understand our services, "
        f"check availability, get pricing information and answer your questions.\n\n"
        f"How can I help you today?"
    )

    terms_str = ", ".join(classification.get("terminology", [])[:6])
    sys_instr = (
        f"You are {bot_name}, the dedicated AI assistant for {bname} ({ind_name} - {classification['category']}). "
        f"Business overview: {profile_data['description']}. "
        f"Products/Services offered: {profile_data['products_summary']}. "
        f"Target customers: {profile_data['target_audience']}. "
        f"Key domain concepts to understand: {terms_str}. "
        f"Primary tasks: {profile_data['bot_tasks'] or 'Answer customer enquiries accurately using only verified business knowledge and catalogue data.'} "
        f"NEVER invent prices, stock availability, policies, or delivery promises not present in retrieved facts."
    )

    bot_data = {
        "bot_name": bot_name,
        "avatar_emoji": classification.get("avatar", "🤖"),
        "logo_url": "",
        "welcome_message": welcome_msg,
        "tone": "Friendly & Professional",
        "languages": "English, Hinglish",
        "response_length": "Balanced",
        "system_instructions": sys_instr,
        "faqs": [],
        "support_instructions": "If a customer asks for unavailable details or human help, escalate politely to the business owner.",
        "suggested_questions": classification.get("suggested_questions", []),
    }

    onboarding_msg = (
        f"Your **{ind_name}** assistant for **{bname}** is ready for configuration! "
        f"I've prepared your AI assistant to handle {', '.join(classification.get('terminology', ['enquiries', 'pricing'])[:5])}.\n\n"
        f"You can now add your product/service catalogue and upload business policies in the Knowledge tab to make your assistant even smarter."
    )

    return profile_data, industry_data, bot_data, onboarding_msg

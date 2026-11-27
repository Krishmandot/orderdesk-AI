"""
recommendation_engine.py – Hybrid Semantic + Attribute Product Search & Smart Alternatives.

Combines:
  - Structured attribute parsing (colour, size, budget/max_price, use-case)
  - Character + word TF-IDF semantic similarity & rapidfuzz typo tolerance
  - Ranked alternative recommendations when exact product/colour/size/budget is unavailable

Every returned product card is 100% grounded in the seller's SQLite `products` table.
"""

import json
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db

COLOURS = {
    "black", "white", "blue", "navy", "red", "green", "grey", "gray",
    "pink", "beige", "olive", "brown", "yellow", "orange", "maroon", "purple",
}
SIZES = {"xs", "s", "m", "l", "xl", "xxl", "2xl", "3xl", "small", "medium", "large", "oversized"}

USE_CASE_EXPANSIONS = {
    "winter": "hoodie sweatshirt jacket fleece warm pullover sweater",
    "summer": "t-shirt tshirt tee cotton shorts light breathable",
    "running": "sports running athletic sneakers jogging trainers shoes",
    "gym": "sports athletic activewear training joggers shoes",
    "formal": "shirt trouser blazer formal office",
    "waterproof": "waterproof tank pipe sealant pvc",
    "roof": "roof sheet gi chhat waterproof",
}


def extract_query_attributes(query: str) -> dict:
    t = query.lower()
    tokens = set(re.findall(r"[a-z0-9]+", t))
    colours = sorted(tokens & COLOURS)
    sizes = sorted(tokens & SIZES)

    max_price = None
    m_price = re.search(r"(?:under|below|less\s+than|within|budget|max|upto|up\s+to)\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*)", t)
    if m_price:
        max_price = int(m_price.group(1).replace(",", ""))

    expanded_terms = []
    for k, exp in USE_CASE_EXPANSIONS.items():
        if k in tokens:
            expanded_terms.append(exp)

    return {
        "colours": colours,
        "sizes": sizes,
        "max_price": max_price,
        "expanded_query": (query + " " + " ".join(expanded_terms)).strip(),
    }


def _parse_product_card(row: dict, match_type: str = "exact", reason: str = "") -> dict:
    variants = json.loads(row.get("variants_json") or "{}")
    specs = json.loads(row.get("specs_json") or "{}")
    return {
        "product_id": row["product_id"],
        "name": row["name"],
        "category": row.get("category", "General"),
        "price_inr": int(row["price_inr"]),
        "unit": row.get("unit", "piece"),
        "stock_qty": int(row["stock_qty"]),
        "in_stock": int(row["stock_qty"]) > 0,
        "description": row.get("description", ""),
        "image_url": row.get("image_url", ""),
        "colours": str(variants.get("colours", "")),
        "sizes": str(variants.get("sizes", "")),
        "specs": specs,
        "aliases": row.get("aliases", ""),
        "match_type": match_type,
        "reason": reason,
    }


def search_and_recommend(
    seller_id: str,
    query: str,
    max_results: int = 4,
    db_path: Optional[Path] = None,
    override_max_price: Optional[int] = None,
    override_colour: Optional[str] = None,
    override_size: Optional[str] = None,
) -> dict:
    """
    Hybrid search + smart alternative recommendation strictly within `seller_id`'s catalogue.
    Returns:
      {
        "exact_matches": [card, ...],
        "alternatives": [card, ...],
        "missing_attributes": {"colour": str|None, "size": str|None, "max_price": int|None},
        "attributes": {...},
      }
    """
    cat_df = db.get_catalog(db_path=db_path, seller_id=seller_id)
    attrs = extract_query_attributes(query)
    if override_max_price is not None:
        attrs["max_price"] = override_max_price
    if override_colour:
        attrs["colours"] = [override_colour.lower()]
    if override_size:
        attrs["sizes"] = [override_size.lower()]

    if cat_df.empty:
        return {"exact_matches": [], "alternatives": [], "missing_attributes": {}, "attributes": attrs}

    rows = [r.to_dict() for _, r in cat_df.iterrows()]
    doc_texts = [
        f"{r['name']} {r['category']} {r['aliases']} {r['description']} {r.get('variants_json', '')} {r.get('specs_json', '')}".lower()
        for r in rows
    ]

    # Hybrid semantic score: word TF-IDF + char_wb TF-IDF (typo tolerance) + rapidfuzz
    q_exp = attrs["expanded_query"].lower()
    try:
        w_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        w_mat = w_vec.fit_transform(doc_texts + [q_exp])
        w_sims = cosine_similarity(w_mat[-1], w_mat[:-1]).flatten()
    except ValueError:
        w_sims = [0.0] * len(rows)

    try:
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        c_mat = c_vec.fit_transform(doc_texts + [q_exp])
        c_sims = cosine_similarity(c_mat[-1], c_mat[:-1]).flatten()
    except ValueError:
        c_sims = [0.0] * len(rows)

    scored = []
    req_colours = set(attrs["colours"])
    req_sizes = set(attrs["sizes"])
    max_price = attrs["max_price"]

    for idx, r in enumerate(rows):
        variants = json.loads(r.get("variants_json") or "{}")
        prod_colours = {c.strip().lower() for c in str(variants.get("colours", "")).split(",") if c.strip()}
        prod_sizes = {s.strip().lower() for s in str(variants.get("sizes", "")).split(",") if s.strip()}
        # Also detect colour/size in product name
        name_tokens = set(re.findall(r"[a-z0-9]+", r["name"].lower()))
        prod_colours |= (name_tokens & COLOURS)
        prod_sizes |= (name_tokens & SIZES)

        fuzzy = fuzz.token_set_ratio(q_exp, f"{r['name']} {r['aliases']} {r['category']}".lower()) / 100.0
        sem_score = 0.45 * float(w_sims[idx]) + 0.30 * float(c_sims[idx]) + 0.25 * fuzzy

        colour_ok = (not req_colours) or bool(req_colours & prod_colours)
        size_ok = (not req_sizes) or bool(req_sizes & prod_sizes)
        price_ok = (max_price is None) or (int(r["price_inr"]) <= max_price)
        in_stock = int(r["stock_qty"]) > 0

        # Boost exact attribute & stock matches
        rank_score = sem_score
        if colour_ok and req_colours:
            rank_score += 0.20
        if size_ok and req_sizes:
            rank_score += 0.18
        if price_ok and max_price is not None:
            rank_score += 0.15
        if in_stock:
            rank_score += 0.10

        scored.append({
            "row": r,
            "sem_score": sem_score,
            "rank_score": rank_score,
            "colour_ok": colour_ok,
            "size_ok": size_ok,
            "price_ok": price_ok,
            "in_stock": in_stock,
            "prod_colours": prod_colours,
            "prod_sizes": prod_sizes,
        })

    scored.sort(key=lambda x: -x["rank_score"])

    # Filter out totally unrelated items (sem_score < 0.16 unless user gave only a budget/colour)
    min_sem = 0.08 if (max_price is not None or req_colours or req_sizes) else 0.16
    relevant = [s for s in scored if s["sem_score"] >= min_sem]

    exact_matches = []
    alternatives = []

    for s in relevant:
        r = s["row"]
        if s["in_stock"] and s["colour_ok"] and s["size_ok"] and s["price_ok"]:
            exact_matches.append(_parse_product_card(r, "exact", "Matches your request and is in stock."))
        else:
            reasons = []
            mtype = "similar_product"
            if not s["in_stock"]:
                reasons.append("Currently out of stock")
                mtype = "out_of_stock"
            if not s["colour_ok"] and req_colours:
                avail_c = ", ".join(c.title() for c in sorted(s["prod_colours"])) or "other colours"
                reasons.append(f"Requested colour not available; available in {avail_c}")
                mtype = "colour_alternative"
            if not s["size_ok"] and req_sizes:
                avail_s = ", ".join(sz.upper() for sz in sorted(s["prod_sizes"])) or "other sizes"
                reasons.append(f"Requested size not available; available in {avail_s}")
                mtype = "size_alternative"
            if not s["price_ok"] and max_price is not None:
                diff = int(r["price_inr"]) - max_price
                if diff <= max(300, int(max_price * 0.35)):
                    reasons.append(f"Slightly above ₹{max_price:,} budget (₹{int(r['price_inr']):,})")
                    mtype = "budget_alternative"
                else:
                    continue
            if not reasons:
                reasons.append("Similar available option from our catalogue")
            if s["in_stock"]:
                alternatives.append(_parse_product_card(r, mtype, "; ".join(reasons)))

    # If exact matches exist, still include top budget/similar alternatives only if exact < 2
    exact_matches = exact_matches[:max_results]
    alternatives = alternatives[:max_results]

    missing_attrs = {
        "colour": (", ".join(c.title() for c in req_colours) if req_colours and not exact_matches else None),
        "size": (", ".join(sz.upper() for sz in req_sizes) if req_sizes and not exact_matches else None),
        "max_price": (max_price if max_price is not None and not exact_matches else None),
    }

    return {
        "exact_matches": exact_matches,
        "alternatives": alternatives,
        "missing_attributes": missing_attrs,
        "attributes": attrs,
    }

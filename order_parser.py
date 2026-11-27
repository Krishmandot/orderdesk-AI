"""
order_parser.py – Parses informal Hinglish, English, Hindi (Devanagari), and
Punjabi (Gurmukhi) order messages into structured order dicts.

Supports:
  - Qty before or after product ("20 bag cement", "cement - 20 bag", "cement x20")
  - Multi-line / bulleted / numbered WhatsApp lists ("1) 20 bag cement\n2) 10 chuna")
  - English & Hindi number words ("two", "five", "bees", "tees") + Devanagari/Gurmukhi
  - Negation-aware payment detection ("udhaar nahi, cash denge" -> cash)
  - Guards against phone numbers, dates, prices (₹500 / Rs 500), list bullets (1)),
    negative numbers (-5), scientific notation (1e6), and product specs (10mm, 1000L tank)
  - Optional free-tier Gemini API fallback (parse_order_llm) when GEMINI_API_KEY is set
"""

import json
import os
import re
import urllib.request
from typing import Optional

import pandas as pd
from rapidfuzz import fuzz, process

import config

# ── Script normalization (Devanagari & Gurmukhi -> Hinglish/ASCII) ───────
_DIGIT_TRANS = str.maketrans("०१२३४५६७८९੦੧੨੩੪੫੬੭੮੯", "01234567890123456789")

_MULTISCRIPT_MAP = {
    # Hindi (Devanagari)
    "एक": "ek", "दो": "do", "तीन": "teen", "चार": "chaar", "पांच": "paanch",
    "पाँच": "paanch", "दस": "das", "बीस": "bees", "तीस": "tees",
    "चालीस": "chalis", "पचास": "pachaas", "सौ": "sau",
    "बोरी": "bag", "बोरियां": "bag", "बोरा": "bag", "किलो": "kg",
    "टन": "ton", "पीस": "piece", "मीटर": "meter", "लीटर": "litre",
    "उधार": "udhaar", "नकद": "cash", "कैश": "cash", "नहीं": "nahi",
    "और": "aur", "भेज दो": "bhejdo", "चाहिए": "chahiye", "भाई": "bhai",
    "सीमेंट": "cement", "चूना": "chuna", "सरिया": "sariya", "रेत": "sand",
    "बालू": "sand", "ईंट": "brick", "बजरी": "kankar", "पुट्टी": "putty",
    "टाइल": "tile", "पाइप": "pipe", "टंकी": "tank",
    # Punjabi (Gurmukhi)
    "ਇੱਕ": "ek", "ਦੋ": "do", "ਤਿੰਨ": "teen", "ਚਾਰ": "chaar", "ਪੰਜ": "paanch",
    "ਦਸ": "das", "ਵੀਹ": "bees", "ਤੀਹ": "tees", "ਚਾਲੀ": "chalis",
    "ਪੰਜਾਹ": "pachaas", "ਸੌ": "sau",
    "ਬੋਰੀ": "bag", "ਬੋਰੀਆਂ": "bag", "ਕਿਲੋ": "kg", "ਟਨ": "ton",
    "ਪੀਸ": "piece", "ਮੀਟਰ": "meter", "ਲੀਟਰ": "litre",
    "ਉਧਾਰ": "udhaar", "ਨਕਦ": "cash", "ਕੈਸ਼": "cash", "ਨਹੀਂ": "nahi",
    "ਅਤੇ": "aur", "ਭੇਜ ਦਿਓ": "bhejdo", "ਚਾਹੀਦਾ": "chahiye", "ਵੀਰ": "bhai",
    "ਸੀਮਿੰਟ": "cement", "ਚੂਨਾ": "chuna", "ਸਰਿਆ": "sariya", "ਰੇਤ": "sand",
    "ਬਾਲੂ": "sand", "ਇੱਟ": "brick", "ਇੱਟਾਂ": "brick", "ਬਜਰੀ": "kankar",
    "ਪੁੱਟੀ": "putty", "ਟਾਈਲ": "tile", "ਪਾਈਪ": "pipe", "ਟੈਂਕੀ": "tank",
}

# ── Payment keywords & negations ─────────────────────────────────────────
CREDIT_NEGATIONS = [
    r"\budh[a]+r\s+(?:pe\s+)?nahi\b",
    r"\bcredit\s+(?:pe\s+)?nahi\b",
    r"\bno\s+credit\b",
    r"\bnot\s+(?:on\s+)?credit\b",
    r"\bbina\s+udh[a]+r\b",
    r"\bcash\s+only\b",
]
CASH_NEGATIONS = [
    r"\bcash\s+nahi\b",
    r"\bnaqd\s+nahi\b",
    r"\bno\s+cash\b",
    r"\bnot\s+cash\b",
]
CREDIT_KEYWORDS = [
    "udhaar", "udhar", "credit", "baad mein", "baadmein",
    "mahine baad", "kal denge", "baad me", "karz", "karza", "khata", "khatabook",
]
CASH_KEYWORDS = [
    "cash", "naqd", "naqdi", "abhi denge",
    "turant", "advance", "rtgs", "neft", "upi", "gpay", "phonepe", "paytm", "cod",
]

# ── Units & Number Words (Hindi + English) ───────────────────────────────
UNIT_MAP = {
    "bag": "bag", "bags": "bag", "bora": "bag", "boras": "bag", "bori": "bag",
    "kg": "kg", "kgs": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg",
    "ton": "ton", "tonne": "ton", "tonnes": "ton", "tons": "ton", "mt": "ton",
    "piece": "piece", "pcs": "piece", "pc": "piece", "pieces": "piece", "no": "piece", "nos": "piece",
    "sqft": "sqft", "sqfeet": "sqft", "sft": "sqft",
    "meter": "meter", "mtr": "meter", "mtrs": "meter", "metre": "meter", "meters": "meter",
    "litre": "litre", "ltr": "litre", "ltrs": "litre", "liter": "litre", "litres": "litre",
    "box": "box", "boxes": "box",
    "pack": "pack", "packs": "pack", "packet": "pack", "packets": "pack", "pkt": "pack",
    "pair": "pair", "pairs": "pair",
    "set": "set", "sets": "set",
    "roll": "roll", "rolls": "roll",
    "bundle": "bundle", "bundles": "bundle",
    "bottle": "bottle", "bottles": "bottle",
    "tin": "tin", "tins": "tin",
    "sheet": "sheet", "sheets": "sheet",
}

NUMBER_WORDS = {
    # Hindi
    "ek": 1, "do": 2, "teen": 3, "chaar": 4, "char": 4, "paanch": 5, "panch": 5,
    "chhah": 6, "che": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
    "gyarah": 11, "barah": 12, "pandrah": 15,
    "bees": 20, "tees": 30, "chalis": 40, "pachaas": 50, "pachas": 50,
    "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90, "sau": 100,
    # English
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100,
}

VERB_BEFORE_DO = {"bhej", "de", "kar", "rakh", "la", "likh", "bata", "bhijwa", "send"}

# Chatty words that carry no product/quantity meaning ("kya ... mil sakte hai ?")
CONVERSATIONAL_WORDS = {
    "kya", "kyaa", "kyu", "hai", "hain", "hae", "he", "ho", "hoga", "hogi", "honge",
    "mil", "mile", "milega", "milegi", "milenge", "milta", "milti", "milte",
    "sakte", "sakta", "sakti", "sakata", "skte", "skta", "jayega", "jayegi", "jaega",
    "jaayega", "jayenge", "paayega", "payega", "payenge",
    "kitna", "kitne", "kitni", "rate", "price", "bhav", "available", "availability",
    "stock", "kab", "tak", "wala", "wali", "wale", "vala", "vali",
    "karna", "karo", "karwa", "karwana", "kijiye", "dijiye", "dijie", "dedo", "dedijiye",
    "chahta", "chahte", "chahti", "chaiye", "chahie", "chaahiye", "chahiyee",
    "lena", "lene", "leni", "lunga", "lungi", "liye", "bhijwao", "bhijwa", "bhijwana",
    "mangwa", "mangwana", "mangta", "mangte", "manga", "hu", "hun", "hoon", "tha", "thi",
    "yaar", "bhaisaab", "sahab", "saab", "thoda", "zara", "jara", "abhi",
    "toh", "to", "na", "bhi", "hi", "ki", "ka", "ke", "ko", "se", "ya", "ye", "yeh", "vo", "woh",
    "there", "any", "some", "do", "you",
}
# NOTE: "do" / "you" above are NOT added to the number logic; this set is only used to
# clean product-name context text (quantities are extracted before cleaning).
CONVERSATIONAL_WORDS.discard("do")

FILLER_WORDS = re.compile(
    r"\b(aur|and|bhi|dena|bhej|bhejo|bhejdo|chahiye|please|pls|plz|kindly|urgent|asap"
    r"|ke\s*liye|ke|pe|mein|me|se|ko|ka|ki|for|with|on|by|at|in|from"
    r"|order|orders|want|need|get|give|send|provide|deliver|supply|dispatch|book|bill"
    r"|of|the|a|an|to|is|are|have|has|will|would|could|should"
    r"|mujhe|muje|hume|humko|mko|apna|apne|kuch|nahi|kal|aaj|today|tomorrow"
    r"|blue|red|green|yellow|black|white|pink|grey|gray|brown|orange"
    r"|small|medium|large|xl|xxl"
    r"|i|me|my|we|our|you|sir|bhai|bhaiya|boss|ji|bro|dear|can|hi|hello|hey)\b"
    r"|\b(?:" + "|".join(sorted(CONVERSATIONAL_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Decisive tokens that distinguish similar products (e.g. cement brands, sizes, sand types)
DECISIVE_TOKENS = {
    "ultratech", "ambuja", "acc", "white", "safed",
    "fly", "ash", "flyash", "red",
    "coarse", "mota", "river", "msand", "m-sand", "manufactured",
    "paver", "aac", "hollow", "khokha",
    "8mm", "10mm", "12mm", "20mm", "40mm", "6mm", "60mm", "8in",
    "500", "500l", "1000", "1000l", "1", "2", "inch",
}


def normalize_message(text: str) -> str:
    """Convert Devanagari/Gurmukhi digits and common words to Hinglish/ASCII."""
    out = text.translate(_DIGIT_TRANS)
    for src in sorted(_MULTISCRIPT_MAP.keys(), key=len, reverse=True):
        out = out.replace(src, f" {_MULTISCRIPT_MAP[src]} ")
    # Normalize "x20", "*20" -> "20" and "20x" -> "20"
    out = re.sub(r"(?i)\b(\d+)\s*[x×*]\b", r"\1 ", out)
    out = re.sub(r"(?i)\b[x×*]\s*(\d+)\b", r" \1", out)
    out = re.sub(r"[ \t]+", " ", out).strip()
    return out


def _detect_payment_type(text: str) -> str:
    t = text.lower()
    for pat in CREDIT_NEGATIONS:
        if re.search(pat, t):
            return "cash"
    for pat in CASH_NEGATIONS:
        if re.search(pat, t):
            if any(re.search(r"\b" + re.escape(kw) + r"\b", t) for kw in CREDIT_KEYWORDS):
                return "credit"
            return "unknown"

    has_credit = any(re.search(r"\b" + re.escape(kw) + r"\b", t) for kw in CREDIT_KEYWORDS)
    has_cash = any(re.search(r"\b" + re.escape(kw) + r"\b", t) for kw in CASH_KEYWORDS)
    if has_credit and not has_cash:
        return "credit"
    if has_cash and not has_credit:
        return "cash"
    return "unknown"


def _non_qty_spans(text: str) -> list[tuple[int, int]]:
    """
    Identify character spans that should NEVER be parsed as quantities:
      - Product specs: '10mm', '1000 litre' (on tanks), '1 inch', '50kg'
      - List bullets: '1)', '2.', '3-' at start of line/clause
      - Phone numbers (10+ digits), dates (27/11/2026), prices (₹500, Rs 500)
    """
    spans = []
    # Product specs
    for pat in [
        r"\b\d+(?:\.\d+)?\s*(?:mm|cm|in|inch)\b",
        r"\b(?:500|1000)\s*(?:l|ltr|litre|liter)\b",
        r"\b(?:tank|pvc\s*tank)\s+(?:500|1000)\b",
        r"\b50kg\b",
    ]:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            if ("litre" in m.group(0).lower() or "ltr" in m.group(0).lower() or m.group(0).lower().endswith("l")) and "tank" not in text.lower():
                continue
            spans.append((m.start(), m.end()))

    # Numbered list markers like "1) " or "2. " at start of line
    for m in re.finditer(r"(?:^|\n)\s*\d{1,2}\s*[)\.]\s+", text):
        spans.append((m.start(), m.end()))

    # Phone numbers (10+ digits) & dates & currency amounts
    for pat in [
        r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"(?:₹|rs\.?|inr)\s*\d+(?:,\d+)*",
    ]:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            spans.append((m.start(), m.end()))

    return spans


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def _extract_qty_spans(text: str):
    """Extract (qty, unit, start, end, raw_text, is_valid, error_msg) spans."""
    ignore_spans = _non_qty_spans(text)
    unit_alt = "|".join(UNIT_MAP.keys())
    results = []

    # 1. Scientific notation (e.g. 1e6)
    sci_spans = []
    for m in re.finditer(r"\b\d+(?:\.\d+)?e[+-]?\d+\b", text, flags=re.IGNORECASE):
        sci_spans.append((m.start(), m.end()))
        results.append((0.0, None, m.start(), m.end(), m.group(0), False, f"Invalid scientific notation quantity '{m.group(0)}'."))

    # 2. Numeric quantities (including negative sign)
    num_pat = rf"(?<![a-zA-Z0-9])(-?\d+(?:\.\d+)?)\s*({unit_alt})?\b"
    for m in re.finditer(num_pat, text, flags=re.IGNORECASE):
        if _in_spans(m.start(), ignore_spans) or _in_spans(m.start(), sci_spans):
            continue
        qty = float(m.group(1))
        unit = UNIT_MAP.get(m.group(2).lower()) if m.group(2) else None
        if qty <= 0:
            results.append((qty, unit, m.start(), m.end(), m.group(0), False, f"Invalid non-positive quantity '{m.group(0)}'."))
        elif qty > config.MAX_ORDER_QTY:
            results.append((qty, unit, m.start(), m.end(), m.group(0), False, f"Quantity {int(qty):,} exceeds safety limit ({config.MAX_ORDER_QTY:,})."))
        else:
            results.append((qty, unit, m.start(), m.end(), m.group(0), True, None))

    # 3. Compound number words ("do sau", "two hundred")
    compound_pat = rf"\b(ek|do|teen|chaar|paanch|one|two|three|four|five)\s+(?:sau|hundred)\s*({unit_alt})?\b"
    compound_spans = []
    for m in re.finditer(compound_pat, text, flags=re.IGNORECASE):
        qty = float(NUMBER_WORDS[m.group(1).lower()] * 100)
        unit = UNIT_MAP.get(m.group(2).lower()) if m.group(2) else None
        compound_spans.append((m.start(), m.end()))
        results.append((qty, unit, m.start(), m.end(), m.group(0), True, None))

    # 4. Single number words (with verb 'do' guard)
    tokens = list(re.finditer(r"\b[a-zA-Z]+\b", text))
    for idx, tok in enumerate(tokens):
        w = tok.group(0).lower()
        if w not in NUMBER_WORDS or _in_spans(tok.start(), compound_spans) or _in_spans(tok.start(), ignore_spans):
            continue

        prev_word = tokens[idx - 1].group(0).lower() if idx > 0 else ""
        next_word = tokens[idx + 1].group(0).lower() if idx + 1 < len(tokens) else ""

        if w == "do" and (prev_word in VERB_BEFORE_DO or next_word in {"you", "we", "u", "they"}):
            continue
        if w in {"do", "ek"} and (not next_word or next_word in CREDIT_KEYWORDS or next_word in CASH_KEYWORDS):
            continue

        qty = float(NUMBER_WORDS[w])
        unit = UNIT_MAP.get(next_word)
        end_pos = tokens[idx + 1].end() if unit else tok.end()
        results.append((qty, unit, tok.start(), end_pos, text[tok.start():end_pos], True, None))

    results.sort(key=lambda x: (x[2], -(x[3] - x[2])))
    deduped = []
    last_end = -1
    for r in results:
        if r[2] >= last_end:
            deduped.append(r)
            last_end = r[3]
    return deduped


def _tokenize(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _strip_payment_words(s: str) -> str:
    out = s
    for kw in CREDIT_KEYWORDS + CASH_KEYWORDS:
        out = re.sub(r"\b" + re.escape(kw) + r"\b", " ", out, flags=re.IGNORECASE)
    return out


def _strip_punct(s: str) -> str:
    s = re.sub(r"[?!,;:()\"'|/\\]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_STOP_FOR_TYPO = (
    set(UNIT_MAP) | set(NUMBER_WORDS) | CONVERSATIONAL_WORDS
    | {"cement", "aur", "and", "please", "bhej", "bhejo", "chahiye", "mujhe", "udhaar", "cash"}
)


def _correct_typos(text: str, catalog: pd.DataFrame) -> str:
    """Fix misspelt product words ('cemeet' -> 'cement', 'chuuna' -> 'chuna')."""
    vocab = set()
    for _, row in catalog.iterrows():
        vocab |= {t for t in _tokenize(row["name"] + " " + str(row["aliases"]).replace(",", " "))
                  if len(t) >= 4 and t.isalpha()}
    vocab |= {"cement"}
    out = []
    for tok in text.split():
        low = tok.lower()
        if len(low) >= 4 and low.isalpha() and low not in vocab and low not in _STOP_FOR_TYPO:
            best = process.extractOne(low, vocab, scorer=fuzz.ratio, score_cutoff=80)
            if best and best[0][0] == low[0]:
                out.append(best[0])
                continue
        out.append(tok)
    return " ".join(out)


def _match_product_windows(text: str, catalog: pd.DataFrame):
    """Fallback: slide a 1-3 word window over the text so stray unknown words
    ('cement <junk> <junk>') cannot drown out a valid product name."""
    toks = _strip_punct(text).split()
    best = (None, 0.0, [])
    for n in (3, 2, 1):
        for i in range(0, max(len(toks) - n + 1, 0)):
            pid, score, close = _match_product(" ".join(toks[i:i + n]), catalog)
            if pid and (score > best[1] + 0.5):
                best = (pid, score, close)
    return best


def _match_product(text: str, catalog: pd.DataFrame, threshold: int = config.FUZZY_THRESHOLD):
    """Token-based product matching with decisive modifier scoring."""
    text = _correct_typos(_strip_punct(text), catalog)
    q_clean = re.sub(r"\s+", " ", text.lower()).strip()
    if not q_clean:
        return None, 0.0, []

    q_tokens = _tokenize(q_clean)
    if not q_tokens:
        return None, 0.0, []

    q_decisive = q_tokens & DECISIVE_TOKENS
    scored = []

    for _, row in catalog.iterrows():
        pid = row["product_id"]
        candidates = [row["name"].lower()] + [a.strip().lower() for a in str(row["aliases"]).split(",") if a.strip()]
        p_all_tokens = _tokenize(row["name"] + " " + str(row["aliases"]).replace(",", " "))

        best_alias_score = 0.0
        for alias in candidates:
            a_tokens = _tokenize(alias)
            if not a_tokens:
                continue
            t_sort = fuzz.token_sort_ratio(q_clean, alias)
            t_set = fuzz.token_set_ratio(q_clean, alias)
            overlap = len(q_tokens & a_tokens) / max(len(a_tokens), 1)
            score = 0.45 * t_sort + 0.35 * t_set + 20.0 * overlap
            best_alias_score = max(best_alias_score, score)

        if q_decisive:
            matched_dec = len(q_decisive & p_all_tokens)
            if matched_dec > 0:
                best_alias_score += 22.0 * matched_dec
            else:
                best_alias_score -= 25.0

        scored.append((pid, best_alias_score))

    scored.sort(key=lambda x: -x[1])
    if not scored or scored[0][1] < threshold:
        return None, 0.0, []

    top_pid, top_score = scored[0]
    close_candidates = [
        (pid, sc) for pid, sc in scored[1:]
        if (top_score - sc) <= config.AMBIGUITY_GAP and sc >= threshold
    ]
    return top_pid, top_score, close_candidates


def _closest_products(text: str, catalog: pd.DataFrame, n: int = 3, min_score: float = 70.0):
    """Best-guess products for text that did not match confidently (typos, odd wording)."""
    t = _correct_typos(_strip_punct(text), catalog)
    q = re.sub(r"\s+", " ", FILLER_WORDS.sub(" ", _strip_payment_words(t.lower()))).strip()
    if len(q) < 3:
        return []
    scored = []
    for _, row in catalog.iterrows():
        cands = [row["name"].lower()] + [a.strip().lower() for a in str(row["aliases"]).split(",") if a.strip()]
        sc = max((fuzz.WRatio(q, c) for c in cands if len(c) >= 5), default=0)
        scored.append((sc, row))
    scored.sort(key=lambda x: -x[0])
    return [r for sc, r in scored[:n] if sc >= min_score]


def _product_info(row) -> dict:
    return {
        "product_id": row["product_id"], "name": row["name"], "unit": row["unit"],
        "price": int(row["price_inr"]), "stock": int(row["stock_qty"]),
    }


def _info_line(p: dict) -> str:
    if p["stock"] <= 0:
        return f"{p['name']} is currently out of stock"
    return f"{p['name']} is available at \u20b9{p['price']:,} per {p['unit']} ({p['stock']:,} {p['unit']} in stock)"


def _no_quantity_reply(norm_msg: str, catalog: pd.DataFrame) -> dict:
    """Message has no quantity: still find the product and answer helpfully."""
    cleaned = re.sub(r"\s+", " ", FILLER_WORDS.sub(" ", _strip_payment_words(_strip_punct(norm_msg)))).strip()
    pid, score, close = (None, 0.0, [])
    for st in [cleaned, _strip_punct(norm_msg)]:
        if st:
            pid, score, close = _match_product(st, catalog)
            if pid:
                break
    if not pid:
        pid, score, close = _match_product_windows(cleaned or norm_msg, catalog)

    suggestions, reply = [], None
    if pid:
        rows = [catalog[catalog["product_id"] == pid].iloc[0]]
        if close:
            rows += [catalog[catalog["product_id"] == c].iloc[0] for c, _ in close[:3]]
        suggestions = [_product_info(r) for r in rows]
        if len(rows) == 1:
            reply = (f"\U0001f6d2 Yes! {_info_line(suggestions[0])}.\n\n"
                     f"How many {rows[0]['unit']} would you like, and will it be cash or credit (udhaar)?")
        else:
            reply = ("\U0001f6d2 Which one do you mean?\n" + "\n".join(f"\u2022 {_info_line(p)}" for p in suggestions)
                     + "\n\nPlease tell me the product, the quantity and cash or credit.")
    else:
        rows = _closest_products(norm_msg, catalog)
        suggestions = [_product_info(r) for r in rows]
        if rows:
            reply = ("\U0001f914 I couldn't find that exactly. Did you mean:\n"
                     + "\n".join(f"\u2022 {_info_line(p)}" for p in suggestions)
                     + "\n\nReply with the product, quantity and cash or credit.")
    return {
        "payment_type": "unknown", "items": [], "suggestions": suggestions, "info_reply": reply,
        "clarifications": [], "raw_message": norm_msg, "order_total": 0, "has_invalid_qty": False,
    }


def _split_clauses(message: str) -> list[str]:
    """
    Split a message on hard item separators (newlines, commas, semicolons, '&', '+', 'aur', 'and')
    when each side has a quantity, so 'cement 20 bag, chuna 10 bag' stays cleanly separated.
    """
    parts = re.split(r"(?:\n|[,;&+]|\b(?:aur|and)\b)", message, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def parse_order(message: str, catalog: Optional[pd.DataFrame] = None) -> dict:
    """
    Parse an informal order message into structured items, payment type, and clarifications.
    Handles both multi-clause ('cement 20 bag, chuna 10 bag') and single-clause orders.
    """
    if catalog is None:
        import db
        catalog = db.get_catalog()

    norm_msg = normalize_message(message)
    payment_type = _detect_payment_type(norm_msg)

    # Clause-level parsing if multiple clauses contain quantities (prevents cross-clause bleed)
    clauses = _split_clauses(norm_msg)
    clauses_with_qty = [c for c in clauses if _extract_qty_spans(c)]

    if len(clauses_with_qty) >= 2:
        all_items = []
        all_clarifs = []
        has_invalid_qty = False
        for clause in clauses_with_qty:
            sub = _parse_single_segment(clause, catalog)
            all_items.extend(sub["items"])
            all_clarifs.extend(sub["clarifications"])
            has_invalid_qty = has_invalid_qty or sub["has_invalid_qty"]
        return {
            "payment_type": payment_type,
            "items": all_items,
            "clarifications": all_clarifs,
            "raw_message": message,
            "order_total": sum(i.get("line_total", 0) for i in all_items),
            "has_invalid_qty": has_invalid_qty,
        }

    res = _parse_single_segment(norm_msg, catalog)
    res["payment_type"] = payment_type
    res["raw_message"] = message
    return res


def _parse_single_segment(norm_msg: str, catalog: pd.DataFrame) -> dict:
    qty_spans = _extract_qty_spans(norm_msg)
    if not qty_spans:
        res = _no_quantity_reply(norm_msg, catalog)
        if not res["info_reply"]:
            res["clarifications"] = ["Could not detect any quantities. Please mention items like '20 bag ultratech cement'."]
        return res

    items = []
    clarifications = []
    has_invalid_qty = False

    for i, (qty, unit, start, end, raw_qty, is_valid, err_msg) in enumerate(qty_spans):
        if not is_valid:
            has_invalid_qty = True
            clarifications.append(err_msg)
            items.append({
                "product_id": None,
                "product_name": f"Invalid quantity ({raw_qty})",
                "quantity": qty,
                "unit": unit or "unit",
                "matched": False,
                "qty_valid": False,
                "stock_ok": False,
                "clarification": err_msg,
            })
            continue

        next_start = qty_spans[i + 1][2] if i + 1 < len(qty_spans) else len(norm_msg)
        post_ctx = _strip_payment_words(norm_msg[end:next_start].strip())
        post_ctx_with_mods = re.sub(
            r"\b(aur|and|bhi|dena|bhej|bhejo|bhejdo|chahiye|please|pls|plz|ke|pe|mein|me|order|want|need|get|give|send|of|the|a|an|to|i|bhai|can)\b",
            " ",
            post_ctx,
            flags=re.IGNORECASE,
        )
        post_ctx_with_mods = re.sub(r"[-:]+", " ", post_ctx_with_mods)
        post_ctx_with_mods = re.sub(r"\s+", " ", post_ctx_with_mods).strip()
        post_ctx_clean = re.sub(r"\s+", " ", FILLER_WORDS.sub(" ", post_ctx)).strip()

        prev_end = qty_spans[i - 1][3] if i > 0 else 0
        pre_ctx = _strip_payment_words(norm_msg[prev_end:start].strip())
        pre_ctx_with_mods = re.sub(
            r"\b(aur|and|bhi|dena|bhej|bhejo|bhejdo|chahiye|please|pls|plz|ke|pe|mein|me|order|want|need|get|give|send|of|the|a|an|to|i|bhai|can)\b",
            " ",
            pre_ctx,
            flags=re.IGNORECASE,
        )
        pre_ctx_with_mods = re.sub(r"[-:]+", " ", pre_ctx_with_mods)
        pre_ctx_with_mods = re.sub(r"\s+", " ", pre_ctx_with_mods).strip()
        pre_ctx_clean = re.sub(r"\s+", " ", FILLER_WORDS.sub(" ", pre_ctx)).strip()

        # Check post-quantity first; if empty, check pre-quantity ("cement 20 bag" / "hoodie - 5")
        search_texts = [t for t in [post_ctx_with_mods, post_ctx_clean, pre_ctx_with_mods, pre_ctx_clean] if t]

        pid, score, close = None, 0.0, []
        for st in search_texts:
            pid, score, close = _match_product(st, catalog)
            if pid:
                break
        if not pid:
            for st in search_texts:
                pid, score, close = _match_product_windows(st, catalog)
                if pid:
                    break

        if not pid:
            unknown_name = (post_ctx_with_mods or pre_ctx_with_mods or post_ctx_clean or pre_ctx_clean or raw_qty).strip()
            guess = _closest_products(unknown_name, catalog)
            clarif = f"'{unknown_name}' is not in the product catalog. Please specify a valid product."
            if guess:
                clarif = f"'{unknown_name}' not found. Did you mean: " + " / ".join(g["name"] for g in guess) + "?"
            clarifications.append(clarif)
            items.append({
                "product_id": None,
                "product_name": f"Unmatched: {unknown_name}",
                "quantity": qty,
                "unit": unit or "unit",
                "matched": False,
                "qty_valid": True,
                "stock_ok": False,
                "clarification": clarif,
            })
            continue

        prod_row = catalog[catalog["product_id"] == pid].iloc[0]
        resolved_unit = unit or prod_row["unit"]
        stock_ok = qty <= prod_row["stock_qty"]

        clarif = None
        if close:
            raw_ctx = post_ctx_clean or pre_ctx_clean or post_ctx_with_mods or pre_ctx_with_mods
            q_toks = _tokenize(_correct_typos(_strip_punct(raw_ctx), catalog))
            known = set()
            prod_tokens = {}
            for _, r in catalog.iterrows():
                pt = _tokenize(r["name"] + " " + str(r["aliases"]).replace(",", " "))
                prod_tokens[r["product_id"]] = (r["name"], pt)
                known |= pt
            q_toks &= known
            options = [nm for _, (nm, pt) in prod_tokens.items() if q_toks and q_toks <= pt]
            if len(options) < 2:
                options = [prod_row["name"]] + [
                    catalog[catalog["product_id"] == apid]["name"].iloc[0] for apid, _ in close[:3]
                ]
            label = " ".join(sorted(q_toks)) or raw_ctx
            clarif = f"'{label}' matches several products. Which one do you want: " + " / ".join(options[:6]) + "?"
            clarifications.append(clarif)

        items.append({
            "product_id": pid,
            "product_name": prod_row["name"],
            "quantity": int(qty) if float(qty).is_integer() else qty,
            "unit": resolved_unit,
            "unit_price": int(prod_row["price_inr"]),
            "line_total": int(qty * prod_row["price_inr"]),
            "matched": True,
            "qty_valid": True,
            "stock_ok": bool(stock_ok),
            "stock_qty": int(prod_row["stock_qty"]),
            "clarification": clarif,
        })

    return {
        "payment_type": "unknown",
        "items": items,
        "clarifications": clarifications,
        "raw_message": norm_msg,
        "order_total": sum(i.get("line_total", 0) for i in items),
        "has_invalid_qty": has_invalid_qty,
    }


def parse_order_llm(message: str, catalog: Optional[pd.DataFrame] = None) -> dict:
    """
    Optional free-tier Gemini API extractor behind the exact same interface as parse_order().
    Requires GEMINI_API_KEY environment variable; falls back to parse_order() if unset.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return parse_order(message, catalog)

    if catalog is None:
        import db
        catalog = db.get_catalog()

    cat_summary = "\n".join(
        f"- {r.product_id}: {r.name} (unit={r.unit}, aliases={r.aliases})"
        for r in catalog.itertuples(index=False)
    )
    prompt = (
        "Extract the order from this message as JSON with keys: "
        '{"payment_type": "credit"|"cash"|"unknown", "items": [{"product_id": str, "quantity": number}]}.\n'
        f"Catalog:\n{cat_summary}\n\nMessage: {message}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    m = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not m:
        return parse_order(message, catalog)
    parsed_llm = json.loads(m.group(0))
    # Reconstruct full schema via catalog lookup
    rebuilt_msg = " ".join(
        f"{it['quantity']} {catalog.loc[catalog['product_id']==it['product_id'], 'name'].iloc[0]}"
        for it in parsed_llm.get("items", [])
        if it.get("product_id") in set(catalog["product_id"])
    )
    res = parse_order(rebuilt_msg or message, catalog)
    if parsed_llm.get("payment_type") in {"credit", "cash", "unknown"}:
        res["payment_type"] = parsed_llm["payment_type"]
    res["raw_message"] = message
    return res
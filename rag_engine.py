"""
rag_engine.py – Isolated Per-Seller Retrieval-Augmented Generation (RAG) Engine.

Supports:
  - Document extraction from TXT, MD, CSV, JSON, XLSX (with pure-stdlib fallback),
    and PDF (uses pypdf if installed, else stdlib zlib stream fallback).
  - Overlapping text chunking stored in SQLite `knowledge_chunks` keyed by `seller_id`.
  - Strict tenant isolation: retrieval queries ONLY records belonging to `seller_id`.
  - TF-IDF + cosine similarity + keyword overlap ranking across:
      1. Uploaded knowledge_chunks
      2. Seller's products catalogue
      3. Seller's services catalogue
      4. Seller's configured FAQs
"""

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db


# ── Document Extractors ──────────────────────────────────────────────────
def extract_text_from_upload(filename: str, data: bytes) -> str:
    """Extract clean plain text from TXT, MD, CSV, JSON, XLSX, or PDF bytes."""
    ext = Path(filename).suffix.lower()

    if ext in {".txt", ".md"}:
        return data.decode("utf-8", errors="replace").strip()

    if ext == ".json":
        obj = json.loads(data.decode("utf-8", errors="replace"))
        return json.dumps(obj, indent=2, ensure_ascii=False)

    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(data))
        lines = []
        for idx, row in df.iterrows():
            parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    if ext in {".xlsx", ".xlsm"}:
        return _extract_xlsx(data)

    if ext == ".pdf":
        return _extract_pdf(data)

    raise ValueError(f"Unsupported file format '{ext}'. Supported: .pdf, .xlsx, .csv, .txt, .md, .json")


def _extract_xlsx(data: bytes) -> str:
    """Try pandas/openpyxl first; fall back to pure-stdlib ZIP+XML sheet reader."""
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        out = []
        for sname, df in sheets.items():
            out.append(f"--- Sheet: {sname} ---")
            for _, row in df.iterrows():
                parts = [f"{c}: {v}" for c, v in row.items() if pd.notna(v)]
                if parts:
                    out.append(" | ".join(parts))
        return "\n".join(out)
    except ImportError:
        pass

    # Pure-stdlib XLSX parser
    lines = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter():
                if si.tag.endswith("}t") or si.tag == "t":
                    shared_strings.append(si.text or "")

        sheet_files = sorted(n for n in zf.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml", n))
        for sf in sheet_files:
            root = ET.fromstring(zf.read(sf))
            for row in root.iter():
                if row.tag.endswith("}row"):
                    vals = []
                    for c in row:
                        t_attr = c.attrib.get("t", "")
                        v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                        if v_el is not None and v_el.text is not None:
                            if t_attr == "s" and v_el.text.isdigit():
                                idx = int(v_el.text)
                                vals.append(shared_strings[idx] if idx < len(shared_strings) else v_el.text)
                            else:
                                vals.append(v_el.text)
                    if vals:
                        lines.append(" | ".join(vals))
    return "\n".join(lines)


def _extract_pdf(data: bytes) -> str:
    """Try pypdf first; fall back to stdlib zlib stream text extraction for uncompressed/deflate PDFs."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        if text:
            return text
    except ImportError:
        pass

    # Lightweight stdlib fallback for basic text-based PDFs
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.DOTALL):
        stream = m.group(1)
        try:
            stream = zlib.decompress(stream)
        except Exception:
            pass
        text_matches = re.findall(rb"\(([^()]{1,300})\)\s*T[jJ]", stream)
        if text_matches:
            chunks.append(" ".join(t.decode("latin-1", errors="ignore") for t in text_matches))
    extracted = "\n".join(chunks).strip()
    if not extracted:
        raise ValueError("Could not extract text from this PDF (it may be scanned/encrypted). Install `pypdf` or paste text manually.")
    return extracted


# ── Chunking & Indexing ──────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    clean = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            # Try to break on newline or sentence boundary
            nl = clean.rfind("\n", start + chunk_size // 2, end)
            sp = clean.rfind(". ", start + chunk_size // 2, end)
            cut = max(nl, sp)
            if cut > start:
                end = cut + 1
        part = clean[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def add_knowledge_source(
    seller_id: str,
    title: str,
    source_type: str,
    raw_text: str,
    file_name: str = "",
    db_path: Optional[Path] = None,
) -> int:
    chunks = chunk_text(raw_text)
    now_iso = datetime.now().isoformat(timespec="seconds")
    with db.get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                INSERT INTO knowledge_sources (seller_id, title, source_type, raw_text, file_name, chunk_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (seller_id, title.strip(), source_type, raw_text.strip(), file_name, len(chunks), now_iso, now_iso),
            )
            source_id = cur.lastrowid
            conn.executemany(
                "INSERT INTO knowledge_chunks (source_id, seller_id, chunk_index, content, metadata_json) VALUES (?, ?, ?, ?, ?)",
                [(source_id, seller_id, idx, ch, json.dumps({"title": title.strip(), "source_type": source_type})) for idx, ch in enumerate(chunks)],
            )
            conn.execute("COMMIT;")
            return int(source_id)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def update_knowledge_source(source_id: int, seller_id: str, title: str, raw_text: str, db_path: Optional[Path] = None):
    chunks = chunk_text(raw_text)
    now_iso = datetime.now().isoformat(timespec="seconds")
    with db.get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                "UPDATE knowledge_sources SET title = ?, raw_text = ?, chunk_count = ?, updated_at = ? WHERE source_id = ? AND seller_id = ?",
                (title.strip(), raw_text.strip(), len(chunks), now_iso, int(source_id), seller_id),
            )
            conn.execute("DELETE FROM knowledge_chunks WHERE source_id = ? AND seller_id = ?", (int(source_id), seller_id))
            conn.executemany(
                "INSERT INTO knowledge_chunks (source_id, seller_id, chunk_index, content, metadata_json) VALUES (?, ?, ?, ?, ?)",
                [(int(source_id), seller_id, idx, ch, json.dumps({"title": title.strip()})) for idx, ch in enumerate(chunks)],
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def delete_knowledge_source(source_id: int, seller_id: str, db_path: Optional[Path] = None):
    with db.get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute("DELETE FROM knowledge_chunks WHERE source_id = ? AND seller_id = ?", (int(source_id), seller_id))
            conn.execute("DELETE FROM knowledge_sources WHERE source_id = ? AND seller_id = ?", (int(source_id), seller_id))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_knowledge_sources(seller_id: str, db_path: Optional[Path] = None) -> pd.DataFrame:
    with db.get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM knowledge_sources WHERE seller_id = ? ORDER BY source_id DESC",
            conn,
            params=(seller_id,),
        )


# ── Strict Per-Seller Retrieval ──────────────────────────────────────────
def retrieve_knowledge(
    seller_id: str,
    query: str,
    top_k: int = 5,
    db_path: Optional[Path] = None,
) -> dict:
    """
    Retrieve relevant knowledge ONLY for `seller_id`:
      - knowledge_chunks
      - matching products
      - matching services
      - matching FAQs
    """
    _GENERIC_QUERY_WORDS = {
        "what", "is", "the", "price", "cost", "rate", "stock", "available", "availability",
        "have", "you", "your", "do", "does", "can", "are", "for", "with", "about", "tell", "me",
        "how", "much", "any", "there", "please", "need", "want", "buy", "order",
    }
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower())) - _GENERIC_QUERY_WORDS
    docs = []  # list of (kind, title, text, raw_obj)

    with db.get_conn(db_path) as conn:
        chunk_rows = conn.execute(
            "SELECT content, metadata_json FROM knowledge_chunks WHERE seller_id = ?",
            (seller_id,),
        ).fetchall()
        for r in chunk_rows:
            meta = json.loads(r["metadata_json"] or "{}")
            docs.append(("knowledge", meta.get("title", "Business Doc"), r["content"], None))

        bot_row = conn.execute("SELECT faqs_json FROM ai_bot_configurations WHERE seller_id = ?", (seller_id,)).fetchone()
        if bot_row:
            for faq in json.loads(bot_row["faqs_json"] or "[]"):
                if faq.get("q") or faq.get("a"):
                    docs.append(("faq", faq.get("q", "FAQ"), f"Q: {faq.get('q', '')}\nA: {faq.get('a', '')}", faq))

        prod_rows = conn.execute("SELECT * FROM products WHERE seller_id = ?", (seller_id,)).fetchall()
        for p in prod_rows:
            p_dict = dict(p)
            txt = (
                f"{p_dict['name']} | category: {p_dict['category']} | aliases: {p_dict['aliases']} | "
                f"price: ₹{p_dict['price_inr']} per {p_dict['unit']} | stock: {p_dict['stock_qty']} | "
                f"variants: {p_dict['variants_json']} | specs: {p_dict['specs_json']} | {p_dict['description']}"
            )
            docs.append(("product", p_dict["name"], txt, p_dict))

        svc_rows = conn.execute("SELECT * FROM services WHERE seller_id = ? AND is_active = 1", (seller_id,)).fetchall()
        for s in svc_rows:
            s_dict = dict(s)
            txt = f"{s_dict['name']} | category: {s_dict['category']} | price: ₹{s_dict['price_inr']} | {s_dict['duration_or_sla']} | {s_dict['description']}"
            docs.append(("service", s_dict["name"], txt, s_dict))

    if not docs or not query.strip():
        return {"chunks": [], "products": [], "services": [], "faqs": [], "top_score": 0.0}

    texts = [d[2] for d in docs]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        mat = vec.fit_transform(texts + [query])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
    except ValueError:
        sims = [0.0] * len(docs)

    scored = []
    for idx, (kind, title, txt, raw_obj) in enumerate(docs):
        doc_tokens = set(re.findall(r"[a-z0-9]{2,}", txt.lower()))
        overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
        score = 0.65 * float(sims[idx]) + 0.35 * overlap
        if score > 0.12 and (not q_tokens or len(q_tokens & doc_tokens) >= 1):
            scored.append((score, kind, title, txt, raw_obj))

    scored.sort(key=lambda x: -x[0])

    res = {"chunks": [], "products": [], "services": [], "faqs": [], "top_score": scored[0][0] if scored else 0.0}
    for score, kind, title, txt, raw_obj in scored[:top_k]:
        if kind == "knowledge":
            res["chunks"].append({"title": title, "content": txt, "score": round(score, 3)})
        elif kind == "product":
            res["products"].append(raw_obj)
        elif kind == "service":
            res["services"].append(raw_obj)
        elif kind == "faq":
            res["faqs"].append(raw_obj)
    return res

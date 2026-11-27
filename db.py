"""
db.py – Multi-tenant SQLite persistence layer for OrderDesk AI.

Preserves all existing OrderDesk AI wholesale distributor functionality
(products, customers, invoices, orders, audit_log, live risk features)
while adding full multi-seller isolation and SaaS entities:
  - users, sellers, business_industries, business_profiles, ai_bot_configurations
  - knowledge_sources, knowledge_chunks, services
  - conversations, messages, enquiries, bot_analytics
"""

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

import config

DEFAULT_SELLER_ID = "S0001"


@contextmanager
def get_conn(db_path: Optional[Path] = None):
    """Yield a SQLite connection with WAL mode and foreign keys enabled."""
    path = db_path or config.DB_PATH
    conn = sqlite3.connect(str(path), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
    finally:
        conn.close()


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r["name"] for r in rows}


def _ensure_column(conn: sqlite3.Connection, table: str, col_def: str, col_name: str):
    if col_name not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_def};")


def _hash_pw_internal(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}${dk.hex()}"


def init_db(db_path: Optional[Path] = None, force_reseed: bool = False):
    """Create all multi-tenant & legacy tables, migrate safely, and seed demo data if empty."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            -- ── Multi-tenant SaaS Core Tables ────────────────────────────
            CREATE TABLE IF NOT EXISTS users (
                user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                email         TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role          TEXT NOT NULL CHECK (role IN ('admin', 'seller', 'customer')),
                full_name     TEXT NOT NULL,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sellers (
                seller_id     TEXT PRIMARY KEY,
                user_id       INTEGER NOT NULL,
                business_name TEXT NOT NULL,
                slug          TEXT UNIQUE NOT NULL,
                is_onboarded  INTEGER NOT NULL DEFAULT 0,
                is_published  INTEGER NOT NULL DEFAULT 1,
                created_at    TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS business_industries (
                industry_id         TEXT PRIMARY KEY,
                name                TEXT NOT NULL,
                category            TEXT NOT NULL,
                terminology_json    TEXT NOT NULL,
                workflows_json      TEXT NOT NULL,
                product_fields_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS business_profiles (
                profile_id              INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id               TEXT UNIQUE NOT NULL,
                business_name           TEXT NOT NULL,
                description             TEXT NOT NULL,
                industry_id             TEXT NOT NULL,
                primary_industry        TEXT NOT NULL,
                business_category       TEXT NOT NULL,
                business_model          TEXT NOT NULL,
                products_summary        TEXT NOT NULL,
                target_audience         TEXT NOT NULL,
                operations_summary      TEXT NOT NULL,
                common_questions        TEXT NOT NULL,
                bot_tasks               TEXT NOT NULL,
                onboarding_answers_json TEXT NOT NULL,
                updated_at              TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );

            CREATE TABLE IF NOT EXISTS ai_bot_configurations (
                bot_id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id                TEXT UNIQUE NOT NULL,
                bot_name                 TEXT NOT NULL,
                avatar_emoji             TEXT NOT NULL DEFAULT '🤖',
                logo_url                 TEXT DEFAULT '',
                welcome_message          TEXT NOT NULL,
                tone                     TEXT NOT NULL DEFAULT 'Professional',
                languages                TEXT NOT NULL DEFAULT 'English, Hinglish',
                response_length          TEXT NOT NULL DEFAULT 'Balanced',
                system_instructions      TEXT NOT NULL,
                faqs_json                TEXT NOT NULL DEFAULT '[]',
                support_instructions     TEXT NOT NULL DEFAULT '',
                suggested_questions_json TEXT NOT NULL DEFAULT '[]',
                updated_at               TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );

            CREATE TABLE IF NOT EXISTS knowledge_sources (
                source_id   INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id   TEXT NOT NULL,
                title       TEXT NOT NULL,
                source_type TEXT NOT NULL,
                raw_text    TEXT NOT NULL,
                file_name   TEXT DEFAULT '',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );

            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                chunk_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id     INTEGER NOT NULL,
                seller_id     TEXT NOT NULL,
                chunk_index   INTEGER NOT NULL,
                content       TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (source_id) REFERENCES knowledge_sources(source_id) ON DELETE CASCADE,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );
            CREATE INDEX IF NOT EXISTS idx_kchunks_seller ON knowledge_chunks(seller_id);

            CREATE TABLE IF NOT EXISTS services (
                service_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id           TEXT NOT NULL,
                name                TEXT NOT NULL,
                description         TEXT NOT NULL DEFAULT '',
                category            TEXT NOT NULL DEFAULT 'General',
                price_inr           INTEGER NOT NULL DEFAULT 0,
                duration_or_sla     TEXT NOT NULL DEFAULT '',
                specifications_json TEXT NOT NULL DEFAULT '{}',
                is_active           INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );
            CREATE INDEX IF NOT EXISTS idx_services_seller ON services(seller_id);

            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id       TEXT NOT NULL,
                customer_id     TEXT NOT NULL,
                customer_name   TEXT NOT NULL,
                channel         TEXT NOT NULL DEFAULT 'web_chat',
                status          TEXT NOT NULL DEFAULT 'open',
                summary         TEXT NOT NULL DEFAULT '',
                assigned_to     TEXT NOT NULL DEFAULT 'bot',
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );
            CREATE INDEX IF NOT EXISTS idx_conv_seller ON conversations(seller_id);

            CREATE TABLE IF NOT EXISTS messages (
                message_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                seller_id       TEXT NOT NULL,
                sender_role     TEXT NOT NULL CHECK (sender_role IN ('customer', 'bot', 'seller')),
                content         TEXT NOT NULL,
                intent          TEXT NOT NULL DEFAULT 'general',
                confidence      REAL DEFAULT 1.0,
                metadata_json   TEXT NOT NULL DEFAULT '{}',
                created_at      TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id);

            CREATE TABLE IF NOT EXISTS enquiries (
                enquiry_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id       TEXT NOT NULL,
                conversation_id INTEGER,
                customer_id     TEXT NOT NULL,
                customer_name   TEXT NOT NULL,
                enquiry_type    TEXT NOT NULL,
                details_json    TEXT NOT NULL,
                status          TEXT NOT NULL DEFAULT 'new',
                created_at      TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );

            CREATE TABLE IF NOT EXISTS bot_analytics (
                analytics_id INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id    TEXT NOT NULL,
                event_type   TEXT NOT NULL,
                intent       TEXT NOT NULL DEFAULT 'general',
                was_answered INTEGER NOT NULL DEFAULT 1,
                response_ms  INTEGER NOT NULL DEFAULT 0,
                created_at   TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );

            -- ── Legacy + Multi-Tenant OrderDesk Tables ───────────────────
            CREATE TABLE IF NOT EXISTS products (
                product_id      TEXT PRIMARY KEY,
                seller_id       TEXT NOT NULL DEFAULT 'S0001',
                name            TEXT NOT NULL,
                aliases         TEXT NOT NULL DEFAULT '',
                unit            TEXT NOT NULL DEFAULT 'piece',
                price_inr       INTEGER NOT NULL,
                stock_qty       INTEGER NOT NULL CHECK (stock_qty >= 0),
                description     TEXT NOT NULL DEFAULT '',
                category        TEXT NOT NULL DEFAULT 'General',
                image_url       TEXT NOT NULL DEFAULT '',
                variants_json   TEXT NOT NULL DEFAULT '{}',
                specs_json      TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS customers (
                customer_id  TEXT PRIMARY KEY,
                seller_id    TEXT NOT NULL DEFAULT 'S0001',
                user_id      INTEGER,
                name         TEXT NOT NULL,
                email        TEXT NOT NULL DEFAULT '',
                area         TEXT NOT NULL DEFAULT '',
                owner_gender TEXT NOT NULL DEFAULT 'Other',
                business_age INTEGER NOT NULL DEFAULT 1,
                credit_limit INTEGER NOT NULL DEFAULT 0,
                preferences_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS invoices (
                invoice_id  TEXT PRIMARY KEY,
                seller_id   TEXT NOT NULL DEFAULT 'S0001',
                customer_id TEXT NOT NULL,
                amount      INTEGER NOT NULL,
                due_date    TEXT NOT NULL,
                paid_date   TEXT,
                days_late   INTEGER,
                status      TEXT NOT NULL CHECK (status IN ('paid', 'unpaid')),
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id       TEXT NOT NULL DEFAULT 'S0001',
                created_at      TEXT NOT NULL,
                customer_id     TEXT NOT NULL,
                customer_name   TEXT NOT NULL,
                items_json      TEXT NOT NULL,
                order_total     INTEGER NOT NULL,
                payment_type    TEXT NOT NULL,
                decision        TEXT NOT NULL,
                approved_amount INTEGER NOT NULL,
                advance_req     INTEGER NOT NULL,
                operator        TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                audit_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                seller_id         TEXT NOT NULL DEFAULT 'S0001',
                created_at        TEXT NOT NULL,
                customer_id       TEXT NOT NULL,
                raw_message       TEXT NOT NULL,
                parsed_json       TEXT NOT NULL,
                decision          TEXT NOT NULL,
                risk_score        REAL,
                reason_codes      TEXT NOT NULL,
                operator          TEXT NOT NULL,
                override_decision TEXT,
                override_reason   TEXT,
                overridden_by     TEXT,
                overridden_at     TEXT
            );
            """
        )

        # Safe column migrations for pre-existing orderdesk.db
        _ensure_column(conn, "products", "seller_id TEXT NOT NULL DEFAULT 'S0001'", "seller_id")
        _ensure_column(conn, "products", "description TEXT NOT NULL DEFAULT ''", "description")
        _ensure_column(conn, "products", "category TEXT NOT NULL DEFAULT 'General'", "category")
        _ensure_column(conn, "products", "image_url TEXT NOT NULL DEFAULT ''", "image_url")
        _ensure_column(conn, "products", "variants_json TEXT NOT NULL DEFAULT '{}'", "variants_json")
        _ensure_column(conn, "products", "specs_json TEXT NOT NULL DEFAULT '{}'", "specs_json")

        _ensure_column(conn, "customers", "seller_id TEXT NOT NULL DEFAULT 'S0001'", "seller_id")
        _ensure_column(conn, "customers", "user_id INTEGER", "user_id")
        _ensure_column(conn, "customers", "email TEXT NOT NULL DEFAULT ''", "email")
        _ensure_column(conn, "customers", "preferences_json TEXT NOT NULL DEFAULT '{}'", "preferences_json")

        _ensure_column(conn, "invoices", "seller_id TEXT NOT NULL DEFAULT 'S0001'", "seller_id")
        _ensure_column(conn, "orders", "seller_id TEXT NOT NULL DEFAULT 'S0001'", "seller_id")
        _ensure_column(conn, "audit_log", "seller_id TEXT NOT NULL DEFAULT 'S0001'", "seller_id")

        _ensure_default_accounts(conn)

        cust_count = conn.execute("SELECT COUNT(*) FROM customers WHERE seller_id = ?", (DEFAULT_SELLER_ID,)).fetchone()[0]
        if force_reseed or cust_count == 0:
            _seed_from_csv(conn, force_reseed=force_reseed)


def _ensure_default_accounts(conn: sqlite3.Connection):
    """Ensure default Admin + Demo Wholesale Distributor Seller (S0001) exist."""
    now_iso = datetime.now().isoformat(timespec="seconds")

    # 1. Admin account
    if not conn.execute("SELECT 1 FROM users WHERE email = 'admin@orderdesk.ai'").fetchone():
        conn.execute(
            "INSERT INTO users (email, password_hash, role, full_name, created_at) VALUES (?, ?, 'admin', 'Platform Admin', ?)",
            ("admin@orderdesk.ai", _hash_pw_internal("admin123"), now_iso),
        )

    # 2. Default demo wholesale distributor seller (S0001)
    demo_email = config.DEMO_USERNAME.lower()
    user_row = conn.execute("SELECT user_id FROM users WHERE email = ?", (demo_email,)).fetchone()
    if not user_row:
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, role, full_name, created_at) VALUES (?, ?, 'seller', 'Bharat Building Materials Owner', ?)",
            (demo_email, _hash_pw_internal(config.DEMO_PASSWORD), now_iso),
        )
        uid = cur.lastrowid
    else:
        uid = user_row["user_id"]

    if not conn.execute("SELECT 1 FROM sellers WHERE seller_id = ?", (DEFAULT_SELLER_ID,)).fetchone():
        conn.execute(
            "INSERT INTO sellers (seller_id, user_id, business_name, slug, is_onboarded, is_published, created_at) VALUES (?, ?, ?, ?, 1, 1, ?)",
            (DEFAULT_SELLER_ID, uid, "Bharat Building Materials", "bharat-building-materials", now_iso),
        )

    if not conn.execute("SELECT 1 FROM business_industries WHERE industry_id = 'wholesale_distributor'").fetchone():
        conn.execute(
            """
            INSERT INTO business_industries (industry_id, name, category, terminology_json, workflows_json, product_fields_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "wholesale_distributor",
                "Wholesale Distribution",
                "B2B Trade & Supply",
                json.dumps(["udhaar", "credit limit", "bulk order", "dispatch", "godown", "rate", "stock"]),
                json.dumps(["hinglish_order_parsing", "credit_risk_scoring", "shap_explanation", "stock_reservation"]),
                json.dumps(["unit", "price_inr", "stock_qty", "aliases", "category"]),
            ),
        )

    if not conn.execute("SELECT 1 FROM business_profiles WHERE seller_id = ?", (DEFAULT_SELLER_ID,)).fetchone():
        conn.execute(
            """
            INSERT INTO business_profiles
            (seller_id, business_name, description, industry_id, primary_industry, business_category,
             business_model, products_summary, target_audience, operations_summary, common_questions,
             bot_tasks, onboarding_answers_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                DEFAULT_SELLER_ID,
                "Bharat Building Materials",
                "Wholesale distributor of cement, steel bars, sand, bricks, tiles, and construction materials across Delhi NCR.",
                "wholesale_distributor",
                "Wholesale Distribution",
                "Building Materials & Construction Supply",
                "B2B Wholesale with Cash & Credit (Udhaar) Terms",
                "Ultratech/Ambuja/ACC Cement, TMT Steel Bars, Sand, Bricks, Chuna, Putty, PVC Tanks, GI Pipes",
                "Contractors, builders, hardware retailers",
                "Bulk order dispatch, credit risk scoring, inventory tracking",
                "Stock availability, bulk pricing, udhaar/credit approval, delivery",
                "Parse Hinglish/Hindi/Punjabi orders, check stock, score credit risk",
                json.dumps({"seeded": True}),
                now_iso,
            ),
        )

    if not conn.execute("SELECT 1 FROM ai_bot_configurations WHERE seller_id = ?", (DEFAULT_SELLER_ID,)).fetchone():
        conn.execute(
            """
            INSERT INTO ai_bot_configurations
            (seller_id, bot_name, avatar_emoji, welcome_message, tone, languages, response_length,
             system_instructions, faqs_json, support_instructions, suggested_questions_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                DEFAULT_SELLER_ID,
                "OrderDesk Assistant",
                "🏗️",
                "Hello! Welcome to Bharat Building Materials.\n\nI'm OrderDesk Assistant, your AI assistant. I can help you explore our products, check stock availability, get pricing information, and process your bulk orders.\n\nHow can I help you today?",
                "Professional",
                "English, Hinglish, Hindi, Punjabi",
                "Balanced",
                "You are the wholesale building materials order assistant. Parse Hinglish/Hindi/Punjabi/English orders accurately, check live stock, and apply credit policy.",
                json.dumps([
                    {"q": "Do you offer credit (udhaar)?", "a": "Yes, credit is available for registered trade customers based on payment history and credit limit."},
                    {"q": "What payment modes are accepted?", "a": "We accept Cash, UPI, NEFT, RTGS, and approved Udhaar/Credit."},
                ]),
                "Escalate orders exceeding stock or flagged for manual review to the owner.",
                json.dumps([
                    "bhai 20 bag ultratech cement aur 10 bag chuna bhej do udhaar pe",
                    "Do you have TMT 12mm steel bars in stock?",
                    "What is the price of White Cement?",
                ]),
                now_iso,
            ),
        )


def _seed_from_csv(conn: sqlite3.Connection, force_reseed: bool = False):
    prod_csv = config.DATA_DIR / "products.csv"
    cust_csv = config.DATA_DIR / "customers.csv"
    inv_csv = config.DATA_DIR / "invoices.csv"

    if not (prod_csv.exists() and cust_csv.exists() and inv_csv.exists()):
        return

    conn.execute("BEGIN IMMEDIATE;")
    try:
        if force_reseed:
            conn.execute("DELETE FROM orders WHERE seller_id = ?;", (DEFAULT_SELLER_ID,))
            conn.execute("DELETE FROM audit_log WHERE seller_id = ?;", (DEFAULT_SELLER_ID,))
            conn.execute("DELETE FROM invoices WHERE seller_id = ?;", (DEFAULT_SELLER_ID,))
            conn.execute("DELETE FROM customers WHERE seller_id = ?;", (DEFAULT_SELLER_ID,))
            conn.execute("DELETE FROM products WHERE seller_id = ?;", (DEFAULT_SELLER_ID,))

        prods = pd.read_csv(prod_csv)
        conn.executemany(
            "INSERT OR REPLACE INTO products (product_id, seller_id, name, aliases, unit, price_inr, stock_qty, category) VALUES (?, ?, ?, ?, ?, ?, ?, 'Construction')",
            [(r.product_id, DEFAULT_SELLER_ID, r.name, r.aliases, r.unit, int(r.price_inr), int(r.stock_qty)) for r in prods.itertuples(index=False)],
        )

        custs = pd.read_csv(cust_csv)
        conn.executemany(
            "INSERT OR REPLACE INTO customers (customer_id, seller_id, name, area, owner_gender, business_age, credit_limit) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(r.customer_id, DEFAULT_SELLER_ID, r.name, r.area, r.owner_gender, int(r.business_age), int(r.credit_limit)) for r in custs.itertuples(index=False)],
        )

        invs = pd.read_csv(inv_csv)
        rows = []
        for r in invs.itertuples(index=False):
            paid_date = None if pd.isna(r.paid_date) or str(r.paid_date).strip() == "" else str(r.paid_date)
            days_late = None if pd.isna(r.days_late) else int(r.days_late)
            rows.append((str(r.invoice_id), DEFAULT_SELLER_ID, str(r.customer_id), int(r.amount), str(r.due_date), paid_date, days_late, str(r.status)))
        conn.executemany(
            "INSERT OR REPLACE INTO invoices (invoice_id, seller_id, customer_id, amount, due_date, paid_date, days_late, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise


# ── Auth & Seller Account Helpers ────────────────────────────────────────
def get_user_by_email(email: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        if not row:
            return None
        user = dict(row)
        if user["role"] == "seller":
            s = conn.execute("SELECT * FROM sellers WHERE user_id = ?", (user["user_id"],)).fetchone()
            if s:
                user["seller"] = dict(s)
                user["seller_id"] = s["seller_id"]
        elif user["role"] == "customer":
            c = conn.execute("SELECT * FROM customers WHERE user_id = ?", (user["user_id"],)).fetchone()
            if c:
                user["customer_id"] = c["customer_id"]
                user["seller_id"] = c["seller_id"]
        return user


def create_seller_account(email: str, password_hash: str, full_name: str, business_name: str, slug: str, db_path: Optional[Path] = None) -> dict:
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise ValueError("An account with this email already exists.")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, role, full_name, created_at) VALUES (?, ?, 'seller', ?, ?)",
                (email, password_hash, full_name, now_iso),
            )
            uid = cur.lastrowid
            rows = conn.execute("SELECT seller_id FROM sellers").fetchall()
            nums = [int(r["seller_id"][1:]) for r in rows if r["seller_id"].startswith("S") and r["seller_id"][1:].isdigit()]
            seller_id = f"S{(max(nums) + 1) if nums else 1:04d}"

            unique_slug = slug
            suffix = 1
            while conn.execute("SELECT 1 FROM sellers WHERE slug = ?", (unique_slug,)).fetchone():
                unique_slug = f"{slug}-{suffix}"
                suffix += 1

            conn.execute(
                "INSERT INTO sellers (seller_id, user_id, business_name, slug, is_onboarded, is_published, created_at) VALUES (?, ?, ?, ?, 0, 1, ?)",
                (seller_id, uid, business_name, unique_slug, now_iso),
            )
            conn.execute("COMMIT;")
            return get_user_by_email(email, db_path=db_path)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def create_customer_account(email: str, password_hash: str, full_name: str, seller_id: str, db_path: Optional[Path] = None) -> dict:
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise ValueError("An account with this email already exists.")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, role, full_name, created_at) VALUES (?, ?, 'customer', ?, ?)",
                (email, password_hash, full_name, now_iso),
            )
            uid = cur.lastrowid
            rows = conn.execute("SELECT customer_id FROM customers").fetchall()
            nums = [int(r["customer_id"][1:]) for r in rows if r["customer_id"].startswith("C") and r["customer_id"][1:].isdigit()]
            cid = f"C{(max(nums) + 1) if nums else 1:04d}"
            conn.execute(
                "INSERT INTO customers (customer_id, seller_id, user_id, name, email) VALUES (?, ?, ?, ?, ?)",
                (cid, seller_id, uid, full_name, email),
            )
            conn.execute("COMMIT;")
            return get_user_by_email(email, db_path=db_path)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_seller(seller_id_or_slug: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sellers WHERE seller_id = ? OR slug = ?",
            (seller_id_or_slug, seller_id_or_slug),
        ).fetchone()
        return dict(row) if row else None


def list_sellers(published_only: bool = False, db_path: Optional[Path] = None) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        q = """
            SELECT s.*, bp.primary_industry, bp.business_category, bc.bot_name, bc.avatar_emoji
            FROM sellers s
            LEFT JOIN business_profiles bp ON s.seller_id = bp.seller_id
            LEFT JOIN ai_bot_configurations bc ON s.seller_id = bc.seller_id
        """
        if published_only:
            q += " WHERE s.is_published = 1 AND s.is_onboarded = 1"
        q += " ORDER BY s.seller_id"
        return pd.read_sql_query(q, conn)


def get_business_profile(seller_id: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM business_profiles WHERE seller_id = ?", (seller_id,)).fetchone()
        return dict(row) if row else None


def get_bot_config(seller_id: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM ai_bot_configurations WHERE seller_id = ?", (seller_id,)).fetchone()
        return dict(row) if row else None


def save_onboarding_profile_and_bot(
    seller_id: str,
    profile_data: dict,
    industry_data: dict,
    bot_data: dict,
    db_path: Optional[Path] = None,
):
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO business_industries
                (industry_id, name, category, terminology_json, workflows_json, product_fields_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    industry_data["industry_id"],
                    industry_data["name"],
                    industry_data["category"],
                    json.dumps(industry_data["terminology"]),
                    json.dumps(industry_data["workflows"]),
                    json.dumps(industry_data["product_fields"]),
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO business_profiles
                (seller_id, business_name, description, industry_id, primary_industry, business_category,
                 business_model, products_summary, target_audience, operations_summary, common_questions,
                 bot_tasks, onboarding_answers_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seller_id,
                    profile_data["business_name"],
                    profile_data["description"],
                    industry_data["industry_id"],
                    profile_data["primary_industry"],
                    profile_data["business_category"],
                    profile_data["business_model"],
                    profile_data["products_summary"],
                    profile_data["target_audience"],
                    profile_data["operations_summary"],
                    profile_data["common_questions"],
                    profile_data["bot_tasks"],
                    json.dumps(profile_data.get("onboarding_answers", {})),
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO ai_bot_configurations
                (seller_id, bot_name, avatar_emoji, logo_url, welcome_message, tone, languages, response_length,
                 system_instructions, faqs_json, support_instructions, suggested_questions_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seller_id,
                    bot_data["bot_name"],
                    bot_data.get("avatar_emoji", "🤖"),
                    bot_data.get("logo_url", ""),
                    bot_data["welcome_message"],
                    bot_data.get("tone", "Professional"),
                    bot_data.get("languages", "English"),
                    bot_data.get("response_length", "Balanced"),
                    bot_data["system_instructions"],
                    json.dumps(bot_data.get("faqs", [])),
                    bot_data.get("support_instructions", ""),
                    json.dumps(bot_data.get("suggested_questions", [])),
                    now_iso,
                ),
            )
            conn.execute(
                "UPDATE sellers SET business_name = ?, is_onboarded = 1 WHERE seller_id = ?",
                (profile_data["business_name"], seller_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def update_bot_config(seller_id: str, updates: dict, db_path: Optional[Path] = None):
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                UPDATE ai_bot_configurations
                SET bot_name = ?, avatar_emoji = ?, logo_url = ?, welcome_message = ?,
                    tone = ?, languages = ?, response_length = ?, system_instructions = ?,
                    faqs_json = ?, support_instructions = ?, suggested_questions_json = ?, updated_at = ?
                WHERE seller_id = ?
                """,
                (
                    updates["bot_name"],
                    updates.get("avatar_emoji", "🤖"),
                    updates.get("logo_url", ""),
                    updates["welcome_message"],
                    updates["tone"],
                    updates["languages"],
                    updates["response_length"],
                    updates["system_instructions"],
                    json.dumps(updates.get("faqs", [])),
                    updates.get("support_instructions", ""),
                    json.dumps(updates.get("suggested_questions", [])),
                    now_iso,
                    seller_id,
                ),
            )
            if updates.get("business_name"):
                conn.execute("UPDATE sellers SET business_name = ? WHERE seller_id = ?", (updates["business_name"], seller_id))
                conn.execute("UPDATE business_profiles SET business_name = ? WHERE seller_id = ?", (updates["business_name"], seller_id))
            if "is_published" in updates:
                conn.execute("UPDATE sellers SET is_published = ? WHERE seller_id = ?", (int(updates["is_published"]), seller_id))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


# ── Catalog operations (Multi-tenant + Legacy Backward Compatible) ───────
def get_catalog(db_path: Optional[Path] = None, seller_id: str = DEFAULT_SELLER_ID) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM products WHERE seller_id = ? ORDER BY product_id",
            conn,
            params=(seller_id,),
        )


def add_product(
    name: str,
    aliases: str,
    unit: str,
    price_inr: int,
    stock_qty: int,
    db_path: Optional[Path] = None,
    seller_id: str = DEFAULT_SELLER_ID,
    description: str = "",
    category: str = "General",
    image_url: str = "",
    variants: Optional[dict] = None,
    specs: Optional[dict] = None,
) -> str:
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            rows = conn.execute("SELECT product_id FROM products").fetchall()
            nums = [int(r["product_id"][1:]) for r in rows if r["product_id"].startswith("P") and r["product_id"][1:].isdigit()]
            next_id = f"P{(max(nums) + 1) if nums else 1:04d}"
            conn.execute(
                """
                INSERT INTO products
                (product_id, seller_id, name, aliases, unit, price_inr, stock_qty, description, category, image_url, variants_json, specs_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_id,
                    seller_id,
                    name.strip(),
                    aliases.strip().lower(),
                    unit,
                    int(price_inr),
                    int(stock_qty),
                    description.strip(),
                    category.strip() or "General",
                    image_url.strip(),
                    json.dumps(variants or {}),
                    json.dumps(specs or {}),
                ),
            )
            conn.execute("COMMIT;")
            return next_id
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def update_product(
    product_id: str,
    seller_id: str,
    name: str,
    aliases: str,
    unit: str,
    price_inr: int,
    stock_qty: int,
    description: str = "",
    category: str = "General",
    variants: Optional[dict] = None,
    specs: Optional[dict] = None,
    db_path: Optional[Path] = None,
):
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                UPDATE products
                SET name = ?, aliases = ?, unit = ?, price_inr = ?, stock_qty = ?,
                    description = ?, category = ?, variants_json = ?, specs_json = ?
                WHERE product_id = ? AND seller_id = ?
                """,
                (
                    name.strip(),
                    aliases.strip().lower(),
                    unit,
                    int(price_inr),
                    int(stock_qty),
                    description.strip(),
                    category.strip() or "General",
                    json.dumps(variants or {}),
                    json.dumps(specs or {}),
                    product_id,
                    seller_id,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def update_stock(product_id: str, new_stock: int, db_path: Optional[Path] = None, seller_id: Optional[str] = None):
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if seller_id:
                conn.execute("UPDATE products SET stock_qty = ? WHERE product_id = ? AND seller_id = ?", (int(new_stock), product_id, seller_id))
            else:
                conn.execute("UPDATE products SET stock_qty = ? WHERE product_id = ?", (int(new_stock), product_id))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def delete_product(product_id: str, db_path: Optional[Path] = None, seller_id: Optional[str] = None):
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if seller_id:
                conn.execute("DELETE FROM products WHERE product_id = ? AND seller_id = ?", (product_id, seller_id))
            else:
                conn.execute("DELETE FROM products WHERE product_id = ?", (product_id,))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def clear_catalog(db_path: Optional[Path] = None, seller_id: str = DEFAULT_SELLER_ID):
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute("DELETE FROM products WHERE seller_id = ?;", (seller_id,))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def restore_default_catalog(db_path: Optional[Path] = None):
    prod_csv = config.DATA_DIR / "products.csv"
    if not prod_csv.exists():
        raise FileNotFoundError("data/products.csv not found.")
    prods = pd.read_csv(prod_csv)
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute("DELETE FROM products WHERE seller_id = ?;", (DEFAULT_SELLER_ID,))
            conn.executemany(
                "INSERT INTO products (product_id, seller_id, name, aliases, unit, price_inr, stock_qty, category) VALUES (?, ?, ?, ?, ?, ?, ?, 'Construction')",
                [(r.product_id, DEFAULT_SELLER_ID, r.name, r.aliases, r.unit, int(r.price_inr), int(r.stock_qty)) for r in prods.itertuples(index=False)],
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


# ── Services CRUD (per seller) ───────────────────────────────────────────
def get_services(seller_id: str, db_path: Optional[Path] = None) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM services WHERE seller_id = ? ORDER BY service_id",
            conn,
            params=(seller_id,),
        )


def add_service(
    seller_id: str,
    name: str,
    description: str,
    category: str,
    price_inr: int,
    duration_or_sla: str = "",
    specs: Optional[dict] = None,
    db_path: Optional[Path] = None,
) -> int:
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                INSERT INTO services (seller_id, name, description, category, price_inr, duration_or_sla, specifications_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (seller_id, name.strip(), description.strip(), category.strip() or "General", int(price_inr), duration_or_sla.strip(), json.dumps(specs or {})),
            )
            conn.execute("COMMIT;")
            return int(cur.lastrowid)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def delete_service(service_id: int, seller_id: str, db_path: Optional[Path] = None):
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute("DELETE FROM services WHERE service_id = ? AND seller_id = ?", (int(service_id), seller_id))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


# ── Conversations, Messages, Enquiries, Analytics (per seller) ───────────
def get_or_create_conversation(
    seller_id: str,
    customer_id: str,
    customer_name: str,
    channel: str = "web_chat",
    db_path: Optional[Path] = None,
) -> dict:
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE seller_id = ? AND customer_id = ? AND status != 'resolved' ORDER BY conversation_id DESC LIMIT 1",
            (seller_id, customer_id),
        ).fetchone()
        if row:
            return dict(row)
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                "INSERT INTO conversations (seller_id, customer_id, customer_name, channel, status, created_at, updated_at) VALUES (?, ?, ?, ?, 'open', ?, ?)",
                (seller_id, customer_id, customer_name, channel, now_iso, now_iso),
            )
            cid = cur.lastrowid
            conn.execute("COMMIT;")
            return dict(conn.execute("SELECT * FROM conversations WHERE conversation_id = ?", (cid,)).fetchone())
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def add_message(
    conversation_id: int,
    seller_id: str,
    sender_role: str,
    content: str,
    intent: str = "general",
    confidence: float = 1.0,
    metadata: Optional[dict] = None,
    db_path: Optional[Path] = None,
):
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                INSERT INTO messages (conversation_id, seller_id, sender_role, content, intent, confidence, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (int(conversation_id), seller_id, sender_role, content, intent, float(confidence), json.dumps(metadata or {}), now_iso),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE conversation_id = ?", (now_iso, int(conversation_id)))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_conversation_messages(conversation_id: int, seller_id: str, db_path: Optional[Path] = None) -> list[dict]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? AND seller_id = ? ORDER BY message_id ASC",
            (int(conversation_id), seller_id),
        ).fetchall()
        return [dict(r) for r in rows]


def update_conversation_status(conversation_id: int, seller_id: str, status: str, summary: Optional[str] = None, assigned_to: Optional[str] = None, db_path: Optional[Path] = None):
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute("UPDATE conversations SET status = ?, updated_at = ? WHERE conversation_id = ? AND seller_id = ?", (status, now_iso, int(conversation_id), seller_id))
            if summary is not None:
                conn.execute("UPDATE conversations SET summary = ? WHERE conversation_id = ? AND seller_id = ?", (summary, int(conversation_id), seller_id))
            if assigned_to is not None:
                conn.execute("UPDATE conversations SET assigned_to = ? WHERE conversation_id = ? AND seller_id = ?", (assigned_to, int(conversation_id), seller_id))
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_seller_conversations(seller_id: str, db_path: Optional[Path] = None) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM conversations WHERE seller_id = ? ORDER BY updated_at DESC",
            conn,
            params=(seller_id,),
        )


def record_enquiry(
    seller_id: str,
    conversation_id: Optional[int],
    customer_id: str,
    customer_name: str,
    enquiry_type: str,
    details: dict,
    db_path: Optional[Path] = None,
) -> int:
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                INSERT INTO enquiries (seller_id, conversation_id, customer_id, customer_name, enquiry_type, details_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'new', ?)
                """,
                (seller_id, conversation_id, customer_id, customer_name, enquiry_type, json.dumps(details), now_iso),
            )
            conn.execute("COMMIT;")
            return int(cur.lastrowid)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_seller_enquiries(seller_id: str, db_path: Optional[Path] = None) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM enquiries WHERE seller_id = ? ORDER BY enquiry_id DESC",
            conn,
            params=(seller_id,),
        )


def record_analytics_event(seller_id: str, event_type: str, intent: str, was_answered: bool, response_ms: int = 0, db_path: Optional[Path] = None):
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                "INSERT INTO bot_analytics (seller_id, event_type, intent, was_answered, response_ms, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (seller_id, event_type, intent, int(was_answered), int(response_ms), now_iso),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_seller_dashboard_stats(seller_id: str, db_path: Optional[Path] = None) -> dict:
    with get_conn(db_path) as conn:
        total_convs = conn.execute("SELECT COUNT(*) FROM conversations WHERE seller_id = ?", (seller_id,)).fetchone()[0]
        open_convs = conn.execute("SELECT COUNT(*) FROM conversations WHERE seller_id = ? AND status IN ('open', 'escalated', 'human_takeover')", (seller_id,)).fetchone()[0]
        total_custs = conn.execute("SELECT COUNT(*) FROM customers WHERE seller_id = ?", (seller_id,)).fetchone()[0]
        total_enq = conn.execute("SELECT COUNT(*) FROM enquiries WHERE seller_id = ?", (seller_id,)).fetchone()[0]
        total_orders = conn.execute("SELECT COUNT(*) FROM orders WHERE seller_id = ?", (seller_id,)).fetchone()[0]
        pending_orders = conn.execute("SELECT COUNT(*) FROM audit_log WHERE seller_id = ? AND decision = 'MANUAL_REVIEW' AND override_decision IS NULL", (seller_id,)).fetchone()[0]
        revenue = conn.execute("SELECT COALESCE(SUM(order_total), 0) FROM orders WHERE seller_id = ?", (seller_id,)).fetchone()[0]
        bot_msgs = conn.execute("SELECT COUNT(*) FROM bot_analytics WHERE seller_id = ?", (seller_id,)).fetchone()[0]
        answered_msgs = conn.execute("SELECT COUNT(*) FROM bot_analytics WHERE seller_id = ? AND was_answered = 1", (seller_id,)).fetchone()[0]
        return {
            "total_conversations": int(total_convs),
            "open_conversations": int(open_convs),
            "total_customers": int(total_custs),
            "total_enquiries": int(total_enq),
            "total_orders": int(total_orders),
            "pending_orders": int(pending_orders),
            "total_revenue": int(revenue),
            "bot_queries": int(bot_msgs),
            "bot_answer_rate": round((answered_msgs / bot_msgs) * 100, 1) if bot_msgs else 100.0,
        }


# ── Customer & Invoice operations (Preserved + Tenant-Aware) ─────────────
def get_customers(db_path: Optional[Path] = None, seller_id: str = DEFAULT_SELLER_ID) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM customers WHERE seller_id = ? ORDER BY customer_id",
            conn,
            params=(seller_id,),
        )


def get_unpaid_balance(customer_id: str, db_path: Optional[Path] = None) -> int:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS bal FROM invoices WHERE customer_id = ? AND status = 'unpaid'",
            (customer_id,),
        ).fetchone()
        return int(row["bal"])


def compute_customer_features_from_invoices(
    customer_row: dict,
    invoices_df: pd.DataFrame,
    as_of_date: Optional[str] = None,
) -> dict:
    inv = invoices_df.copy()
    if as_of_date is not None:
        inv = inv[inv["due_date"] < as_of_date]

    paid_inv = inv[inv["status"] == "paid"].copy()
    unpaid_inv = inv[inv["status"] == "unpaid"].copy()

    inv_count = len(paid_inv)
    outstanding_balance = int(unpaid_inv["amount"].sum()) if not unpaid_inv.empty else 0
    credit_limit = max(int(customer_row.get("credit_limit", 0)), 1)
    outstanding_pct_limit = min(outstanding_balance / credit_limit, 5.0)
    available_credit = credit_limit - outstanding_balance

    if inv_count == 0:
        return {
            "customer_id": customer_row["customer_id"],
            "invoice_count": 0,
            "avg_days_late": 0.0,
            "std_days_late": 0.0,
            "pct_on_time": 1.0,
            "pct_very_late": 0.0,
            "avg_invoice_amount": 0.0,
            "outstanding_balance": outstanding_balance,
            "outstanding_pct_limit": outstanding_pct_limit,
            "available_credit": available_credit,
            "recent_late_count": 0,
            "order_frequency": 0.0,
            "business_age": int(customer_row.get("business_age", 1)),
            "credit_limit": credit_limit,
            "has_enough_data": 0,
        }

    days_late = paid_inv["days_late"].astype(float)
    is_late = (days_late > config.LATE_THRESHOLD_DAYS).astype(int)
    very_late = (days_late > 20).astype(int)

    paid_sorted = paid_inv.sort_values("due_date")
    recent_late_count = int((paid_sorted.tail(5)["days_late"].astype(float) > config.LATE_THRESHOLD_DAYS).sum())

    dates = pd.to_datetime(inv["due_date"])
    span_months = max((dates.max() - dates.min()).days / 30.0, 1.0)
    order_freq = len(inv) / span_months

    return {
        "customer_id": customer_row["customer_id"],
        "invoice_count": inv_count,
        "avg_days_late": float(days_late.mean()),
        "std_days_late": float(days_late.std(ddof=0)) if inv_count > 1 else 0.0,
        "pct_on_time": float(1.0 - is_late.mean()),
        "pct_very_late": float(very_late.mean()),
        "avg_invoice_amount": float(paid_inv["amount"].mean()),
        "outstanding_balance": outstanding_balance,
        "outstanding_pct_limit": float(outstanding_pct_limit),
        "available_credit": available_credit,
        "recent_late_count": recent_late_count,
        "order_frequency": float(order_freq),
        "business_age": int(customer_row.get("business_age", 1)),
        "credit_limit": credit_limit,
        "has_enough_data": 1 if inv_count >= config.MIN_INVOICES else 0,
    }


def get_live_customer_features(customer_id: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_conn(db_path) as conn:
        cust = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        if not cust:
            return None
        inv_df = pd.read_sql_query(
            "SELECT * FROM invoices WHERE customer_id = ?",
            conn,
            params=(customer_id,),
        )
        return compute_customer_features_from_invoices(dict(cust), inv_df, as_of_date=None)


# ── Transactional order confirmation & Audit logging ─────────────────────
def confirm_order_transaction(
    customer_id: str,
    customer_name: str,
    items: list,
    order_total: int,
    payment_type: str,
    decision: str,
    approved_amount: int,
    advance_req: int,
    operator: str,
    db_path: Optional[Path] = None,
    seller_id: str = DEFAULT_SELLER_ID,
) -> int:
    matched_items = [i for i in items if i.get("matched")]
    if not matched_items:
        raise ValueError("Cannot confirm an order with no matched items.")

    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for item in matched_items:
                pid = item["product_id"]
                qty = int(item["quantity"])
                row = conn.execute("SELECT name, stock_qty FROM products WHERE product_id = ? AND seller_id = ?", (pid, seller_id)).fetchone()
                if not row:
                    raise ValueError(f"Product {pid} not found for this seller.")
                if row["stock_qty"] < qty:
                    raise ValueError(
                        f"Insufficient stock for {row['name']}: requested {qty}, available {row['stock_qty']}."
                    )
                conn.execute(
                    "UPDATE products SET stock_qty = stock_qty - ? WHERE product_id = ? AND seller_id = ?",
                    (qty, pid, seller_id),
                )

            cur = conn.execute(
                """
                INSERT INTO orders
                (seller_id, created_at, customer_id, customer_name, items_json, order_total, payment_type, decision, approved_amount, advance_req, operator)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seller_id,
                    now_iso,
                    customer_id,
                    customer_name,
                    json.dumps(matched_items),
                    int(order_total),
                    payment_type,
                    decision,
                    int(approved_amount),
                    int(advance_req),
                    operator,
                ),
            )
            order_id = cur.lastrowid
            conn.execute("COMMIT;")
            return int(order_id)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def record_decision_audit(
    customer_id: str,
    raw_message: str,
    parsed_order: dict,
    decision: str,
    risk_score: Optional[float],
    reason_codes: list,
    operator: str,
    db_path: Optional[Path] = None,
    seller_id: str = DEFAULT_SELLER_ID,
) -> int:
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                INSERT INTO audit_log
                (seller_id, created_at, customer_id, raw_message, parsed_json, decision, risk_score, reason_codes, operator)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seller_id,
                    now_iso,
                    customer_id,
                    raw_message,
                    json.dumps(parsed_order, default=str),
                    decision,
                    float(risk_score) if risk_score is not None else None,
                    json.dumps(reason_codes),
                    operator,
                ),
            )
            conn.execute("COMMIT;")
            return int(cur.lastrowid)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def override_decision(
    audit_id: int,
    new_decision: str,
    override_reason: str,
    operator: str,
    db_path: Optional[Path] = None,
    seller_id: Optional[str] = None,
):
    if not override_reason.strip():
        raise ValueError("Override reason is mandatory.")
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if seller_id:
                conn.execute(
                    """
                    UPDATE audit_log
                    SET override_decision = ?, override_reason = ?, overridden_by = ?, overridden_at = ?
                    WHERE audit_id = ? AND seller_id = ?
                    """,
                    (new_decision, override_reason.strip(), operator, now_iso, int(audit_id), seller_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE audit_log
                    SET override_decision = ?, override_reason = ?, overridden_by = ?, overridden_at = ?
                    WHERE audit_id = ?
                    """,
                    (new_decision, override_reason.strip(), operator, now_iso, int(audit_id)),
                )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_audit_log(limit: int = 100, db_path: Optional[Path] = None, seller_id: str = DEFAULT_SELLER_ID) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM audit_log WHERE seller_id = ? ORDER BY audit_id DESC LIMIT ?",
            conn,
            params=(seller_id, int(limit)),
        )


def get_confirmed_orders(limit: int = 200, db_path: Optional[Path] = None, seller_id: str = DEFAULT_SELLER_ID) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM orders WHERE seller_id = ? ORDER BY order_id DESC LIMIT ?",
            conn,
            params=(seller_id, int(limit)),
        )

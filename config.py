"""
config.py – Single source of truth for all thresholds, paths, and settings.
Import this everywhere instead of hardcoding magic numbers or relative paths.
"""

import os
from pathlib import Path

# ── Project paths (always relative to this file, not cwd) ────────────────
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DB_PATH = ROOT / "orderdesk.db"

# ── Temporal split for model training ────────────────────────────────────
TRAINING_CUTOFF = "2024-09-01"     # features built from invoices BEFORE this
LABEL_WINDOW_END = "2025-01-01"    # label = any late payment in [cutoff, end)
LATE_THRESHOLD_DAYS = 7            # >7 days late = "late"

# ── Risk model decision thresholds ───────────────────────────────────────
RISK_LOW = 0.30       # score < RISK_LOW               -> APPROVE (if credit & stock OK)
RISK_MEDIUM = 0.55    # RISK_LOW <= score < RISK_MEDIUM -> REDUCE_CREDIT
RISK_HIGH = 0.75      # RISK_MEDIUM <= score < RISK_HIGH -> ADVANCE_PAYMENT
                      # score >= RISK_HIGH              -> MANUAL_REVIEW

ADVANCE_PAYMENT_PCT = 0.30  # 30% advance when risk is in [RISK_MEDIUM, RISK_HIGH)
MIN_INVOICES = 3            # fewer historical invoices -> "insufficient data - manual review"

# ── Order safety limits ──────────────────────────────────────────────────
MAX_ORDER_QTY = 10_000      # any single line > this triggers manual review
MIN_ORDER_QTY = 1

# ── Matching ─────────────────────────────────────────────────────────────
FUZZY_THRESHOLD = 72        # minimum token match score to accept a product
AMBIGUITY_GAP = 6           # top candidates within this many points -> ask clarification

# ── Demo authentication (override via env vars in deployment) ────────────
DEMO_USERNAME = os.environ.get("ORDERDESK_USER", "distributor")
DEMO_PASSWORD = os.environ.get("ORDERDESK_PASS", "orderdesk123")

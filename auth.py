"""
auth.py – Password hashing, user registration, login, and role-based access control.

Uses stdlib PBKDF2-HMAC-SHA256 with a random 16-byte salt per user.
Roles: 'admin', 'seller', 'customer'.
"""

import hashlib
import hmac
import os
import re
from pathlib import Path
from typing import Optional

import db


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if not password or len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")
    if salt is None:
        salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against stored 'salt$hash'."""
    try:
        salt_hex, dk_hex = stored_hash.split("$", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def make_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "business"


def register_seller(
    email: str,
    password: str,
    full_name: str,
    business_name: str,
    db_path: Optional[Path] = None,
) -> dict:
    """Create a new seller user + seller tenant record (un-onboarded)."""
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean:
        raise ValueError("Please enter a valid email address.")
    if not business_name.strip():
        raise ValueError("Business name is required.")

    pw_hash = hash_password(password)
    return db.create_seller_account(
        email=email_clean,
        password_hash=pw_hash,
        full_name=full_name.strip() or business_name.strip(),
        business_name=business_name.strip(),
        slug=make_slug(business_name),
        db_path=db_path,
    )


def register_customer_user(
    email: str,
    password: str,
    full_name: str,
    seller_id: str,
    db_path: Optional[Path] = None,
) -> dict:
    """Register a customer user scoped to a seller (or platform-wide customer)."""
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean:
        raise ValueError("Please enter a valid email address.")
    pw_hash = hash_password(password)
    return db.create_customer_account(
        email=email_clean,
        password_hash=pw_hash,
        full_name=full_name.strip() or email_clean.split("@")[0],
        seller_id=seller_id,
        db_path=db_path,
    )


def authenticate(identifier: str, password: str, db_path: Optional[Path] = None) -> Optional[dict]:
    """
    Authenticate by email (or legacy demo username 'distributor').
    Returns user dict (with seller_id if seller) or None.
    """
    ident = identifier.strip().lower()
    user = db.get_user_by_email(ident, db_path=db_path)
    if not user:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return user

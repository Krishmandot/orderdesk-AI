"""
ai_service.py – Configurable LLM Provider Abstraction & Google Gemini Free-Tier Service.

Features:
  - Uses official `google-genai` SDK when installed, with automatic REST API v1beta
    fallback via `requests` so it works out of the box.
  - Reads GEMINI_API_KEY and optional GEMINI_MODEL (default: gemini-2.5-flash) from
    environment or .env file. Never exposes or logs API keys.
  - Structured tool/function calling loop where the backend validates and executes
    every database lookup or order action.
  - Free-tier quota management: request/token tracking, exponential backoff retries,
    TTL response caching, and graceful fallback to the local conversational engine.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

import requests

import config

# ── Load .env if present (without requiring python-dotenv) ───────────────
def _load_dotenv():
    env_path = config.ROOT / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ and v:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv()

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


class QuotaExceededError(RuntimeError):
    """Raised when Gemini API free-tier quota or rate limit is exhausted."""


class AIUsageTracker:
    """In-memory usage & rate-limit tracker for free-tier visibility."""

    def __init__(self):
        self.requests_total = 0
        self.requests_succeeded = 0
        self.requests_failed = 0
        self.quota_hits = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.last_error = ""
        self.cache_hits = 0

    def snapshot(self) -> dict:
        return {
            "requests_total": self.requests_total,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "quota_hits": self.quota_hits,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "cache_hits": self.cache_hits,
            "last_error": self.last_error,
            "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "model": os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        }


USAGE_TRACKER = AIUsageTracker()
_RESPONSE_CACHE: dict[str, tuple[float, str]] = {}
_CACHE_TTL_SECONDS = 120


def get_usage_stats() -> dict:
    return USAGE_TRACKER.snapshot()


class AIProvider:
    """Abstract provider interface so models/providers can be swapped cleanly."""

    def is_available(self) -> bool:
        return False

    def generate_with_tools(
        self,
        system_instruction: str,
        history: list[dict],
        user_message: str,
        tool_declarations: list[dict],
        tool_executor: Callable[[str, dict], dict],
        max_tool_rounds: int = 4,
    ) -> Optional[str]:
        raise NotImplementedError


class GeminiProvider(AIProvider):
    """Google Gemini Developer API provider (official SDK + REST fallback)."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self._api_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        self.model = (model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip()

    def is_available(self) -> bool:
        return bool(self._api_key)

    def generate_with_tools(
        self,
        system_instruction: str,
        history: list[dict],
        user_message: str,
        tool_declarations: list[dict],
        tool_executor: Callable[[str, dict], dict],
        max_tool_rounds: int = 4,
    ) -> Optional[str]:
        if not self.is_available():
            return None

        # Check short-lived cache only for stateless FAQ-like single-turn queries without history
        cache_key = f"{self.model}:{hash(system_instruction)}:{user_message.strip().lower()}"
        if not history and cache_key in _RESPONSE_CACHE:
            ts, cached_reply = _RESPONSE_CACHE[cache_key]
            if time.time() - ts < _CACHE_TTL_SECONDS:
                USAGE_TRACKER.cache_hits += 1
                return cached_reply

        contents = []
        # Keep only last 8 messages to stay well within free-tier token quotas
        for m in history[-8:]:
            role = "user" if m.get("sender_role") == "customer" else "model"
            contents.append({"role": role, "parts": [{"text": str(m.get("content", ""))}]})
        contents.append({"role": "user", "parts": [{"text": user_message}]})

        tools_payload = [{"functionDeclarations": tool_declarations}] if tool_declarations else None

        for _ in range(max_tool_rounds):
            resp_json = self._call_gemini_with_retry(system_instruction, contents, tools_payload)
            candidates = resp_json.get("candidates") or []
            if not candidates:
                return None

            content = candidates[0].get("content") or {}
            parts = content.get("parts") or []
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text_parts = [p.get("text", "") for p in parts if "text" in p]
                final_text = "\n".join(t for t in text_parts if t).strip()
                if final_text and not history:
                    _RESPONSE_CACHE[cache_key] = (time.time(), final_text)
                return final_text or None

            # Execute every backend-validated tool call
            fn_responses = []
            for fc in fn_calls:
                fn_name = fc.get("name", "")
                fn_args = fc.get("args") or {}
                try:
                    result = tool_executor(fn_name, fn_args)
                except Exception as exc:
                    result = {"error": str(exc)}
                fn_responses.append({
                    "functionResponse": {
                        "name": fn_name,
                        "response": {"result": result},
                    }
                })
            contents.append({"role": "user", "parts": fn_responses})

        return None

    def _call_gemini_with_retry(self, system_instruction: str, contents: list, tools_payload: Optional[list]) -> dict:
        last_exc = None
        for attempt in range(3):
            USAGE_TRACKER.requests_total += 1
            try:
                resp_json = self._dispatch_request(system_instruction, contents, tools_payload)
                USAGE_TRACKER.requests_succeeded += 1
                meta = resp_json.get("usageMetadata") or {}
                USAGE_TRACKER.prompt_tokens += int(meta.get("promptTokenCount", 0))
                USAGE_TRACKER.output_tokens += int(meta.get("candidatesTokenCount", 0))
                return resp_json
            except QuotaExceededError as qe:
                USAGE_TRACKER.quota_hits += 1
                USAGE_TRACKER.requests_failed += 1
                USAGE_TRACKER.last_error = "Gemini free-tier quota/rate limit reached; using local fallback."
                last_exc = qe
                if attempt < 2:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise
            except Exception as exc:
                USAGE_TRACKER.requests_failed += 1
                USAGE_TRACKER.last_error = "Gemini API temporarily unavailable; using local fallback."
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.8 * (2 ** attempt))
                    continue
                raise
        raise last_exc or RuntimeError("Gemini call failed")

    def _dispatch_request(self, system_instruction: str, contents: list, tools_payload: Optional[list]) -> dict:
        # Prefer official google-genai SDK if installed
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self._api_key)
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": 0.4,
            }
            if tools_payload:
                cfg_kwargs["tools"] = tools_payload
            resp = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return resp.model_dump()
        except ImportError:
            pass
        except Exception as sdk_exc:
            msg = str(sdk_exc).lower()
            if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                raise QuotaExceededError("Gemini quota exceeded") from sdk_exc
            raise

        # Official Gemini Developer REST API v1beta fallback (never logs API key)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 600},
        }
        if tools_payload:
            body["tools"] = tools_payload

        r = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key},
            json=body,
            timeout=12,
        )
        if r.status_code == 429:
            raise QuotaExceededError("Gemini API rate limit / quota exceeded (429)")
        if r.status_code in (401, 403):
            raise PermissionError("Invalid or unauthorized GEMINI_API_KEY")
        if r.status_code >= 400:
            raise RuntimeError(f"Gemini API error HTTP {r.status_code}")
        return r.json()


def get_ai_provider() -> AIProvider:
    """Return the active configured AIProvider (Gemini if key present, else base)."""
    gem = GeminiProvider()
    if gem.is_available():
        return gem
    return AIProvider()

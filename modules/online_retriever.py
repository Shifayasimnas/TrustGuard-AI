"""Optional online evidence retrieval using the Google Fact Check Tools API."""

from __future__ import annotations

import os
import re
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

FACT_CHECK_ENDPOINT = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
_KEY_QUERY_RE = re.compile(r"([?&]key=)[^&\s]+", re.IGNORECASE)


def _redact_secrets(message: str, api_key: str) -> str:
    """Remove any API key or ?key= query parameter from error messages."""
    redacted = _KEY_QUERY_RE.sub(r"\1[REDACTED]", message or "")
    if api_key:
        redacted = redacted.replace(api_key, "[REDACTED]")
    return redacted


def get_fact_check_api_key(override_key: str | None = None) -> str:
    """Return an override, environment variable, or Streamlit Cloud secret."""
    if override_key and override_key.strip():
        return override_key.strip()
    env_key = (os.getenv("GOOGLE_FACT_CHECK_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        return str(st.secrets.get("GOOGLE_FACT_CHECK_API_KEY", "")).strip()
    except Exception:
        # Streamlit raises when no secrets file is configured; offline mode is expected.
        return ""


def search_google_fact_check(
    query: str,
    api_key: str | None = None,
    language_code: str = "en",
    page_size: int = 5,
    timeout: int = 10,
) -> dict[str, Any]:
    """Query Google Fact Check Tools API if an API key is configured.

    Never fabricates claims or URLs if credentials, network, or matches are absent.
    """
    cleaned_query = (query or "").strip()
    resolved_key = get_fact_check_api_key(api_key)

    if not cleaned_query:
        return {
            "status": "empty_query",
            "message": "No claim text provided for online lookup.",
            "results": [],
        }

    if not resolved_key:
        return {
            "status": "not_configured",
            "message": (
                "GOOGLE_FACT_CHECK_API_KEY is not set. Online fact-check lookup was skipped "
                "and TrustGuard AI is operating in local/offline mode."
            ),
            "results": [],
        }

    params = {
        "query": cleaned_query,
        "key": resolved_key,
        "languageCode": language_code,
        "pageSize": page_size,
    }
    try:
        resp = requests.get(FACT_CHECK_ENDPOINT, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        safe_msg = _redact_secrets(str(exc), resolved_key)
        return {
            "status": "unavailable",
            "message": f"Online fact-check lookup could not complete: {safe_msg}",
            "results": [],
        }
    except ValueError as exc:
        safe_msg = _redact_secrets(str(exc), resolved_key)
        return {
            "status": "invalid_response",
            "message": f"Unexpected JSON response from Fact Check API: {safe_msg}",
            "results": [],
        }

    raw_claims = payload.get("claims") or []
    parsed: list[dict[str, Any]] = []
    for entry in raw_claims:
        claim_text = entry.get("text", "")
        claimant = entry.get("claimant", "")
        for review in entry.get("claimReview") or []:
            publisher_obj = review.get("publisher") or {}
            publisher = publisher_obj.get("name") or publisher_obj.get("site") or "Unknown publisher"
            url = review.get("url") or ""
            if not url:
                continue
            parsed.append(
                {
                    "source_type": "online",
                    "publisher": publisher,
                    "title": review.get("title") or claim_text or "Fact-check review",
                    "claim_reviewed": claim_text,
                    "claimant": claimant,
                    "textual_rating": review.get("textualRating") or "",
                    "review_date": review.get("reviewDate") or "",
                    "url": url,
                    "snippet": f"{claim_text} — Rating: {review.get('textualRating', 'N/A')} ({publisher})",
                }
            )

    return {
        "status": "ok",
        "message": (
            f"Retrieved {len(parsed)} verified fact-check record(s)."
            if parsed
            else "No matching fact-check records were returned by Google Fact Check Tools API."
        ),
        "results": parsed,
    }


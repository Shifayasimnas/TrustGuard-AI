"""Text normalization, citation formatting, and evidence deduplication utilities."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+")


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters without altering meaning."""
    if not text:
        return ""
    cleaned = text.replace("\x00", " ").replace("\r", " ").replace("\n", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def extract_domain(url: str) -> str:
    """Extract lowercase hostname from a URL, or return empty string if invalid."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        return (parsed.netloc or "").lower().lstrip("www.")
    except Exception:
        return ""


def strip_urls(text: str) -> str:
    """Remove embedded URLs from claim text for cleaner NLP matching."""
    return clean_text(_URL_RE.sub("", text or ""))


def format_citation(item: dict[str, Any]) -> str:
    """Format a verified evidence record into a human-readable citation string."""
    source_type = item.get("source_type", "source")
    if source_type == "offline":
        doc = item.get("document_name", "Unknown document")
        page = item.get("page_number")
        score = item.get("similarity_score", 0.0)
        page_str = f"p. {page}" if page is not None else "text"
        return f"{doc} ({page_str}, cosine={score:.3f})"

    publisher = item.get("publisher") or extract_domain(item.get("url", "")) or "External source"
    title = item.get("title") or item.get("claim_reviewed") or "Fact-check record"
    url = item.get("url", "")
    if url:
        return f"{publisher} — {title} ({url})"
    return f"{publisher} — {title}"


def deduplicate_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate evidence items while preserving order."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        key = (
            item.get("source_type"),
            item.get("document_name"),
            item.get("page_number"),
            item.get("url"),
            (item.get("snippet") or "")[:120],
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


"""Claim cleaning, atomic claim extraction, and evidence stance evaluation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from utils.source_utils import clean_text, strip_urls

_HASHTAG_RE = re.compile(r"#(\w+)")
_MENTION_RE = re.compile(r"@\w+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "may", "might", "more",
    "most", "must", "my", "no", "not", "now", "of", "on", "or", "our", "out", "over",
    "said", "says", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "up", "very", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your", "use", "using", "used", "also", "because",
}

# Explicit predicate/veracity negation phrases (distinct from noun determiners like "no EXIF")
_PREDICATE_NEGATION_PATTERNS = (
    re.compile(r"\b(?:does|do|did|is|are|was|were|has|have|had|can|could|will|would|should|may|might)\s+not\b"),
    re.compile(r"\b(?:doesn't|don't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|cannot|can't|couldn't|won't|wouldn't|shouldn't)\b"),
    re.compile(r"\b(?:never|false|fake|fabricated|hoax|debunked|refuted|disproved|disproven|untrue|incorrect|inaccurate|impossible|not\s+true|not\s+proof|not\s+prove|no\s+evidence|neither|nor)\b"),
)

_ANTONYM_PAIRS = (
    ({"safe", "harmless"}, {"unsafe", "dangerous", "harmful", "toxic"}),
    ({"effective", "works"}, {"ineffective", "useless", "fails"}),
    ({"increased", "rose", "grew", "expanded", "higher"}, {"decreased", "fell", "declined", "shrank", "lower"}),
    ({"true", "accurate", "real", "genuine", "authentic", "confirmed"}, {"false", "inaccurate", "fake", "fabricated", "debunked", "synthetic"}),
    ({"proves", "prove", "proven", "guarantees", "guarantee"}, {"unproven", "disproves", "disprove"}),
    ({"allowed", "legal", "permitted"}, {"banned", "illegal", "prohibited", "forbidden"}),
)

_STRONG_ASSERTION_WORDS = {"proves", "prove", "every", "all", "always", "never", "guarantees", "100%"}

_FACT_CHECK_CONTRADICT_KEYWORDS = (
    "false", "pants on fire", "fake", "fabricated", "hoax", "altered", "manipulated",
    "doctored", "miscaptioned", "misleading", "incorrect", "inaccurate", "unfounded",
    "satire", "scam", "debunked", "no evidence", "out of context",
)
_FACT_CHECK_SUPPORT_KEYWORDS = (
    "true", "mostly true", "correct", "accurate", "verified", "authentic", "confirmed",
)
_FACT_CHECK_MIXED_KEYWORDS = (
    "partly", "half true", "mixture", "mixed", "missing context", "needs context",
    "unproven", "unverified", "exaggerates",
)


@dataclass
class ClaimExtractionResult:
    """Cleaned claim text and extracted checkable statements."""

    raw_input: str
    cleaned_text: str
    extracted_claims: list[str]
    search_queries: list[str]
    keywords: list[str]
    numbers_detected: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_claim_text(raw_text: str) -> str:
    """Clean social media captions/headlines while preserving factual content."""
    if not raw_text:
        return ""
    text = strip_urls(raw_text)
    text = _MENTION_RE.sub("", text)
    text = _HASHTAG_RE.sub(lambda m: m.group(1).replace("_", " "), text)
    text = re.sub(r"[\"'“”‘’]+", "'", text)
    return clean_text(text)


def extract_keywords(text: str, max_keywords: int = 20) -> list[str]:
    """Extract informative lowercase keywords for evidence matching."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    keywords: list[str] = []
    for tok in tokens:
        if len(tok) <= 2 or tok in _STOPWORDS:
            continue
        if tok not in keywords:
            keywords.append(tok)
        if len(keywords) >= max_keywords:
            break
    return keywords


def extract_claims(raw_text: str) -> ClaimExtractionResult:
    """Clean a user statement/caption and extract atomic checkable claims."""
    cleaned = clean_claim_text(raw_text)
    if not cleaned:
        return ClaimExtractionResult(
            raw_input=raw_text or "",
            cleaned_text="",
            extracted_claims=[],
            search_queries=[],
            keywords=[],
            numbers_detected=[],
        )

    candidates = [clean_text(part) for part in _SENTENCE_SPLIT_RE.split(cleaned)]
    claims: list[str] = []
    for cand in candidates:
        if len(cand) < 8:
            continue
        if cand.endswith("?") and len(extract_keywords(cand)) < 3:
            continue
        if cand not in claims:
            claims.append(cand)

    if not claims:
        claims = [cleaned]

    keywords = extract_keywords(cleaned, max_keywords=12)
    numbers = _NUMBER_RE.findall(cleaned)
    queries = claims[:3]
    if len(claims) > 1 and keywords:
        queries.append(" ".join(keywords[:8]))

    return ClaimExtractionResult(
        raw_input=raw_text,
        cleaned_text=cleaned,
        extracted_claims=claims,
        search_queries=queries,
        keywords=keywords,
        numbers_detected=numbers,
    )


def _classify_fact_check_rating(rating_text: str) -> str:
    r = (rating_text or "").lower().strip()
    if not r:
        return "Context / Unclear"
    if "mostly false" in r:
        return "Contradicting"
    if "mostly true" in r:
        return "Supporting"
    if any(kw in r for kw in _FACT_CHECK_MIXED_KEYWORDS):
        return "Mixed"
    if any(kw in r for kw in _FACT_CHECK_CONTRADICT_KEYWORDS):
        return "Contradicting"
    if any(kw in r for kw in _FACT_CHECK_SUPPORT_KEYWORDS):
        return "Supporting"
    return "Context / Unclear"


def _has_predicate_negation(sentence: str) -> bool:
    s = (sentence or "").lower()
    return any(pat.search(s) for pat in _PREDICATE_NEGATION_PATTERNS)


def _has_antonym_conflict(tokens_a: set[str], tokens_b: set[str]) -> tuple[bool, str]:
    for group_x, group_y in _ANTONYM_PAIRS:
        if (tokens_a & group_x) and (tokens_b & group_y):
            return True, f"opposing terms ({', '.join(sorted(tokens_a & group_x))} vs {', '.join(sorted(tokens_b & group_y))})"
        if (tokens_a & group_y) and (tokens_b & group_x):
            return True, f"opposing terms ({', '.join(sorted(tokens_a & group_y))} vs {', '.join(sorted(tokens_b & group_x))})"
    return False, ""


def _split_years_and_quantities(nums: set[str]) -> tuple[set[str], set[str]]:
    years: set[str] = set()
    quantities: set[str] = set()
    for num in nums:
        clean_n = num.rstrip("%")
        if re.fullmatch(r"(?:19|20)\d{2}", clean_n):
            years.add(clean_n)
        else:
            quantities.add(num)
    return years, quantities


def _best_matching_window(claim_kw: set[str], passage: str) -> tuple[str, set[str], float]:
    """Select the single sentence (or 2-sentence pair) in passage with highest claim coverage."""
    sentences = [clean_text(s) for s in _SENTENCE_SPLIT_RE.split(passage) if clean_text(s)]
    if not sentences:
        sentences = [clean_text(passage)]

    best_text = sentences[0]
    best_overlap: set[str] = set()
    best_ratio = 0.0

    # Evaluate individual sentences first, then adjacent pairs if single sentence is partial
    candidates = list(sentences)
    for i in range(len(sentences) - 1):
        candidates.append(f"{sentences[i]} {sentences[i + 1]}")

    for idx, cand in enumerate(candidates):
        cand_kw = set(extract_keywords(cand, max_keywords=40))
        overlap = claim_kw & cand_kw
        ratio = len(overlap) / max(1, len(claim_kw))
        # Slight preference for single-sentence precision over 2-sentence window on ties
        bonus = 0.01 if idx < len(sentences) else 0.0
        if (ratio + bonus) > (best_ratio + (0.01 if len(best_text) <= len(sentences[0]) else 0.0)) or not best_overlap:
            if ratio > best_ratio or (ratio == best_ratio and len(cand) < len(best_text)):
                best_text = cand
                best_overlap = overlap
                best_ratio = ratio

    return best_text, best_overlap, best_ratio


def _classify_offline_passage(claim: str, passage: str, similarity: float) -> tuple[str, str]:
    """Assess whether an offline passage supports, contradicts, or only gives context.

    TF-IDF similarity alone never marks a claim Supported or Contradicted; stance requires
    sentence-level proposition alignment plus negation/antonym/numeric verification.
    """
    if similarity < 0.16:
        return "Context / Unclear", f"Low retrieval similarity (cosine={similarity:.3f})."

    claim_kw = set(extract_keywords(claim, max_keywords=20))
    if not claim_kw:
        return "Context / Unclear", "Claim has too few content terms for proposition alignment."

    matched_text, overlap, overlap_ratio = _best_matching_window(claim_kw, passage)
    if len(overlap) < 2 or overlap_ratio < 0.40:
        return (
            "Context / Unclear",
            f"Passage is topically nearby (cosine={similarity:.3f}) but covers only "
            f"{len(overlap)}/{len(claim_kw)} claim terms in one window.",
        )

    claim_tokens = set(_TOKEN_RE.findall(claim.lower()))
    matched_tokens = set(_TOKEN_RE.findall(matched_text.lower()))

    # 1. Numeric / year discrepancy on aligned sentence window
    claim_nums = set(_NUMBER_RE.findall(claim))
    matched_nums = set(_NUMBER_RE.findall(matched_text))
    claim_years, claim_qty = _split_years_and_quantities(claim_nums)
    matched_years, matched_qty = _split_years_and_quantities(matched_nums)

    if claim_qty and matched_qty and not (claim_qty & matched_qty):
        return (
            "Contradicting",
            f"Aligned source passage ({len(overlap)}/{len(claim_kw)} claim terms, cosine={similarity:.3f}) "
            f"reports differing figures (claim: {', '.join(sorted(claim_qty))}; "
            f"source: {', '.join(sorted(matched_qty))}).",
        )
    if claim_years and matched_years and not (claim_years & matched_years) and not claim_qty:
        return (
            "Contradicting",
            f"Aligned source passage ({len(overlap)}/{len(claim_kw)} claim terms, cosine={similarity:.3f}) "
            f"reports differing years (claim: {', '.join(sorted(claim_years))}; "
            f"source: {', '.join(sorted(matched_years))}).",
        )

    # 2. Predicate negation mismatch in the aligned window
    claim_neg = _has_predicate_negation(claim)
    matched_neg = _has_predicate_negation(matched_text)
    if claim_neg != matched_neg:
        return (
            "Contradicting",
            f"Aligned source passage (cosine={similarity:.3f}) has opposing predicate negation "
            f"relative to the claim.",
        )

    # 3. Direct antonym opposition (e.g. safe vs dangerous, proves vs unproven)
    has_antonym, antonym_desc = _has_antonym_conflict(claim_tokens, matched_tokens)
    if has_antonym:
        return (
            "Contradicting",
            f"Aligned source passage (cosine={similarity:.3f}) contains {antonym_desc}.",
        )

    # 4. Guard against unsupported absolute/causal overclaims (e.g. "proves every image is genuine")
    extra_strong = (claim_tokens & _STRONG_ASSERTION_WORDS) - matched_tokens
    if extra_strong:
        return (
            "Context / Unclear",
            f"Claim uses strong assertion terms ({', '.join(sorted(extra_strong))}) not substantiated "
            f"in the matched source passage (cosine={similarity:.3f}).",
        )

    # 5. Require strong sentence-level coverage + alignment before marking Supporting
    if similarity >= 0.24 and overlap_ratio >= 0.60 and (claim_neg == matched_neg):
        if not claim_nums or (claim_nums & matched_nums):
            return (
                "Supporting",
                f"Matched source passage aligns on {len(overlap)}/{len(claim_kw)} claim terms "
                f"(cosine={similarity:.3f}) with consistent polarity and figures.",
            )

    return (
        "Context / Unclear",
        f"Topically related passage ({len(overlap)}/{len(claim_kw)} claim terms, cosine={similarity:.3f}), "
        "insufficient for direct confirmation or refutation.",
    )


def evaluate_claim_evidence(
    claim_text: str,
    offline_hits: list[dict[str, Any]],
    online_hits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assess evidence stance and return one of the four required claim statuses."""
    supporting: list[dict[str, Any]] = []
    contradicting: list[dict[str, Any]] = []
    contextual: list[dict[str, Any]] = []

    for hit in offline_hits:
        item = dict(hit)
        sim = float(item.get("similarity_score", 0.0))
        stance, reason = _classify_offline_passage(claim_text, item.get("relevant_text", ""), sim)
        item["stance"] = stance
        item["stance_reason"] = reason
        if stance == "Supporting":
            supporting.append(item)
        elif stance == "Contradicting":
            contradicting.append(item)
        else:
            contextual.append(item)

    has_mixed_online = False
    for hit in online_hits:
        item = dict(hit)
        rating = item.get("textual_rating", "")
        stance = _classify_fact_check_rating(rating)
        item["stance"] = stance
        item["stance_reason"] = f"Fact-check rating: '{rating}'" if rating else "No explicit rating string."
        if stance == "Supporting":
            supporting.append(item)
        elif stance == "Contradicting":
            contradicting.append(item)
        elif stance == "Mixed":
            has_mixed_online = True
            contextual.append(item)
        else:
            contextual.append(item)

    if supporting and contradicting:
        status = "Mixed evidence"
        rationale = "Retrieved sources contain both supporting and contradicting signals."
    elif has_mixed_online and not (supporting or contradicting):
        status = "Mixed evidence"
        rationale = "External fact-check records classify the claim as mixed or missing context."
    elif contradicting and not supporting:
        status = "Contradicted"
        rationale = "Available evidence contains contradiction/refutation signals against the claim."
    elif supporting and not contradicting:
        status = "Supported"
        rationale = "Available evidence aligns with the claim without contradicting findings."
    else:
        status = "Insufficient evidence"
        if offline_hits or online_hits:
            rationale = (
                "Related passages were retrieved, but proposition alignment or rating clarity is "
                "insufficient to confirm or refute the claim."
            )
        else:
            rationale = "No relevant evidence was found in the offline knowledge base or online APIs."

    return {
        "claim_status": status,
        "rationale": rationale,
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "contextual_evidence": contextual,
        "total_evidence_count": len(supporting) + len(contradicting) + len(contextual),
    }

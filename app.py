"""TrustGuard AI — AI-powered image authenticity screening and information verification."""

from __future__ import annotations

import html
import json
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from modules.claim_extractor import evaluate_claim_evidence, extract_claims
from modules.image_detector import (
    AIImageDetector,
    DEFAULT_AI_THRESHOLD,
    DETECTRA_MODEL_PATH,
    DETECTRA_SHA256,
    DETECTRA_URL,
    PE_TINY_MODEL_PATH,
    PE_TINY_URL,
    download_model,
)
from modules.manipulation_checker import analyze_manipulation
from modules.offline_retriever import OfflineKnowledgeBase
from modules.online_retriever import get_fact_check_api_key, search_google_fact_check
from modules.report_generator import (
    build_trust_report,
    render_report_html,
    render_report_pdf_bytes,
)
from utils.image_utils import load_image_from_bytes, read_uploaded_bytes
from utils.source_utils import deduplicate_evidence, format_citation

st.set_page_config(
    page_title="TrustGuard AI | Cyber Forensics & Verification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inline crisp SVG vector icons (no external icon CDN dependencies)
_SVG_ICONS = {
    "shield": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "eye": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>',
    "layers": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2dd4bf" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "claim": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#60a5fa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><path d="m9 15 2 2 4-4"/></svg>',
    "database": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2dd4bf" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
    "report": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M7 15v-3"/><path d="M12 15V9"/><path d="M17 15v-5"/></svg>',
}

CUSTOM_CSS = """
<style>
/* Deep navy & midnight-blue cyber forensics canvas */
.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(14, 165, 233, 0.12) 0%, transparent 38%),
                radial-gradient(circle at 88% 15%, rgba(20, 184, 166, 0.10) 0%, transparent 35%),
                linear-gradient(180deg, #050a14 0%, #091326 55%, #060c19 100%);
    color: #f8fafc;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070e1d 0%, #0b162c 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.16);
}
[data-testid="stHeader"] {
    background: rgba(5, 10, 20, 0.72);
    backdrop-filter: blur(10px);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}
/* Typography */
h1, h2, h3, h4 {
    color: #f8fafc !important;
    letter-spacing: -0.015em;
}
/* Sidebar navigation radio styling */
[data-testid="stSidebar"] .stRadio > div {
    gap: 0.35rem;
}
[data-testid="stSidebar"] .stRadio label {
    padding: 0.5rem 0.75rem;
    border-radius: 10px;
    border: 1px solid transparent;
    transition: all 0.18s ease;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(56, 189, 248, 0.08);
    border-color: rgba(56, 189, 248, 0.22);
}
/* File uploader dropzone enhancement */
[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(145deg, rgba(13, 25, 48, 0.85), rgba(8, 16, 33, 0.92));
    border: 1.5px dashed rgba(56, 189, 248, 0.42);
    border-radius: 14px;
    padding: 1.1rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #2dd4bf;
    box-shadow: 0 0 22px rgba(45, 212, 191, 0.16);
}
/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0284c7 0%, #0ea5e9 55%, #14b8a6 100%);
    border: 1px solid rgba(56, 189, 248, 0.5);
    color: #ffffff;
    box-shadow: 0 6px 20px rgba(14, 165, 233, 0.28);
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 26px rgba(20, 184, 166, 0.35);
}
/* Hero & Topbar */
.tg-hero {
    padding: 1.75rem 2rem;
    border-radius: 18px;
    background: radial-gradient(circle at top right, rgba(45, 212, 191, 0.14), transparent 42%),
                linear-gradient(135deg, rgba(11, 23, 47, 0.96) 0%, rgba(16, 33, 66, 0.94) 60%, rgba(9, 19, 39, 0.98) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    box-shadow: 0 16px 40px rgba(2, 6, 23, 0.6);
    margin-bottom: 1.25rem;
}
.tg-hero-compact {
    padding: 1rem 1.4rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(11, 23, 47, 0.94), rgba(15, 31, 61, 0.94));
    border: 1px solid rgba(56, 189, 248, 0.24);
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.45);
    margin-bottom: 1.15rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
}
.tg-hero h1 {
    margin: 0.45rem 0 0.35rem 0;
    font-size: 2.15rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ffffff 0%, #bae6fd 65%, #99f6e4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.tg-hero p {
    margin: 0;
    color: #cbd5e1;
    font-size: 1rem;
    max-width: 780px;
    line-height: 1.5;
}
.tg-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    border: 1px solid rgba(56, 189, 248, 0.42);
    background: rgba(14, 165, 233, 0.14);
    color: #38bdf8;
    text-transform: uppercase;
}
/* Glass & Forensic Cards */
.tg-card {
    padding: 1.15rem 1.3rem;
    border-radius: 14px;
    border: 1px solid rgba(56, 189, 248, 0.18);
    background: linear-gradient(155deg, rgba(14, 27, 54, 0.88) 0%, rgba(9, 18, 37, 0.94) 100%);
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.42);
    margin-bottom: 0.9rem;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}
.tg-card:hover {
    border-color: rgba(45, 212, 191, 0.38);
    box-shadow: 0 14px 32px rgba(2, 6, 23, 0.56);
}
.tg-card h4 {
    margin: 0 0 0.45rem 0;
    font-size: 1.02rem;
    font-weight: 700;
    color: #f8fafc;
}
.tg-card-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.55rem;
}
.tg-icon-box {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    flex-shrink: 0;
}
.tg-stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.9rem 0 1.1rem 0;
}
.tg-stat-tile {
    padding: 0.9rem 1rem;
    border-radius: 12px;
    background: linear-gradient(150deg, rgba(15, 29, 58, 0.88), rgba(9, 18, 38, 0.94));
    border: 1px solid rgba(56, 189, 248, 0.18);
    box-shadow: 0 6px 18px rgba(2, 6, 23, 0.35);
}
.tg-stat-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 0.3rem;
}
.tg-stat-value {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
}
.tg-stat-sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.2rem;
}
/* Status Pills */
.tg-pill {
    display: inline-block;
    padding: 0.2rem 0.68rem;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.tg-pill-ok { background: rgba(20, 184, 166, 0.16); color: #2dd4bf; border: 1px solid rgba(45, 212, 191, 0.42); }
.tg-pill-warn { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.42); }
.tg-pill-high { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.45); }
.tg-pill-info { background: rgba(56, 189, 248, 0.16); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.42); }
.tg-section-title {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.28rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0.2rem 0 0.2rem 0;
}
.tg-banner-warn {
    padding: 0.95rem 1.15rem;
    border-radius: 12px;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(251, 191, 36, 0.42);
    color: #fde68a;
    margin: 0.75rem 0;
}
.tg-banner-info {
    padding: 0.9rem 1.15rem;
    border-radius: 12px;
    background: rgba(14, 165, 233, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.32);
    color: #e0f2fe;
    margin: 0.75rem 0;
}
.tg-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.28), transparent);
    margin: 1.25rem 0;
}
/* Responsive grid collapse */
@media (max-width: 900px) {
    .tg-stat-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .tg-hero h1 {
        font-size: 1.65rem;
    }
}
@media (max-width: 560px) {
    .tg-stat-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""

PAGES = [
    "Home Dashboard",
    "Image Authenticity Analysis",
    "Manipulation Analysis",
    "Claim Verification",
    "Evidence and Sources",
    "Final Trust Report",
]


@st.cache_resource
def get_detector() -> AIImageDetector:
    # ONNX weights are intentionally excluded from GitHub. Fetch the public
    # weights on first hosted startup; a failed download leaves the documented
    # heuristic fallback available instead of preventing the app from loading.
    missing_models = []
    if not DETECTRA_MODEL_PATH.is_file() or DETECTRA_MODEL_PATH.stat().st_size == 0:
        missing_models.append(("Detectra v3", DETECTRA_URL, DETECTRA_MODEL_PATH, DETECTRA_SHA256))
    if not PE_TINY_MODEL_PATH.is_file() or PE_TINY_MODEL_PATH.stat().st_size == 0:
        missing_models.append(("PE-Tiny backup", PE_TINY_URL, PE_TINY_MODEL_PATH, None))

    if missing_models:
        st.info("First startup: downloading optional public ONNX screening models. This may take a few minutes.")
        for label, url, path, expected_sha256 in missing_models:
            try:
                download_model(url, path, expected_sha256=expected_sha256, timeout=180)
            except Exception:
                st.warning(f"{label} could not be downloaded. TrustGuard AI will continue in clearly labeled fallback mode.")
    return AIImageDetector()


def init_session_state() -> None:
    if "kb" not in st.session_state:
        kb = OfflineKnowledgeBase()
        kb.load_directory()
        st.session_state.kb = kb
    defaults: dict[str, Any] = {
        "image_pil": None,
        "image_info": None,
        "image_raw_bytes": None,
        "image_error": None,
        "ai_result": None,
        "ai_backup_result": None,
        "manip_result": None,
        "claim_input": "",
        "claim_extraction": None,
        "offline_hits": [],
        "online_response": None,
        "claim_evaluation": None,
        "ela_quality": 90,
        "ai_threshold": DEFAULT_AI_THRESHOLD,
        "preferred_model": "auto",
        "enable_online_lookup": False,
        "fact_check_api_key": "",
        "kb_upload_log": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def status_pill(text: str, tone: str = "info") -> str:
    cls = {
        "ok": "tg-pill tg-pill-ok",
        "warn": "tg-pill tg-pill-warn",
        "high": "tg-pill tg-pill-high",
        "info": "tg-pill tg-pill-info",
    }.get(tone, "tg-pill tg-pill-info")
    return f"<span class='{cls}'>{html.escape(text)}</span>"


def _section_header(icon_key: str, title: str, subtitle: str) -> None:
    svg = _SVG_ICONS.get(icon_key, _SVG_ICONS["shield"])
    st.markdown(
        f"<div class='tg-section-title'><span class='tg-icon-box'>{svg}</span><span>{html.escape(title)}</span></div>",
        unsafe_allow_html=True,
    )
    st.caption(subtitle)


def _style_dark_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#cbd5e1",
            titleColor="#94a3b8",
            gridColor="rgba(148, 163, 184, 0.14)",
            domainColor="rgba(148, 163, 184, 0.25)",
        )
        .configure_legend(labelColor="#cbd5e1", titleColor="#f8fafc")
    )


def _handle_image_upload(uploaded_file: Any) -> None:
    if uploaded_file is None:
        return
    try:
        raw_bytes, filename = read_uploaded_bytes(uploaded_file)
        current_sha = (st.session_state.image_info or {}).get("sha256")
        img_pil, img_info = load_image_from_bytes(raw_bytes, filename=filename)
        if img_info["sha256"] != current_sha:
            st.session_state.image_pil = img_pil
            st.session_state.image_info = img_info
            st.session_state.image_raw_bytes = raw_bytes
            st.session_state.image_error = None
            st.session_state.ai_result = None
            st.session_state.ai_backup_result = None
            st.session_state.manip_result = None
    except ValueError as exc:
        st.session_state.image_error = str(exc)
        st.session_state.image_pil = None
        st.session_state.image_info = None
        st.session_state.image_raw_bytes = None


def _handle_kb_uploads(uploaded_docs: list[Any]) -> None:
    if not uploaded_docs:
        return
    kb: OfflineKnowledgeBase = st.session_state.kb
    for doc in uploaded_docs:
        raw_bytes, filename = read_uploaded_bytes(doc)
        if filename in kb.documents and kb.documents[filename].get("size_bytes") == len(raw_bytes):
            continue
        try:
            count = kb.add_document_bytes(raw_bytes, filename=filename)
            st.session_state.kb_upload_log.append(f"Indexed '{filename}' ({count} chunks).")
        except Exception as exc:
            st.warning(f"Could not index '{filename}': {exc}")


def run_image_ai_screening(run_comparison: bool = False) -> None:
    img = st.session_state.image_pil
    if img is None:
        return
    detector = get_detector()
    res = detector.predict(
        img,
        preferred_model=st.session_state.preferred_model,
        threshold=float(st.session_state.ai_threshold),
    )
    st.session_state.ai_result = res.to_dict()
    st.session_state.ai_backup_result = None
    if run_comparison and not res.is_fallback:
        avail = detector.get_available_models()
        other_model = "detectra_v3" if "PE-Core Tiny" in res.model_name else "pe_tiny"
        if avail.get(other_model):
            comp_res = detector.predict(
                img,
                preferred_model=other_model,
                threshold=float(st.session_state.ai_threshold),
            )
            st.session_state.ai_backup_result = comp_res.to_dict()


def run_manipulation_analysis() -> None:
    img = st.session_state.image_pil
    raw_bytes = st.session_state.image_raw_bytes
    info = st.session_state.image_info
    if img is None or raw_bytes is None or info is None:
        return
    st.session_state.manip_result = analyze_manipulation(
        image=img,
        raw_bytes=raw_bytes,
        image_info=info,
        ela_quality=int(st.session_state.ela_quality),
    )


def run_claim_verification(claim_text: str) -> None:
    st.session_state.claim_input = claim_text
    if not (claim_text or "").strip():
        st.session_state.claim_extraction = None
        st.session_state.offline_hits = []
        st.session_state.online_response = None
        st.session_state.claim_evaluation = None
        return

    extraction = extract_claims(claim_text)
    st.session_state.claim_extraction = extraction.to_dict()

    kb: OfflineKnowledgeBase = st.session_state.kb
    offline_hits: list[dict[str, Any]] = []
    for q in extraction.search_queries or [extraction.cleaned_text]:
        offline_hits.extend(kb.search(q, top_k=5, min_similarity=0.05))
    offline_hits = deduplicate_evidence(offline_hits)
    offline_hits.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
    offline_hits = offline_hits[:6]
    st.session_state.offline_hits = offline_hits

    online_hits: list[dict[str, Any]] = []
    if st.session_state.enable_online_lookup:
        query_for_online = (extraction.extracted_claims or [extraction.cleaned_text])[0]
        on_resp = search_google_fact_check(
            query=query_for_online,
            api_key=st.session_state.fact_check_api_key,
        )
        st.session_state.online_response = on_resp
        online_hits = on_resp.get("results") or []
    else:
        st.session_state.online_response = {
            "status": "disabled",
            "message": "Online lookup is disabled; operating strictly in offline mode.",
            "results": [],
        }

    eval_res = evaluate_claim_evidence(
        claim_text=extraction.cleaned_text,
        offline_hits=offline_hits,
        online_hits=online_hits,
    )
    st.session_state.claim_evaluation = eval_res


def _ai_tone(ai_result: dict[str, Any] | None) -> str:
    if not ai_result:
        return "info"
    if ai_result.get("is_fallback"):
        return "warn"
    p = float(ai_result.get("ai_probability", 0.0))
    t = float(ai_result.get("threshold_used", DEFAULT_AI_THRESHOLD))
    if p >= t:
        return "high"
    if p >= 0.35:
        return "warn"
    return "ok"


def _claim_tone(status: str | None) -> str:
    return {
        "Supported": "ok",
        "Contradicted": "high",
        "Mixed evidence": "warn",
        "Insufficient evidence": "info",
    }.get(status or "", "info")


def _manip_tone(level: str | None) -> str:
    return {"Low": "ok", "Moderate": "warn", "Elevated": "high"}.get(level or "", "info")


def render_sidebar() -> str:
    detector = get_detector()
    avail = detector.get_available_models()
    kb: OfflineKnowledgeBase = st.session_state.kb
    has_api_key = bool(get_fact_check_api_key(st.session_state.fact_check_api_key))
    online_status = (st.session_state.online_response or {}).get("status")
    online_unavailable = online_status in {"unavailable", "invalid_response"}
    if not st.session_state.enable_online_lookup or not has_api_key or online_unavailable:
        fact_check_status = "Offline Mode"
    elif online_status == "ok":
        fact_check_status = "Online Lookup Active"
    else:
        fact_check_status = "API Configured"

    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:0.65rem;padding:0.25rem 0 0.4rem 0;">
                <span class="tg-icon-box">{_SVG_ICONS['shield']}</span>
                <div>
                    <div style="font-size:1.15rem;font-weight:800;color:#f8fafc;line-height:1.1;">TrustGuard AI</div>
                    <div style="font-size:0.74rem;color:#38bdf8;letter-spacing:0.04em;">DIGITAL FORENSICS SUITE</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div class='tg-divider'></div>", unsafe_allow_html=True)

        page = st.radio("Workspace Navigation", PAGES, index=0)

        st.markdown("<div class='tg-divider'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="tg-card" style="padding:0.85rem 1rem;">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:#94a3b8;margin-bottom:0.5rem;">System Readiness</div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;font-size:0.84rem;">
                    <span>Detectra v3 ONNX</span>
                    {status_pill('Ready' if avail['detectra_v3'] else 'Missing', 'ok' if avail['detectra_v3'] else 'warn')}
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;font-size:0.84rem;">
                    <span>PE-Tiny Backup</span>
                    {status_pill('Ready' if avail['pe_tiny'] else 'Missing', 'ok' if avail['pe_tiny'] else 'warn')}
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;font-size:0.84rem;">
                    <span>Offline KB</span>
                    {status_pill(f"{len(kb.documents)} docs / {len(kb.chunks)} ch", 'info')}
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.84rem;">
                    <span>Fact Check API</span>
                    {status_pill(fact_check_status, 'ok' if fact_check_status == 'Online Lookup Active' else 'info')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="tg-banner-info" style="font-size:0.8rem;line-height:1.45;">
                <strong>Screening Standard:</strong> Automated signals provide probabilistic indicators and retrieved evidence — never definitive proof of authenticity or intent.
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


def render_home_dashboard() -> None:
    detector = get_detector()
    avail = detector.get_available_models()
    kb: OfflineKnowledgeBase = st.session_state.kb

    # Three Core Feature Cards
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            f"""
            <div class="tg-card">
                <div class="tg-card-header">
                    <span class="tg-icon-box">{_SVG_ICONS['eye']}</span>
                    <h4 style="margin:0;">Image Intelligence</h4>
                </div>
                <p style="color:#cbd5e1;font-size:0.89rem;margin:0 0 0.6rem 0;">
                    Local ONNX screening powered by Detectra v3 (ViT-S/16 @384) with PE-Core Tiny cross-check and transparent uncertainty bands.
                </p>
                {status_pill('ONNX Ready' if avail['detectra_v3'] else 'Fallback Mode', 'ok' if avail['detectra_v3'] else 'warn')}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            f"""
            <div class="tg-card">
                <div class="tg-card-header">
                    <span class="tg-icon-box">{_SVG_ICONS['layers']}</span>
                    <h4 style="margin:0;">Manipulation Detection</h4>
                </div>
                <p style="color:#cbd5e1;font-size:0.89rem;margin:0 0 0.6rem 0;">
                    Independent EXIF & software trace inspection, JPEG Error Level Analysis (ELA), and OpenCV noise-floor & block-boundary forensics.
                </p>
                {status_pill('EXIF • ELA • OpenCV', 'info')}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            f"""
            <div class="tg-card">
                <div class="tg-card-header">
                    <span class="tg-icon-box">{_SVG_ICONS['claim']}</span>
                    <h4 style="margin:0;">Claim Verification</h4>
                </div>
                <p style="color:#cbd5e1;font-size:0.89rem;margin:0 0 0.6rem 0;">
                    Caption cleaning, PyMuPDF PDF/TXT TF-IDF retrieval, proposition alignment checks, and optional Google Fact Check Tools API lookup.
                </p>
                {status_pill(f'{len(kb.documents)} KB Docs Indexed', 'ok' if kb.documents else 'warn')}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Readiness & Session Telemetry Strip (only real session data)
    img_info = st.session_state.image_info
    ai_res = st.session_state.ai_result
    manip_res = st.session_state.manip_result
    claim_eval = st.session_state.claim_evaluation

    img_stat = f"{img_info['width']}×{img_info['height']} {img_info['format']}" if img_info else "Awaiting Upload"
    ai_stat = f"{ai_res['ai_probability']:.1%}" if ai_res else "Not Run"
    manip_stat = manip_res.overall_indicator_level if manip_res else "Not Run"
    claim_stat = claim_eval["claim_status"] if claim_eval else "Not Evaluated"

    st.markdown(
        f"""
        <div class="tg-stat-grid">
            <div class="tg-stat-tile">
                <div class="tg-stat-label">Active Media Asset</div>
                <div class="tg-stat-value">{html.escape(img_stat)}</div>
                <div class="tg-stat-sub">{html.escape(img_info['filename']) if img_info else 'PNG, JPG, WebP, BMP, TIFF, GIF'}</div>
            </div>
            <div class="tg-stat-tile">
                <div class="tg-stat-label">AI Signal Score</div>
                <div class="tg-stat-value">{html.escape(ai_stat)}</div>
                <div class="tg-stat-sub">{html.escape(ai_res['model_name'][:28]) if ai_res else 'Detectra v3 / PE-Tiny'}</div>
            </div>
            <div class="tg-stat-tile">
                <div class="tg-stat-label">Manipulation Indicators</div>
                <div class="tg-stat-value">{html.escape(manip_stat)}</div>
                <div class="tg-stat-sub">{f"{len(manip_res.anomalies)} indicator(s)" if manip_res else 'EXIF + ELA + OpenCV'}</div>
            </div>
            <div class="tg-stat-tile">
                <div class="tg-stat-label">Claim Status</div>
                <div class="tg-stat-value">{html.escape(claim_stat)}</div>
                <div class="tg-stat-sub">{f"{claim_eval['total_evidence_count']} evidence record(s)" if claim_eval else f"{len(kb.chunks)} offline chunks ready"}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _section_header(
        "shield",
        "Quick Analysis Workspace",
        "Upload media and/or enter a headline or social caption to execute all three independent verification engines.",
    )

    col_up, col_txt = st.columns([1, 1.15])
    with col_up:
        uploaded_img = st.file_uploader(
            "Drag & drop or browse image (PNG, JPG, WebP, BMP, TIFF, GIF)",
            type=["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"],
            key="home_img_uploader",
        )
        _handle_image_upload(uploaded_img)
        if st.session_state.image_error:
            st.error(st.session_state.image_error)
        elif st.session_state.image_pil is not None:
            info = st.session_state.image_info
            st.image(
                st.session_state.image_pil,
                caption=f"{info['filename']} ({info['width']}×{info['height']} • {info['format']} • {info['file_size_kb']} KB)",
                width="stretch",
            )
        else:
            st.markdown(
                """
                <div class="tg-card" style="text-align:center;padding:2.2rem 1.2rem;border-style:dashed;">
                    <div style="margin-bottom:0.5rem;">"""
                + _SVG_ICONS["eye"]
                + """</div>
                    <div style="font-weight:600;color:#e2e8f0;">No Image Loaded</div>
                    <div style="font-size:0.84rem;color:#94a3b8;margin-top:0.25rem;">
                        Drop an image above to run Detectra v3 AI screening &amp; ELA/OpenCV forensics.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_txt:
        claim_val = st.text_area(
            "Statement, Headline, or Social Caption (Optional)",
            value=st.session_state.claim_input,
            height=135,
            placeholder="Paste a claim, breaking news headline, or social media caption to verify independently...",
        )
        if claim_val != st.session_state.claim_input:
            st.session_state.claim_input = claim_val
            st.session_state.claim_page_textarea = claim_val

        kb_files = st.file_uploader(
            "Attach Offline Reference Documents (PDF or TXT)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="home_kb_uploader",
        )
        _handle_kb_uploads(kb_files or [])

        st.session_state.enable_online_lookup = st.checkbox(
            "Query Google Fact Check Tools API (requires API key in .env or Claim Verification tab)",
            value=st.session_state.enable_online_lookup,
        )

        run_btn = st.button("Run Full TrustGuard Screening", type="primary", width="stretch")
        if run_btn:
            if st.session_state.image_pil is None and not claim_val.strip():
                st.warning("Please upload an image or enter a claim to analyze.")
            else:
                progress = st.progress(0, text="Initializing TrustGuard screening engines...")
                if st.session_state.image_pil is not None:
                    progress.progress(20, text="Running ONNX AI-generation screening (Detectra v3 & PE-Tiny comparison)...")
                    run_image_ai_screening(run_comparison=True)
                    progress.progress(55, text="Computing EXIF metadata, ELA residuals, and OpenCV forensics...")
                    run_manipulation_analysis()
                if claim_val.strip():
                    progress.progress(80, text="Extracting claims and querying evidence sources...")
                    run_claim_verification(claim_val)
                else:
                    st.session_state.claim_input = ""
                    st.session_state.claim_evaluation = None
                progress.progress(100, text="Multi-signal screening complete.")

    st.markdown("<div class='tg-divider'></div>", unsafe_allow_html=True)
    _section_header(
        "report",
        "Independent Screening Summary",
        "Visual authenticity, manipulation clues, and factual claim status are evaluated strictly independently.",
    )

    c1, c2, c3 = st.columns(3)
    ai_res = st.session_state.ai_result
    manip_res = st.session_state.manip_result
    claim_eval = st.session_state.claim_evaluation

    with c1:
        if ai_res:
            pill = status_pill(ai_res["screening_label"], _ai_tone(ai_res))
            score_label = "Exploratory Heuristic:" if ai_res.get("is_fallback") else "AI Signal Score:"
            st.markdown(
                f"""
                <div class="tg-card">
                    <h4>1. AI-Generation Screening</h4>
                    {pill}
                    <p style="margin-top:0.65rem;"><strong>{score_label}</strong> {ai_res['ai_probability']:.1%}</p>
                    <p style="margin:0;font-size:0.84rem;color:#94a3b8;">Model: {html.escape(str(ai_res['model_name']))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='tg-card'><h4>1. AI-Generation Screening</h4><p style='color:#94a3b8;font-size:0.88rem;'>Upload an image and run screening to inspect ONNX neural signals.</p></div>",
                unsafe_allow_html=True,
            )

    with c2:
        if manip_res:
            pill = status_pill(f"{manip_res.overall_indicator_level} Indicators", _manip_tone(manip_res.overall_indicator_level))
            st.markdown(
                f"""
                <div class="tg-card">
                    <h4>2. Manipulation Indicators</h4>
                    {pill}
                    <p style="margin-top:0.65rem;"><strong>Findings:</strong> {len(manip_res.anomalies)} indicator(s) logged</p>
                    <p style="margin:0;font-size:0.84rem;color:#94a3b8;">EXIF: {'Present' if manip_res.exif_summary['has_exif'] else 'Absent'} • ELA CV: {manip_res.ela_metrics['grid_heterogeneity_cv']:.2f}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='tg-card'><h4>2. Manipulation Indicators</h4><p style='color:#94a3b8;font-size:0.88rem;'>EXIF, ELA, and OpenCV checks evaluate technical editing traces separately.</p></div>",
                unsafe_allow_html=True,
            )

    with c3:
        if claim_eval:
            status = claim_eval["claim_status"]
            pill = status_pill(status, _claim_tone(status))
            st.markdown(
                f"""
                <div class="tg-card">
                    <h4>3. Claim Verification</h4>
                    {pill}
                    <p style="margin-top:0.65rem;"><strong>Evidence:</strong> {len(claim_eval['supporting_evidence'])} supporting / {len(claim_eval['contradicting_evidence'])} contradicting</p>
                    <p style="margin:0;font-size:0.84rem;color:#94a3b8;">{html.escape(str(claim_eval['rationale']))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='tg-card'><h4>3. Claim Verification</h4><p style='color:#94a3b8;font-size:0.88rem;'>Enter a caption or claim to retrieve offline PDF/TXT and optional online evidence.</p></div>",
                unsafe_allow_html=True,
            )

    # Show real visual summary chart if either AI screening or claim verification has run
    if ai_res or claim_eval:
        st.markdown("#### Live Session Visual Summary")
        vcol1, vcol2 = st.columns(2)
        with vcol1:
            if ai_res and not ai_res.get("is_fallback"):
                rows = [{"Model": ai_res["model_name"], "AI Signal": ai_res["ai_probability"]}]
                if st.session_state.ai_backup_result:
                    b = st.session_state.ai_backup_result
                    rows.append({"Model": b["model_name"], "AI Signal": b["ai_probability"]})
                df_ai = pd.DataFrame(rows)
                ai_chart = (
                    alt.Chart(df_ai)
                    .mark_bar(cornerRadiusEnd=6, size=28)
                    .encode(
                        x=alt.X("AI Signal:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        y=alt.Y("Model:N", title=""),
                        color=alt.value("#38bdf8"),
                        tooltip=["Model", alt.Tooltip("AI Signal:Q", format=".1%")],
                    )
                    .properties(height=120, title="AI-Generation Model Scores")
                )
                st.altair_chart(_style_dark_chart(ai_chart), width="stretch")
            elif ai_res and ai_res.get("is_fallback"):
                st.info("Heuristic fallback active — neural probability chart is omitted to prevent false certainty.")
        with vcol2:
            if claim_eval:
                ev_df = pd.DataFrame(
                    [
                        {"Category": "Supporting", "Count": len(claim_eval["supporting_evidence"])},
                        {"Category": "Contradicting", "Count": len(claim_eval["contradicting_evidence"])},
                        {"Category": "Contextual", "Count": len(claim_eval["contextual_evidence"])},
                    ]
                )
                ev_chart = (
                    alt.Chart(ev_df)
                    .mark_bar(cornerRadiusEnd=6, size=26)
                    .encode(
                        x=alt.X("Count:Q", axis=alt.Axis(tickMinStep=1)),
                        y=alt.Y("Category:N", sort=None, title=""),
                        color=alt.Color(
                            "Category:N",
                            scale=alt.Scale(
                                domain=["Supporting", "Contradicting", "Contextual"],
                                range=["#2dd4bf", "#f87171", "#38bdf8"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Category", "Count"],
                    )
                    .properties(height=120, title="Retrieved Evidence Distribution")
                )
                st.altair_chart(_style_dark_chart(ev_chart), width="stretch")


def render_image_authenticity_page() -> None:
    _section_header(
        "eye",
        "Image Authenticity Analysis (AI-Generation Screening)",
        "Probabilistic neural screening using Detectra v3 (ViT-S/16 @384) and PE-Core Tiny ONNX models.",
    )

    col_left, col_right = st.columns([1.05, 1.3])
    with col_left:
        st.markdown(
            """
            <div class="tg-card" style="padding:0.85rem 1rem;margin-bottom:0.6rem;">
                <div style="font-size:0.85rem;font-weight:600;color:#38bdf8;">Media Upload &amp; Preview</div>
                <div style="font-size:0.8rem;color:#94a3b8;">Drag and drop an image file below. Preprocessing matches each model's exact training specification.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_img = st.file_uploader(
            "Drag & Drop or Upload Image",
            type=["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"],
            key="ai_page_uploader",
        )
        _handle_image_upload(uploaded_img)
        if st.session_state.image_error:
            st.error(st.session_state.image_error)
            return

        if st.session_state.image_pil is None:
            st.info("Upload an image above or on the Home Dashboard to begin AI authenticity screening.")
            return

        info = st.session_state.image_info
        st.image(st.session_state.image_pil, caption=info["filename"], width="stretch")
        st.markdown(
            f"""
            <div class="tg-stat-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-top:0.6rem;">
                <div class="tg-stat-tile">
                    <div class="tg-stat-label">Format &amp; Mode</div>
                    <div class="tg-stat-value">{html.escape(str(info['format']))} / {html.escape(str(info['mode']))}</div>
                </div>
                <div class="tg-stat-tile">
                    <div class="tg-stat-label">Dimensions</div>
                    <div class="tg-stat-value">{info['width']} × {info['height']} px</div>
                </div>
                <div class="tg-stat-tile">
                    <div class="tg-stat-label">File Size</div>
                    <div class="tg-stat-value">{info['file_size_kb']} KB</div>
                </div>
                <div class="tg-stat-tile">
                    <div class="tg-stat-label">SHA-256 Digest</div>
                    <div class="tg-stat-value" style="font-size:0.9rem;">{html.escape(info['sha256'][:14])}…</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        detector = get_detector()
        avail = detector.get_available_models()

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            model_choice = st.selectbox(
                "Primary Screening Model",
                options=["auto", "detectra_v3", "pe_tiny"],
                index=["auto", "detectra_v3", "pe_tiny"].index(st.session_state.preferred_model),
                format_func=lambda k: {
                    "auto": "Auto (Detectra v3 → PE-Tiny → Fallback)",
                    "detectra_v3": f"Detectra v3 ONNX ({'Loaded' if avail['detectra_v3'] else 'Missing'})",
                    "pe_tiny": f"PE-Core Tiny ONNX ({'Loaded' if avail['pe_tiny'] else 'Missing'})",
                }[k],
            )
            st.session_state.preferred_model = model_choice
        with m_col2:
            threshold = st.slider(
                "Screening Threshold (Detectra reference: 0.65)",
                min_value=0.35,
                max_value=0.90,
                value=float(st.session_state.ai_threshold),
                step=0.05,
            )
            st.session_state.ai_threshold = threshold

        compare_both = st.checkbox(
            "Compare Detectra v3 and PE-Core Tiny side-by-side (when both models are available)",
            value=True,
        )

        if st.button("Run AI Image Screening", type="primary", width="stretch"):
            with st.spinner("Running ONNX preprocessing & neural inference..."):
                run_image_ai_screening(run_comparison=compare_both)

        res = st.session_state.ai_result
        if res:
            is_fb = bool(res.get("is_fallback"))
            if is_fb:
                st.warning(
                    "Neural ONNX weights are not loaded — running exploratory spectral heuristic fallback only. "
                    f"Detail: {res.get('error_detail')}"
                )

            st.markdown(
                f"""
                <div class="tg-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <div>
                            <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;color:#94a3b8;">Primary Model Verdict</div>
                            <h4 style="margin:0.15rem 0;">{html.escape(str(res['model_name']))}</h4>
                            <div style="font-size:0.82rem;color:#94a3b8;">{html.escape(str(res['architecture']))}</div>
                        </div>
                        {status_pill(res["screening_label"], _ai_tone(res))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Exploratory Indicator" if is_fb else "AI Signal Score", f"{res['ai_probability']:.1%}")
            k2.metric("Freq Ratio" if is_fb else "Raw Logit / Score", f"{res['raw_score']:.3f}")
            k3.metric("Inference Latency", f"{res['inference_time_ms']} ms")
            k4.metric("Execution Provider", res["execution_provider"].replace("ExecutionProvider", ""))

            comp = st.session_state.ai_backup_result if compare_both else None

            if not is_fb:
                if comp and not comp.get("is_fallback"):
                    # Disagreement detection between Detectra v3 and PE-Tiny
                    p1 = float(res["ai_probability"])
                    p2 = float(comp["ai_probability"])
                    disagrees = ((p1 >= threshold) != (p2 >= threshold)) or abs(p1 - p2) >= 0.25
                    if disagrees:
                        st.markdown(
                            f"""
                            <div class="tg-banner-warn">
                                <strong>Model Disagreement Detected ({abs(p1 - p2):.1%} spread):</strong>
                                <code>{html.escape(res['model_name'])}</code> scored <strong>{p1:.1%}</strong> while
                                <code>{html.escape(comp['model_name'])}</code> scored <strong>{p2:.1%}</strong>.
                                Lightweight backup models can have higher false-positive rates on screenshots, artwork, or compressed media; treat results as uncertain and inspect manipulation &amp; provenance signals.
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Side-by-side comparison cards
                    cc1, cc2 = st.columns(2)
                    with cc1:
                        st.markdown(
                            f"""
                            <div class="tg-card">
                                <div style="font-size:0.74rem;color:#38bdf8;font-weight:700;">PRIMARY RESULT</div>
                                <h4 style="margin:0.2rem 0;">{html.escape(res['model_name'])}</h4>
                                {status_pill(res['screening_label'], _ai_tone(res))}
                                <p style="margin:0.55rem 0 0.15rem 0;"><strong>AI Signal:</strong> {p1:.1%} • <strong>Latency:</strong> {res['inference_time_ms']} ms</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with cc2:
                        st.markdown(
                            f"""
                            <div class="tg-card">
                                <div style="font-size:0.74rem;color:#2dd4bf;font-weight:700;">COMPARISON MODEL</div>
                                <h4 style="margin:0.2rem 0;">{html.escape(comp['model_name'])}</h4>
                                {status_pill(comp['screening_label'], _ai_tone(comp))}
                                <p style="margin:0.55rem 0 0.15rem 0;"><strong>AI Signal:</strong> {p2:.1%} • <strong>Latency:</strong> {comp['inference_time_ms']} ms</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    comp_df = pd.DataFrame(
                        [
                            {"Model": res["model_name"], "Class": "AI-Generation Signal", "Probability": p1},
                            {"Model": res["model_name"], "Class": "Non-AI / Natural Signal", "Probability": res["real_probability"]},
                            {"Model": comp["model_name"], "Class": "AI-Generation Signal", "Probability": p2},
                            {"Model": comp["model_name"], "Class": "Non-AI / Natural Signal", "Probability": comp["real_probability"]},
                        ]
                    )
                    comp_chart = (
                        alt.Chart(comp_df)
                        .mark_bar(cornerRadiusEnd=5)
                        .encode(
                            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                            y=alt.Y("Class:N", title=""),
                            color=alt.Color(
                                "Class:N",
                                scale=alt.Scale(
                                    domain=["AI-Generation Signal", "Non-AI / Natural Signal"],
                                    range=["#f87171", "#2dd4bf"],
                                ),
                                legend=None,
                            ),
                            row=alt.Row("Model:N", header=alt.Header(labelColor="#e2e8f0", title="")),
                            tooltip=["Model", "Class", alt.Tooltip("Probability:Q", format=".1%")],
                        )
                        .properties(height=78)
                    )
                    st.altair_chart(_style_dark_chart(comp_chart), width="stretch")
                else:
                    chart_df = pd.DataFrame(
                        [
                            {"Signal": "AI-Generation Signal", "Probability": res["ai_probability"]},
                            {"Signal": "Non-AI / Natural Signal", "Probability": res["real_probability"]},
                        ]
                    )
                    bar = (
                        alt.Chart(chart_df)
                        .mark_bar(cornerRadiusEnd=6, size=30)
                        .encode(
                            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                            y=alt.Y("Signal:N", sort=None, title=""),
                            color=alt.Color(
                                "Signal:N",
                                scale=alt.Scale(
                                    domain=["AI-Generation Signal", "Non-AI / Natural Signal"],
                                    range=["#f87171" if res["ai_probability"] >= threshold else "#fbbf24", "#2dd4bf"],
                                ),
                                legend=None,
                            ),
                            tooltip=["Signal", alt.Tooltip("Probability:Q", format=".1%")],
                        )
                        .properties(height=125)
                    )
                    st.altair_chart(_style_dark_chart(bar), width="stretch")
            else:
                st.caption(
                    "Neural probability chart suppressed because heuristic fallback scores are exploratory "
                    "and must not be interpreted as model probabilities."
                )

            st.info(res["uncertainty_note"])

            with st.expander("Model Limitations & Uncertainty Details", expanded=True):
                for lim in res["limitations"]:
                    st.markdown(f"- {lim}")


def render_manipulation_page() -> None:
    _section_header(
        "layers",
        "Image Manipulation Forensics (Independent of AI Detection)",
        "Inspects EXIF metadata, container integrity, Error Level Analysis (ELA), and OpenCV noise/edge consistency.",
    )

    if st.session_state.image_pil is None:
        st.info("Upload an image on the Home Dashboard or Image Authenticity page first.")
        return

    c_ctrl1, c_ctrl2 = st.columns([2.2, 1])
    with c_ctrl1:
        ela_q = st.slider(
            "ELA JPEG Recompression Quality (%)",
            min_value=75,
            max_value=98,
            value=int(st.session_state.ela_quality),
            step=1,
        )
        st.session_state.ela_quality = ela_q
    with c_ctrl2:
        st.write("")
        if st.button("Run / Refresh Manipulation Analysis", type="primary", width="stretch"):
            with st.spinner("Computing EXIF, ELA, and OpenCV metrics..."):
                run_manipulation_analysis()

    if st.session_state.manip_result is None:
        run_manipulation_analysis()

    res = st.session_state.manip_result
    if res is None:
        return

    st.markdown(
        f"""
        <div class="tg-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;color:#94a3b8;">Forensic Anomaly Summary</div>
                    <p style="margin:0.35rem 0 0 0;color:#e2e8f0;">{html.escape(res.summary_note)}</p>
                </div>
                {status_pill(f"Indicator Level: {res.overall_indicator_level}", _manip_tone(res.overall_indicator_level))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Visual Forensics: Original vs ELA side-by-side + OpenCV Noise Map
    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(st.session_state.image_pil, caption="Original Uploaded Image", width="stretch")
    with v2:
        if res.ela_image_rgb is not None:
            st.image(
                res.ela_image_rgb,
                caption=f"Error Level Analysis (JPEG Q={res.ela_metrics['recompression_quality']})",
                width="stretch",
            )
    with v3:
        if res.noise_map_rgb is not None:
            st.image(res.noise_map_rgb, caption="OpenCV High-Pass Noise Residual Map", width="stretch")

    # EXIF Metadata Cards
    exif = res.exif_summary
    fmt = res.format_checks
    cv_m = res.opencv_metrics
    ela_m = res.ela_metrics

    st.markdown("#### EXIF & Container Telemetry")
    st.markdown(
        f"""
        <div class="tg-stat-grid">
            <div class="tg-stat-tile">
                <div class="tg-stat-label">EXIF Tags Found</div>
                <div class="tg-stat-value">{exif['tag_count']}</div>
                <div class="tg-stat-sub">{'Camera metadata present' if exif['has_exif'] else 'No EXIF tags (often stripped)'}</div>
            </div>
            <div class="tg-stat-tile">
                <div class="tg-stat-label">Camera Device</div>
                <div class="tg-stat-value" style="font-size:0.98rem;">{html.escape(str(exif['camera_make'] or 'Unknown'))} {html.escape(str(exif['camera_model'] or ''))}</div>
                <div class="tg-stat-sub">GPS embedded: {'Yes' if exif['gps_present'] else 'No'}</div>
            </div>
            <div class="tg-stat-tile">
                <div class="tg-stat-label">Software / Tool Tag</div>
                <div class="tg-stat-value" style="font-size:0.98rem;">{html.escape(str(exif['software'] or 'None detected'))}</div>
                <div class="tg-stat-sub">{html.escape(', '.join(exif['software_clues'])) if exif['software_clues'] else 'No editor signature'}</div>
            </div>
            <div class="tg-stat-tile">
                <div class="tg-stat-label">Capture Timestamp</div>
                <div class="tg-stat-value" style="font-size:0.95rem;">{html.escape(str(exif['datetime_original'] or 'Not recorded'))}</div>
                <div class="tg-stat-sub">Extension match: {'Mismatch' if fmt['extension_mismatch'] else 'Consistent'}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # OpenCV & ELA Quantitative Cards
    st.markdown("#### OpenCV & ELA Forensic Metrics")
    om1, om2, om3, om4 = st.columns(4)
    om1.metric("ELA Grid CV", f"{ela_m['grid_heterogeneity_cv']:.3f}")
    om2.metric("ELA 99th Percentile", f"{ela_m['p99_error']:.2f}")
    om3.metric("OpenCV Noise Grid CV", f"{cv_m['noise_grid_cv']:.3f}")
    om4.metric("8×8 Block Ratio", f"{cv_m['jpeg_block_boundary_ratio']:.3f}")

    st.markdown("#### Detected Technical Indicators")
    for item in res.anomalies:
        sev = item["severity"].upper()
        badge = status_pill(sev, "high" if sev == "ELEVATED" else ("warn" if sev == "NOTICE" else "info"))
        st.markdown(
            f"<div class='tg-card'>{badge} <strong>{html.escape(item['category'])} — {html.escape(item['indicator'])}</strong>"
            f"<p style='margin:0.45rem 0 0 0;color:#cbd5e1;'>{html.escape(item['detail'])}</p></div>",
            unsafe_allow_html=True,
        )

    tab_exif, tab_fmt, tab_metrics = st.tabs(["Full EXIF Table", "Format & Dimension Checks", "Raw ELA & OpenCV JSON"])
    with tab_exif:
        if exif["fields"]:
            st.dataframe(
                pd.DataFrame(list(exif["fields"].items()), columns=["EXIF Tag", "Value"]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No standard EXIF tags found in file.")
        if exif["metadata_chunks"]:
            st.markdown("**Container / Text Chunks**")
            st.json(exif["metadata_chunks"])

    with tab_fmt:
        st.json(res.format_checks)

    with tab_metrics:
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("**Error Level Analysis (ELA)**")
            st.json(res.ela_metrics)
        with mc2:
            st.markdown("**OpenCV Forensic Metrics**")
            st.json(res.opencv_metrics)

    with st.expander("Explanations & Forensic Limitations", expanded=True):
        for lim in res.limitations:
            st.markdown(f"- {lim}")


def _set_claim_sample(sample_text: str) -> None:
    st.session_state.claim_input = sample_text
    st.session_state.claim_page_textarea = sample_text


def render_claim_verification_page() -> None:
    _section_header(
        "claim",
        "Claim Verification & Evidence Retrieval",
        "Cleans captions, extracts checkable propositions, retrieves offline PDF/TXT evidence, and queries optional fact-check APIs.",
    )

    kb: OfflineKnowledgeBase = st.session_state.kb
    if "claim_page_textarea" not in st.session_state:
        st.session_state.claim_page_textarea = st.session_state.claim_input

    col_claim, col_kb = st.columns([1.25, 1])
    with col_claim:
        st.markdown("#### 1. Claim or Social Caption Input")
        sample_cols = st.columns(3)
        sample_cols[0].button(
            "Sample: Misleading EXIF Claim",
            on_click=_set_claim_sample,
            args=("Because this photo has no EXIF camera tags, it proves the image was faked with AI.",),
            width="stretch",
        )
        sample_cols[1].button(
            "Sample: Supported C2PA Fact",
            on_click=_set_claim_sample,
            args=("C2PA Content Credentials use cryptographic provenance metadata to record capture or AI generation.",),
            width="stretch",
        )
        sample_cols[2].button(
            "Sample: Unverified Claim",
            on_click=_set_claim_sample,
            args=("Scientists announced a commercial teleportation highway between Tokyo and Osaka in 2026.",),
            width="stretch",
        )

        claim_text = st.text_area(
            "Claim / Caption Text",
            height=135,
            key="claim_page_textarea",
            placeholder="Enter a statement, headline, or social media caption...",
        )
        st.session_state.claim_input = claim_text

        st.session_state.enable_online_lookup = st.checkbox(
            "Enable Online Lookup (Google Fact Check Tools API)",
            value=st.session_state.enable_online_lookup,
            key="claim_online_chk",
        )
        if st.session_state.enable_online_lookup:
            st.session_state.fact_check_api_key = st.text_input(
                "Google Fact Check API Key (optional if set in .env)",
                value=st.session_state.fact_check_api_key,
                type="password",
            )

        if st.button("Verify Claim Against Evidence", type="primary", width="stretch"):
            with st.spinner("Cleaning claim, retrieving offline passages, and verifying stance..."):
                run_claim_verification(claim_text)

    with col_kb:
        st.markdown("#### 2. Offline Knowledge Base Status")
        st.markdown(
            f"""
            <div class="tg-card" style="padding:0.85rem 1rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span><strong>PyMuPDF + TF-IDF Index</strong></span>
                    {status_pill(f"{len(kb.documents)} docs • {len(kb.chunks)} chunks", 'ok' if kb.documents else 'warn')}
                </div>
                <div style="font-size:0.8rem;color:#94a3b8;margin-top:0.35rem;">
                    Operates 100% locally without paid embedding APIs.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_docs = st.file_uploader(
            "Upload PDF or TXT Evidence Documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="claim_kb_uploader",
        )
        _handle_kb_uploads(uploaded_docs or [])

        if kb.documents:
            doc_rows = [
                {
                    "Document": d["document_name"],
                    "Chunks": d["chunk_count"],
                    "Size (KB)": round(d["size_bytes"] / 1024, 1),
                }
                for d in kb.documents.values()
            ]
            st.dataframe(pd.DataFrame(doc_rows), width="stretch", hide_index=True)
        else:
            st.warning("No offline documents indexed yet. Upload PDF or TXT files above.")

        c_kb1, c_kb2 = st.columns(2)
        if c_kb1.button("Reload knowledge_base/", width="stretch"):
            kb.load_directory()
            st.rerun()
        if c_kb2.button("Clear Knowledge Base", width="stretch"):
            kb.clear()
            st.rerun()

    st.markdown("<div class='tg-divider'></div>", unsafe_allow_html=True)
    ext = st.session_state.claim_extraction
    ev = st.session_state.claim_evaluation
    on_resp = st.session_state.online_response

    if ev:
        status = ev["claim_status"]
        st.markdown(
            f"""
            <div class="tg-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;color:#94a3b8;">Claim Verification Status</div>
                        <p style="margin:0.35rem 0 0 0;color:#e2e8f0;">{html.escape(str(ev['rationale']))}</p>
                    </div>
                    {status_pill(status, _claim_tone(status))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if status == "Insufficient evidence":
            st.markdown(
                """
                <div class="tg-banner-info">
                    <strong>Insufficient Evidence State:</strong> TrustGuard AI never guesses or invents citations when corroborating or refuting passages are absent. Upload authoritative PDF/TXT source documents or enable Google Fact Check lookup with a valid API key.
                </div>
                """,
                unsafe_allow_html=True,
            )

        ev_c1, ev_c2 = st.columns(2)
        with ev_c1:
            st.markdown(f"#### Supporting Evidence ({len(ev['supporting_evidence'])})")
            _render_evidence_cards(ev["supporting_evidence"], "No supporting evidence identified.")
        with ev_c2:
            st.markdown(f"#### Contradicting Evidence ({len(ev['contradicting_evidence'])})")
            _render_evidence_cards(ev["contradicting_evidence"], "No contradicting evidence identified.")

        if ext:
            with st.expander("Claim Cleaning & Extracted Propositions", expanded=False):
                st.write(f"**Cleaned Text:** {ext['cleaned_text']}")
                st.write("**Extracted Checkable Statements:**")
                for c in ext["extracted_claims"]:
                    st.markdown(f"- {c}")
                if ext["keywords"]:
                    st.write(f"**Keywords:** `{', '.join(ext['keywords'])}`")

        if on_resp and on_resp.get("status") not in (None, "ok", "disabled"):
            st.info(f"Online API status ({on_resp['status']}): {on_resp['message']}")
    else:
        st.info("Enter a statement or choose a sample claim above, then click **Verify Claim Against Evidence**.")


def _render_evidence_cards(items: list[dict[str, Any]], empty_text: str) -> None:
    if not items:
        st.caption(empty_text)
        return
    for item in items:
        cit = html.escape(format_citation(item))
        snippet = html.escape(str(item.get("relevant_text") or item.get("snippet") or ""))
        reason = html.escape(str(item.get("stance_reason") or ""))
        stance = str(item.get("stance") or "Context / Unclear")
        stance_tone = "ok" if stance == "Supporting" else ("high" if stance == "Contradicting" else "info")
        if item.get("source_type") == "offline":
            sim_val = float(item.get("similarity_score", 0.0))
            meta_line = (
                f"Document: <code>{html.escape(str(item.get('document_name')))}</code> • "
                f"Page: <code>{html.escape(str(item.get('page_number')))}</code> • "
                f"TF-IDF Cosine Similarity: <code>{sim_val:.4f}</code>"
            )
        else:
            raw_url = str(item.get("url") or "")
            safe_link = (
                f"<a href='{html.escape(raw_url, quote=True)}' target='_blank' rel='noopener noreferrer' style='color:#38bdf8;'>Open verified source ↗</a>"
                if raw_url.startswith(("https://", "http://"))
                else "<span>No valid URL</span>"
            )
            meta_line = (
                f"Publisher: <code>{html.escape(str(item.get('publisher')))}</code> • "
                f"Rating: <code>{html.escape(str(item.get('textual_rating') or 'N/A'))}</code> • "
                f"{safe_link}"
            )
        st.markdown(
            f"""
            <div class="tg-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap;">
                    <strong style="color:#f8fafc;">{cit}</strong>
                    {status_pill(stance, stance_tone)}
                </div>
                <div style="font-size:0.83rem;margin:0.35rem 0;color:#94a3b8;">{meta_line}</div>
                <p style="margin:0.45rem 0;color:#e2e8f0;font-size:0.92rem;">{snippet}</p>
                <div style="font-size:0.81rem;color:#94a3b8;"><em>Stance Evaluation: {reason}</em></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_evidence_sources_page() -> None:
    _section_header(
        "database",
        "Evidence & Sources Explorer",
        "Separates retrieved raw passages and similarity indicators from verified stance conclusions.",
    )

    ev = st.session_state.claim_evaluation
    offline_hits = st.session_state.offline_hits

    st.markdown(
        """
        <div class="tg-banner-info">
            <strong>Retrieved Evidence vs. Verified Conclusions:</strong> High TF-IDF cosine similarity indicates topical keyword overlap only. TrustGuard AI separately checks sentence-level proposition alignment, negation, antonyms, and numeric consistency before assigning Supporting or Contradicting status.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not ev:
        st.info("Run Claim Verification to populate retrieved supporting, contradicting, and contextual evidence.")
        return

    status = ev["claim_status"]
    st.markdown(
        f"""
        <div class="tg-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div style="font-size:0.75rem;text-transform:uppercase;color:#94a3b8;">Verified Conclusion</div>
                    <p style="margin:0.25rem 0 0 0;color:#e2e8f0;">{html.escape(str(ev['rationale']))}</p>
                </div>
                {status_pill(status, _claim_tone(status))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if offline_hits:
        st.markdown("#### Offline Retrieval Similarity Indicators")
        df_hits = pd.DataFrame(
            [
                {
                    "Source": f"{h['document_name']} (p.{h['page_number']})",
                    "Cosine Similarity": h["similarity_score"],
                }
                for h in offline_hits
            ]
        )
        chart = (
            alt.Chart(df_hits)
            .mark_bar(cornerRadiusEnd=5, size=24)
            .encode(
                x=alt.X("Cosine Similarity:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Source:N", sort="-x", title=""),
                color=alt.value("#2dd4bf"),
                tooltip=["Source", alt.Tooltip("Cosine Similarity:Q", format=".4f")],
            )
            .properties(height=min(240, 40 * len(df_hits) + 30))
        )
        st.altair_chart(_style_dark_chart(chart), width="stretch")

    t_sup, t_con, t_ctx = st.tabs(
        [
            f"Supporting ({len(ev['supporting_evidence'])})",
            f"Contradicting ({len(ev['contradicting_evidence'])})",
            f"Retrieved Context / Unclear ({len(ev['contextual_evidence'])})",
        ]
    )
    with t_sup:
        _render_evidence_cards(ev["supporting_evidence"], "No supporting evidence identified.")
    with t_con:
        _render_evidence_cards(ev["contradicting_evidence"], "No contradicting evidence identified.")
    with t_ctx:
        _render_evidence_cards(ev["contextual_evidence"], "No additional contextual passages.")


def render_final_report_page() -> None:
    _section_header(
        "report",
        "Final Trust Report — Executive Summary",
        "Structured, exportable multi-signal report keeping image forensics and claim verification strictly independent.",
    )

    manip_dict = (
        st.session_state.manip_result.to_report_dict()
        if st.session_state.manip_result is not None
        else None
    )
    report = build_trust_report(
        image_info=st.session_state.image_info,
        ai_result=st.session_state.ai_result,
        manip_result=manip_dict,
        claim_text=st.session_state.claim_input,
        claim_extraction=st.session_state.claim_extraction,
        claim_evaluation=st.session_state.claim_evaluation,
    )

    html_report = render_report_html(report)
    pdf_bytes = render_report_pdf_bytes(report)
    json_report = json.dumps(report, indent=2)

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download HTML Report",
        data=html_report.encode("utf-8"),
        file_name="trustguard_report.html",
        mime="text/html",
        width="stretch",
    )
    d2.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name="trustguard_report.pdf",
        mime="application/pdf",
        width="stretch",
    )
    d3.download_button(
        "Download JSON Data",
        data=json_report.encode("utf-8"),
        file_name="trustguard_report.json",
        mime="application/json",
        width="stretch",
    )

    st.markdown("<div class='tg-divider'></div>", unsafe_allow_html=True)

    ai_det = report.get("ai_detection") or {}
    manip = report.get("manipulation_analysis") or {}
    ai_pill = status_pill(
        str(ai_det.get("screening_label", "Not Run")),
        _ai_tone(ai_det) if ai_det else "info",
    )
    manip_pill = status_pill(
        str(manip.get("overall_indicator_level", "Not Run")),
        _manip_tone(manip.get("overall_indicator_level")) if manip else "info",
    )
    claim_pill = status_pill(
        str(report.get("claim_status", "Not evaluated")),
        _claim_tone(report.get("claim_status")),
    )

    st.markdown(
        f"""
        <div class="tg-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;color:#38bdf8;">Executive Assessment • {html.escape(report['generated_at_utc'])}</div>
                    <p style="margin:0.4rem 0 0 0;color:#f8fafc;">{html.escape(report['overall_assessment']['narrative'])}</p>
                </div>
            </div>
            <div style="margin-top:0.75rem;display:flex;gap:0.65rem;flex-wrap:wrap;">
                <span>AI Screening: {ai_pill}</span>
                <span>Manipulation: {manip_pill}</span>
                <span>Claim Status: {claim_pill}</span>
            </div>
        </div>
        <div class="tg-banner-info">
            <strong>Independence Principle:</strong> {html.escape(report['overall_assessment']['independence_notice'])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Visual Executive Indicators (strictly real data)
    if ai_det or report["supporting_evidence"] or report["contradicting_evidence"] or report["contextual_evidence"]:
        rc1, rc2 = st.columns(2)
        with rc1:
            if ai_det and not ai_det.get("is_fallback"):
                df_ai = pd.DataFrame(
                    [
                        {"Signal": "AI-Generation Signal", "Score": float(ai_det.get("ai_probability", 0.0))},
                        {"Signal": "Non-AI / Natural Signal", "Score": float(ai_det.get("real_probability", 0.0))},
                    ]
                )
                ch1 = (
                    alt.Chart(df_ai)
                    .mark_bar(cornerRadiusEnd=5, size=26)
                    .encode(
                        x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        y=alt.Y("Signal:N", sort=None, title=""),
                        color=alt.Color(
                            "Signal:N",
                            scale=alt.Scale(
                                domain=["AI-Generation Signal", "Non-AI / Natural Signal"],
                                range=["#f87171", "#2dd4bf"],
                            ),
                            legend=None,
                        ),
                    )
                    .properties(height=115, title=f"AI Model Signal ({ai_det.get('model_name', '')})")
                )
                st.altair_chart(_style_dark_chart(ch1), width="stretch")
        with rc2:
            ev_counts = pd.DataFrame(
                [
                    {"Bucket": "Supporting", "Records": len(report["supporting_evidence"])},
                    {"Bucket": "Contradicting", "Records": len(report["contradicting_evidence"])},
                    {"Bucket": "Contextual", "Records": len(report["contextual_evidence"])},
                ]
            )
            ch2 = (
                alt.Chart(ev_counts)
                .mark_bar(cornerRadiusEnd=5, size=26)
                .encode(
                    x=alt.X("Records:Q", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("Bucket:N", sort=None, title=""),
                    color=alt.Color(
                        "Bucket:N",
                        scale=alt.Scale(
                            domain=["Supporting", "Contradicting", "Contextual"],
                            range=["#2dd4bf", "#f87171", "#38bdf8"],
                        ),
                        legend=None,
                    ),
                )
                .properties(height=115, title="Claim Evidence Breakdown")
            )
            st.altair_chart(_style_dark_chart(ch2), width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Independent Image Assessment")
        if report["image_information"]:
            st.json(report["image_information"])
        else:
            st.caption("No image uploaded.")
        if report["ai_detection"]:
            st.write(f"**Model:** {report['model_name']}")
            st.write(
                f"**Result:** {report['ai_detection'].get('screening_label')} "
                f"({report['ai_detection'].get('ai_probability', 0.0):.1%})"
            )

        st.markdown("#### Manipulation Indicators")
        if report["manipulation_analysis"]:
            st.write(f"**Indicator Level:** {report['manipulation_analysis'].get('overall_indicator_level')}")
            for a in report["manipulation_analysis"].get("anomalies", []):
                st.markdown(f"- **[{a['severity'].upper()}]** {a['indicator']}: {a['detail']}")
        else:
            st.caption("Manipulation analysis not run.")

    with col_b:
        st.markdown("#### Independent Claim Assessment")
        st.write(f"**Claim Text:** {report['claim_text'] or 'None provided'}")
        st.write(f"**Claim Status:** {report['claim_status']}")
        if report["claim_rationale"]:
            st.write(f"**Rationale:** {report['claim_rationale']}")

        st.markdown("**Supporting Evidence**")
        if report["supporting_evidence"]:
            for item in report["supporting_evidence"]:
                st.markdown(f"- {format_citation(item)}")
        else:
            st.caption("None")

        st.markdown("**Contradicting Evidence**")
        if report["contradicting_evidence"]:
            for item in report["contradicting_evidence"]:
                st.markdown(f"- {format_citation(item)}")
        else:
            st.caption("None")

        st.markdown("**Source References**")
        if report["source_references"]:
            for idx, ref in enumerate(report["source_references"], 1):
                st.markdown(f"{idx}. {ref}")
        else:
            st.caption("No references cited.")

    with st.expander("Scope & Technical Limitations", expanded=True):
        for lim in report["limitations"]:
            st.markdown(f"- {lim}")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    page = render_sidebar()

    if page == "Home Dashboard":
        st.markdown(
            f"""
            <div class="tg-hero">
                <span class="tg-badge">{_SVG_ICONS['shield']} TRUSTGUARD AI • CYBER FORENSICS &amp; VERIFICATION</span>
                <h1>TrustGuard AI</h1>
                <p>AI-powered image authenticity screening, forensic manipulation indicators, and evidence-grounded claim verification in one unified workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_home_dashboard()
    else:
        st.markdown(
            f"""
            <div class="tg-hero-compact">
                <div style="display:flex;align-items:center;gap:0.7rem;">
                    <span class="tg-icon-box">{_SVG_ICONS['shield']}</span>
                    <div>
                        <div style="font-size:1.1rem;font-weight:700;color:#f8fafc;">TrustGuard AI</div>
                        <div style="font-size:0.8rem;color:#94a3b8;">{html.escape(page)}</div>
                    </div>
                </div>
                <span class="tg-badge">INDEPENDENT MULTI-SIGNAL PIPELINE</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if page == "Image Authenticity Analysis":
            render_image_authenticity_page()
        elif page == "Manipulation Analysis":
            render_manipulation_page()
        elif page == "Claim Verification":
            render_claim_verification_page()
        elif page == "Evidence and Sources":
            render_evidence_sources_page()
        elif page == "Final Trust Report":
            render_final_report_page()


if __name__ == "__main__":
    main()

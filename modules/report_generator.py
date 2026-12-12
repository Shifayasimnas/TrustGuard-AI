"""Structured Final Trust Report builder with HTML and PDF (PyMuPDF) export."""

from __future__ import annotations

import html
import io
from datetime import datetime, timezone
from typing import Any

import pymupdf  # PyMuPDF

from utils.source_utils import deduplicate_evidence, format_citation


def _build_overall_assessment(
    ai_result: dict[str, Any] | None,
    manip_result: dict[str, Any] | None,
    claim_eval: dict[str, Any] | None,
    claim_text: str,
) -> dict[str, str]:
    """Summarize the three independent dimensions without conflating image authenticity with claim truth."""
    parts: list[str] = []

    if ai_result:
        parts.append(
            f"Image AI Screening ({ai_result.get('model_name', 'N/A')}): "
            f"{ai_result.get('screening_label', 'N/A')} "
            f"(AI-signal score: {float(ai_result.get('ai_probability', 0.0)):.1%})."
        )
    else:
        parts.append("Image AI Screening: Not run.")

    if manip_result:
        parts.append(
            f"Manipulation Indicators: {manip_result.get('overall_indicator_level', 'N/A')} "
            "technical anomaly level (EXIF/ELA/OpenCV)."
        )
    else:
        parts.append("Manipulation Indicators: Not run.")

    if claim_text.strip() and claim_eval:
        parts.append(
            f"Claim Verification: {claim_eval.get('claim_status', 'Insufficient evidence')} — "
            f"{claim_eval.get('rationale', '')}"
        )
    elif claim_text.strip():
        parts.append("Claim Verification: Claim entered, awaiting verification run.")
    else:
        parts.append("Claim Verification: No claim or caption provided.")

    return {
        "headline": "Independent Multi-Signal Screening Summary",
        "independence_notice": (
            "Visual authenticity screening and factual claim verification are evaluated independently. "
            "An authentic photograph can accompany a false or out-of-context claim, and an AI-generated "
            "image can accompany an accurate statement."
        ),
        "narrative": " ".join(parts),
    }


def build_trust_report(
    image_info: dict[str, Any] | None,
    ai_result: dict[str, Any] | None,
    manip_result: dict[str, Any] | None,
    claim_text: str,
    claim_extraction: dict[str, Any] | None,
    claim_evaluation: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the complete structured TrustGuard AI screening report."""
    supporting = list((claim_evaluation or {}).get("supporting_evidence") or [])
    contradicting = list((claim_evaluation or {}).get("contradicting_evidence") or [])
    contextual = list((claim_evaluation or {}).get("contextual_evidence") or [])

    all_evidence = deduplicate_evidence(supporting + contradicting + contextual)
    source_references = [format_citation(item) for item in all_evidence]

    limitations: list[str] = [
        "Automated screening never proves an image is definitively authentic or fake.",
    ]
    if ai_result:
        limitations.extend(ai_result.get("limitations") or [])
    if manip_result:
        limitations.extend(manip_result.get("limitations") or [])
    limitations.append(
        "Claim verification reflects only documents in the loaded knowledge base and available external fact-checks; "
        "absence of evidence is reported as 'Insufficient evidence'."
    )
    # Deduplicate preserving order
    unique_limitations = list(dict.fromkeys(limitations))

    overall = _build_overall_assessment(ai_result, manip_result, claim_evaluation, claim_text or "")

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "image_information": image_info or {},
        "ai_detection": ai_result or {},
        "model_name": (ai_result or {}).get("model_name", "Not executed"),
        "manipulation_analysis": manip_result or {},
        "claim_text": claim_text or "",
        "cleaned_claim_text": (claim_extraction or {}).get("cleaned_text", ""),
        "extracted_claims": (claim_extraction or {}).get("extracted_claims", []),
        "claim_status": (claim_evaluation or {}).get(
            "claim_status",
            "Not evaluated" if not (claim_text or "").strip() else "Insufficient evidence",
        ),
        "claim_rationale": (claim_evaluation or {}).get("rationale", ""),
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "contextual_evidence": contextual,
        "source_references": source_references,
        "overall_assessment": overall,
        "limitations": unique_limitations,
    }


def _render_evidence_html(items: list[dict[str, Any]], empty_msg: str) -> str:
    if not items:
        return f"<p class='muted'>{html.escape(empty_msg)}</p>"
    rows = []
    for item in items:
        cit = html.escape(format_citation(item))
        snippet = html.escape((item.get("snippet") or item.get("relevant_text") or "")[:450])
        reason = html.escape(item.get("stance_reason") or "")
        rows.append(
            f"<li><strong>{cit}</strong><br><span>{snippet}</span>"
            + (f"<br><em class='muted'>{reason}</em>" if reason else "")
            + "</li>"
        )
    return "<ul>" + "".join(rows) + "</ul>"


def render_report_html(report: dict[str, Any]) -> str:
    """Render the structured report as a standalone, clean HTML document."""
    img = report.get("image_information") or {}
    ai = report.get("ai_detection") or {}
    manip = report.get("manipulation_analysis") or {}
    overall = report.get("overall_assessment") or {}

    anomalies = manip.get("anomalies") or []
    anomalies_html = (
        "<ul>"
        + "".join(
            f"<li><strong>[{html.escape(a.get('severity', '').upper())}] {html.escape(a.get('indicator', ''))}</strong>: "
            f"{html.escape(a.get('detail', ''))}</li>"
            for a in anomalies
        )
        + "</ul>"
        if anomalies
        else "<p class='muted'>Manipulation analysis not executed.</p>"
    )

    refs = report.get("source_references") or []
    refs_html = (
        "<ol>" + "".join(f"<li>{html.escape(r)}</li>" for r in refs) + "</ol>"
        if refs
        else "<p class='muted'>No external or local sources cited.</p>"
    )

    lims = report.get("limitations") or []
    lims_html = "<ul>" + "".join(f"<li>{html.escape(l)}</li>" for l in lims) + "</ul>"

    ai_score_str = f"{float(ai.get('ai_probability', 0.0)):.1%}" if ai else "N/A"
    ai_label = ai.get("screening_label", "Not executed")
    manip_level = manip.get("overall_indicator_level", "Not executed")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TrustGuard AI Screening Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; max-width: 920px; margin: 32px auto; padding: 0 20px; line-height: 1.55; }}
  h1, h2, h3 {{ color: #0f172a; margin-top: 1.4em; }}
  .header {{ background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 10px; }}
  .header h1 {{ color: #f8fafc; margin: 0 0 6px 0; }}
  .muted {{ color: #475569; font-size: 0.92em; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px; background: #f8fafc; }}
  .notice {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px; border-radius: 6px; margin: 14px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
  th, td {{ text-align: left; border-bottom: 1px solid #e2e8f0; padding: 8px 10px; font-size: 0.94em; }}
  th {{ width: 32%; color: #334155; }}
</style>
</head>
<body>
  <div class="header">
    <h1>TrustGuard AI — Screening &amp; Verification Report</h1>
    <div>Generated: {html.escape(report.get('generated_at_utc', ''))}</div>
  </div>

  <div class="notice">
    <strong>Independence &amp; Uncertainty Notice:</strong> {html.escape(overall.get('independence_notice', ''))}
  </div>

  <div class="grid">
    <div class="card">
      <div class="muted">AI-Generation Screening</div>
      <div><strong>{html.escape(str(ai_label))}</strong></div>
      <div>Score: {html.escape(ai_score_str)}</div>
      <div class="muted">Model: {html.escape(str(report.get('model_name', 'N/A')))}</div>
    </div>
    <div class="card">
      <div class="muted">Manipulation Indicators</div>
      <div><strong>{html.escape(str(manip_level))}</strong></div>
      <div class="muted">EXIF + ELA + OpenCV checks</div>
    </div>
    <div class="card">
      <div class="muted">Claim Verification Status</div>
      <div><strong>{html.escape(str(report.get('claim_status', 'Not evaluated')))}</strong></div>
      <div class="muted">Evidence records: {len(refs)}</div>
    </div>
  </div>

  <h2>1. Overall Assessment</h2>
  <p>{html.escape(overall.get('narrative', ''))}</p>

  <h2>2. Uploaded Image Information</h2>
  <table>
    <tr><th>Filename</th><td>{html.escape(str(img.get('filename', 'None uploaded')))}</td></tr>
    <tr><th>Format / Mode</th><td>{html.escape(str(img.get('format', 'N/A')))} / {html.escape(str(img.get('mode', 'N/A')))}</td></tr>
    <tr><th>Dimensions</th><td>{html.escape(str(img.get('width', 'N/A')))} x {html.escape(str(img.get('height', 'N/A')))} px</td></tr>
    <tr><th>File Size</th><td>{html.escape(str(img.get('file_size_kb', 'N/A')))} KB</td></tr>
    <tr><th>SHA-256</th><td><code>{html.escape(str(img.get('sha256', 'N/A')))}</code></td></tr>
  </table>

  <h2>3. AI-Generated Image Screening</h2>
  <table>
    <tr><th>Model Name</th><td>{html.escape(str(ai.get('model_name', 'Not executed')))}</td></tr>
    <tr><th>Screening Label</th><td>{html.escape(str(ai_label))}</td></tr>
    <tr><th>AI Signal Score</th><td>{html.escape(ai_score_str)} (threshold: {float(ai.get('threshold_used', 0.65)):.0%})</td></tr>
    <tr><th>Interpretation</th><td>{html.escape(str(ai.get('uncertainty_note', 'N/A')))}</td></tr>
  </table>

  <h2>4. Manipulation Analysis Indicators</h2>
  <p>{html.escape(str(manip.get('summary_note', 'Manipulation analysis not executed.')))}</p>
  {anomalies_html}

  <h2>5. Claim Verification</h2>
  <p><strong>Submitted Claim / Caption:</strong> {html.escape(report.get('claim_text') or 'None provided')}</p>
  <p><strong>Status:</strong> {html.escape(str(report.get('claim_status', 'Not evaluated')))} — {html.escape(str(report.get('claim_rationale', '')))}</p>

  <h3>Supporting Evidence</h3>
  {_render_evidence_html(report.get('supporting_evidence') or [], 'No supporting evidence identified.')}

  <h3>Contradicting Evidence</h3>
  {_render_evidence_html(report.get('contradicting_evidence') or [], 'No contradicting evidence identified.')}

  <h3>Source References</h3>
  {refs_html}

  <h2>6. Limitations</h2>
  {lims_html}
</body>
</html>
"""


def render_report_pdf_bytes(report: dict[str, Any]) -> bytes:
    """Generate a clean multi-page PDF report from the HTML report using PyMuPDF Story."""
    html_str = render_report_html(report)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=html_str)
    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (36, 36, -36, -36)

    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    return buf.getvalue()


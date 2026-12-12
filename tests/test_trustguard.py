"""Comprehensive verification test suite for TrustGuard AI."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from modules.claim_extractor import evaluate_claim_evidence, extract_claims
from modules.image_detector import AIImageDetector, preprocess_detectra, preprocess_pe_tiny
from modules.manipulation_checker import analyze_manipulation
from modules.offline_retriever import OfflineKnowledgeBase
from modules.online_retriever import search_google_fact_check
from modules.report_generator import (
    build_trust_report,
    render_report_html,
    render_report_pdf_bytes,
)
from utils.image_utils import load_image_from_bytes


def _make_sample_image_bytes(fmt: str, mode: str = "RGB", size: tuple[int, int] = (400, 300), with_exif: bool = False) -> bytes:
    rng = np.random.default_rng(123)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(20, 235, (size[1], size[0], channels), dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    save_kwargs = {}
    if fmt == "JPEG":
        if mode == "RGBA":
            img = img.convert("RGB")
        save_kwargs["quality"] = 90
    if with_exif and fmt in ("JPEG", "PNG", "TIFF"):
        exif = img.getexif()
        exif[0x010F] = "Nikon"
        exif[0x0110] = "Z6 II"
        save_kwargs["exif"] = exif
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


class TrustGuardTestSuite(unittest.TestCase):
    def test_multiple_image_formats_and_preprocessing(self) -> None:
        detector = AIImageDetector()
        for ext, fmt, mode in [
            ("png", "PNG", "RGBA"),
            ("jpg", "JPEG", "RGB"),
            ("webp", "WEBP", "RGB"),
            ("bmp", "BMP", "RGB"),
            ("tiff", "TIFF", "RGB"),
            ("gif", "GIF", "RGB"),
        ]:
            raw = _make_sample_image_bytes(fmt=fmt, mode=mode)
            img, info = load_image_from_bytes(raw, filename=f"test.{ext}")
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(info["width"], 400)
            self.assertEqual(info["height"], 300)

            t_det = preprocess_detectra(img)
            self.assertEqual(t_det.shape, (1, 3, 384, 384))
            self.assertEqual(t_det.dtype, np.float32)

            t_pe = preprocess_pe_tiny(img)
            self.assertEqual(t_pe.shape, (1, 3, 256, 256))
            self.assertEqual(t_pe.dtype, np.float32)

            res = detector.predict(img)
            self.assertGreaterEqual(res.ai_probability, 0.0)
            self.assertLessEqual(res.ai_probability, 1.0)

    def test_invalid_files_rejected_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            load_image_from_bytes(b"", filename="empty.jpg")
        with self.assertRaises(ValueError):
            load_image_from_bytes(b"not an image at all 123456", filename="corrupt.jpg")

        kb = OfflineKnowledgeBase()
        with self.assertRaises(ValueError):
            kb.add_document_bytes(b"binary", filename="unsupported.docx")

    def test_missing_model_files_fallback(self) -> None:
        img, _ = load_image_from_bytes(_make_sample_image_bytes("PNG"), "sample.png")
        det = AIImageDetector(
            detectra_path=Path("models/nonexistent_detectra.onnx"),
            backup_path=Path("models/nonexistent_pe.onnx"),
        )
        res = det.predict(img)
        self.assertTrue(res.is_fallback)
        self.assertIn("Fallback", res.model_name)
        self.assertGreaterEqual(res.ai_probability, 0.0)
        self.assertLessEqual(res.ai_probability, 1.0)

    def test_both_onnx_models_if_present(self) -> None:
        det = AIImageDetector()
        avail = det.get_available_models()
        img, _ = load_image_from_bytes(_make_sample_image_bytes("JPEG"), "sample.jpg")
        if avail["detectra_v3"]:
            r1 = det.predict(img, preferred_model="detectra_v3")
            self.assertFalse(r1.is_fallback)
            self.assertIn("Detectra v3", r1.model_name)
        if avail["pe_tiny"]:
            r2 = det.predict(img, preferred_model="pe_tiny")
            self.assertFalse(r2.is_fallback)
            self.assertIn("PE-Core Tiny", r2.model_name)

    def test_manipulation_analysis_exif_ela_opencv(self) -> None:
        raw_exif = _make_sample_image_bytes("JPEG", with_exif=True)
        img1, info1 = load_image_from_bytes(raw_exif, "photo.jpg")
        m1 = analyze_manipulation(img1, raw_exif, info1)
        self.assertTrue(m1.exif_summary["has_exif"])
        self.assertEqual(m1.exif_summary["camera_make"], "Nikon")
        self.assertIsNotNone(m1.ela_image_rgb)
        self.assertIsNotNone(m1.noise_map_rgb)

        # Extension mismatch test
        raw_png = _make_sample_image_bytes("PNG")
        img2, info2 = load_image_from_bytes(raw_png, "misnamed.jpg")
        m2 = analyze_manipulation(img2, raw_png, info2)
        self.assertTrue(m2.format_checks["extension_mismatch"])

    def test_offline_kb_claim_verification_and_missing_api_key(self) -> None:
        kb = OfflineKnowledgeBase()
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "The city transit rail network opened 14 new stations in 2024.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "National wind power capacity reached 48 gigawatts in 2024.")
        pdf_bytes = doc.tobytes()
        doc.close()

        added = kb.add_document_bytes(pdf_bytes, "infra_report.pdf")
        self.assertEqual(added, 2)

        # Supported
        ext_sup = extract_claims("The city transit rail network opened 14 new stations in 2024.")
        hits_sup = kb.search(ext_sup.cleaned_text, top_k=3)
        ev_sup = evaluate_claim_evidence(ext_sup.cleaned_text, hits_sup, [])
        self.assertEqual(ev_sup["claim_status"], "Supported")
        self.assertEqual(hits_sup[0]["document_name"], "infra_report.pdf")
        self.assertEqual(hits_sup[0]["page_number"], 1)

        # Contradicted
        ext_con = extract_claims("National wind power capacity reached 120 gigawatts in 2024.")
        hits_con = kb.search(ext_con.cleaned_text, top_k=3)
        ev_con = evaluate_claim_evidence(ext_con.cleaned_text, hits_con, [])
        self.assertEqual(ev_con["claim_status"], "Contradicted")

        # Insufficient evidence
        ext_ins = extract_claims("Submarine volcanoes erupted beneath Zurich in 1998.")
        hits_ins = kb.search(ext_ins.cleaned_text, top_k=3)
        ev_ins = evaluate_claim_evidence(ext_ins.cleaned_text, hits_ins, [])
        self.assertEqual(ev_ins["claim_status"], "Insufficient evidence")

        # Mixed evidence via mock online + offline hits
        ev_mix = evaluate_claim_evidence(
            ext_sup.cleaned_text,
            hits_sup,
            [
                {
                    "source_type": "online",
                    "publisher": "Example FactCheck",
                    "title": "Transit expansion review",
                    "textual_rating": "False",
                    "url": "https://example.org/factcheck",
                    "snippet": "Rated False",
                }
            ],
        )
        self.assertEqual(ev_mix["claim_status"], "Mixed evidence")

        # Missing API key returns not_configured with zero fabricated records
        on_res = search_google_fact_check("Test claim", api_key="")
        self.assertEqual(on_res["status"], "not_configured")
        self.assertEqual(on_res["results"], [])

    def test_claim_verification_guards_against_false_confidence(self) -> None:
        kb = OfflineKnowledgeBase()
        loaded = kb.load_directory()
        self.assertIn("media_verification_reference.txt", loaded)

        # Ensure chunks do not cut words in half at chunk boundaries
        for chunk in kb.chunks:
            self.assertFalse(
                chunk.text.startswith("ity "),
                f"Chunk started mid-word: {chunk.text[:40]!r}",
            )

        # 1. Misleading claim with both "no EXIF" and "proves" must be Contradicted by "does not prove"
        c_misleading = "Because this photo has no EXIF camera tags, it proves the image was faked with AI."
        hits1 = kb.search(c_misleading, top_k=5)
        ev1 = evaluate_claim_evidence(c_misleading, hits1, [])
        self.assertEqual(ev1["claim_status"], "Contradicted")

        # 2. Accurate C2PA statement should be Supported
        c_supported = "C2PA Content Credentials use cryptographic provenance metadata to record capture or AI generation."
        hits2 = kb.search(c_supported, top_k=5)
        ev2 = evaluate_claim_evidence(c_supported, hits2, [])
        self.assertEqual(ev2["claim_status"], "Supported")

        # 3. Overclaim leap ("proves every image is genuine and unedited") must NOT be Supported
        c_overclaim = "C2PA cryptographic provenance metadata proves every image is genuine and unedited."
        hits3 = kb.search(c_overclaim, top_k=5)
        ev3 = evaluate_claim_evidence(c_overclaim, hits3, [])
        self.assertEqual(ev3["claim_status"], "Insufficient evidence")

        # 4. Antonym contradiction without explicit "not"
        kb_ant = OfflineKnowledgeBase()
        kb_ant.add_document_bytes(
            b"National wind power capacity increased significantly in 2024 across all regions.",
            "energy.txt",
        )
        hits_ant = kb_ant.search("National wind power capacity decreased significantly in 2024.", top_k=3)
        ev_ant = evaluate_claim_evidence("National wind power capacity decreased significantly in 2024.", hits_ant, [])
        self.assertEqual(ev_ant["claim_status"], "Contradicted")

        # 5. Topical TF-IDF match without proposition overlap must stay Insufficient evidence
        hits_topical = kb_ant.search("National wind power capacity powers 500 electric trains in 2024.", top_k=3)
        ev_topical = evaluate_claim_evidence("National wind power capacity powers 500 electric trains in 2024.", hits_topical, [])
        self.assertEqual(ev_topical["claim_status"], "Insufficient evidence")

    def test_online_api_key_redacted_on_error(self) -> None:
        from modules.online_retriever import _redact_secrets

        raw_err = "400 Client Error for url: https://factchecktools.googleapis.com/v1alpha1/claims:search?query=hi&key=SECRET_XYZ_999&languageCode=en"
        scrubbed = _redact_secrets(raw_err, "SECRET_XYZ_999")
        self.assertNotIn("SECRET_XYZ_999", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)

    def test_final_report_html_and_pdf(self) -> None:
        raw = _make_sample_image_bytes("JPEG", with_exif=True)
        img, info = load_image_from_bytes(raw, "evidence.jpg")
        det = AIImageDetector()
        ai_res = det.predict(img).to_dict()
        manip_res = analyze_manipulation(img, raw, info).to_report_dict()

        report = build_trust_report(
            image_info=info,
            ai_result=ai_res,
            manip_result=manip_res,
            claim_text="Unverified claim",
            claim_extraction={"cleaned_text": "Unverified claim", "extracted_claims": ["Unverified claim"]},
            claim_evaluation={
                "claim_status": "Insufficient evidence",
                "rationale": "No sources matched.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "contextual_evidence": [],
            },
        )
        html_str = render_report_html(report)
        self.assertIn("TrustGuard AI", html_str)
        self.assertIn("Insufficient evidence", html_str)
        pdf_bytes = render_report_pdf_bytes(report)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


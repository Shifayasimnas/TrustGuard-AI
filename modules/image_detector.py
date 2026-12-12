"""AI-generated image screening module using ONNX Runtime (Detectra v3 primary, PE-Tiny backup)."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

DETECTRA_MODEL_PATH = Path(os.getenv("DETECTRA_MODEL_PATH", str(MODELS_DIR / "detectra_v3.onnx")))
DETECTRA_URL = "https://huggingface.co/TensorFold/detectra-v1/resolve/main/model.onnx"
DETECTRA_SHA256 = "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"
DETECTRA_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DETECTRA_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PE_TINY_MODEL_PATH = Path(os.getenv("BACKUP_MODEL_PATH", str(MODELS_DIR / "pe_tiny.onnx")))
PE_TINY_URL = "https://huggingface.co/Deckard618/imdet/resolve/main/pe_tiny/model.onnx"

DEFAULT_AI_THRESHOLD = 0.65
BORDERLINE_LOWER = 0.35


@dataclass
class ImageDetectionResult:
    """Structured result for AI-generated image screening."""

    model_name: str
    model_source: str
    architecture: str
    ai_probability: float
    real_probability: float
    raw_score: float
    threshold_used: float
    screening_label: str
    confidence_band: str
    uncertainty_note: str
    limitations: list[str]
    inference_time_ms: float
    execution_provider: str
    is_fallback: bool
    model_path: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    x_clipped = float(np.clip(x, -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(-x_clipped)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(url: str, dest: Path, expected_sha256: str | None = None, timeout: int = 60) -> Path:
    """Download an ONNX model file safely to disk and verify optional SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        f.write(chunk)
        if expected_sha256:
            actual = _sha256_file(tmp_path)
            if actual.lower() != expected_sha256.lower():
                raise ValueError(f"SHA-256 mismatch for {dest.name}; downloaded file was discarded")
        tmp_path.replace(dest)
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def preprocess_detectra(image: Image.Image, resize: int = 440, crop: int = 384) -> np.ndarray:
    """Exact Detectra v3 preprocessing: shortest edge -> 440 bilinear -> center-crop 384 -> ImageNet norm."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = resize / min(w, h)
    new_w = max(crop, round(w * scale))
    new_h = max(crop, round(h * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    rw, rh = resized.size
    left = (rw - crop) // 2
    top = (rh - crop) // 2
    cropped = resized.crop((left, top, left + crop, top + crop))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - DETECTRA_MEAN) / DETECTRA_STD
    return arr.transpose(2, 0, 1)[None, ...]


def preprocess_pe_tiny(image: Image.Image, size: int = 256) -> np.ndarray:
    """Exact PE-Tiny preprocessing: shorter side -> 256 bilinear -> center-crop 256 -> [0, 1] RGB."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = size / min(w, h)
    new_w = max(size, round(w * scale))
    new_h = max(size, round(h * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    rw, rh = resized.size
    left = (rw - size) // 2
    top = (rh - size) // 2
    cropped = resized.crop((left, top, left + size, top + size))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None, ...]


def _classify_probability(ai_prob: float, threshold: float = DEFAULT_AI_THRESHOLD) -> tuple[str, str, str]:
    if ai_prob >= threshold:
        distance = ai_prob - threshold
        band = "High screening signal" if distance >= 0.20 else "Moderate-to-high screening signal"
        return (
            "Elevated AI-Generation Signals",
            band,
            (
                f"Model score ({ai_prob:.1%}) is at or above the {threshold:.0%} screening threshold. "
                "This indicates visual patterns statistically associated with synthetic generators, "
                "not definitive proof."
            ),
        )
    if ai_prob >= BORDERLINE_LOWER:
        return (
            "Inconclusive / Borderline Signals",
            "Uncertain band",
            (
                f"Model score ({ai_prob:.1%}) falls in the borderline band "
                f"({BORDERLINE_LOWER:.0%}–{threshold:.0%}). Heavy compression, cropping, filters, "
                "or hybrid editing can shift scores into this range."
            ),
        )
    return (
        "Low AI-Generation Signals",
        "Low synthetic signal",
        (
            f"Model score ({ai_prob:.1%}) is below the borderline range (<{BORDERLINE_LOWER:.0%}). "
            "Absence of detected AI signals does not guarantee an image is unedited or authentic."
        ),
    )


def _create_ort_session(model_path: Path) -> tuple[ort.InferenceSession, str]:
    """Create an ONNX Runtime session, preferring CPU for deterministic portability."""
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
    active_provider = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
    return session, active_provider


class AIImageDetector:
    """Runs local ONNX AI-image screening with Detectra v3, PE-Tiny backup, and heuristic fallback."""

    def __init__(
        self,
        detectra_path: Path = DETECTRA_MODEL_PATH,
        backup_path: Path = PE_TINY_MODEL_PATH,
    ) -> None:
        self.detectra_path = Path(detectra_path)
        self.backup_path = Path(backup_path)
        self._sessions: dict[str, tuple[ort.InferenceSession, str]] = {}

    def get_available_models(self) -> dict[str, bool]:
        return {
            "detectra_v3": self.detectra_path.is_file() and self.detectra_path.stat().st_size > 0,
            "pe_tiny": self.backup_path.is_file() and self.backup_path.stat().st_size > 0,
        }

    def _get_session(self, key: str, path: Path) -> tuple[ort.InferenceSession, str]:
        if key not in self._sessions:
            self._sessions[key] = _create_ort_session(path)
        return self._sessions[key]

    def _run_detectra(self, image: Image.Image, threshold: float) -> ImageDetectionResult:
        t0 = time.perf_counter()
        session, provider = self._get_session("detectra_v3", self.detectra_path)
        input_name = session.get_inputs()[0].name
        tensor = preprocess_detectra(image)
        outputs = session.run(None, {input_name: tensor})
        logit = float(np.ravel(outputs[0])[0])
        ai_prob = _sigmoid(logit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        label, band, note = _classify_probability(ai_prob, threshold)

        return ImageDetectionResult(
            model_name="Detectra v3 (ViT-S/16 @384, fp16 ONNX)",
            model_source="https://huggingface.co/TensorFold/detectra-v1",
            architecture="Vision Transformer ViT-S/16 (21.8M params)",
            ai_probability=round(ai_prob, 4),
            real_probability=round(1.0 - ai_prob, 4),
            raw_score=round(logit, 4),
            threshold_used=threshold,
            screening_label=label,
            confidence_band=band,
            uncertainty_note=note,
            limitations=[
                "Automated AI detectors produce probabilistic scores, never definitive proof.",
                "Novel or unseen image generators, heavy social-media recompression, or aggressive cropping can degrade accuracy.",
                "Non-photographic images (artwork, memes, screenshots) can behave differently from camera photographs.",
            ],
            inference_time_ms=round(elapsed_ms, 1),
            execution_provider=provider,
            is_fallback=False,
            model_path=str(self.detectra_path),
        )

    def _run_pe_tiny(self, image: Image.Image, threshold: float) -> ImageDetectionResult:
        t0 = time.perf_counter()
        session, provider = self._get_session("pe_tiny", self.backup_path)
        input_name = session.get_inputs()[0].name
        tensor = preprocess_pe_tiny(image)
        outputs = session.run(None, {input_name: tensor})
        logits = np.ravel(outputs[0]).astype(np.float64)
        probs = _softmax(logits)
        # Index 0 = fake, Index 1 = real per Deckard618/imdet pe_tiny/config.json
        ai_prob = float(probs[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        label, band, note = _classify_probability(ai_prob, threshold)

        return ImageDetectionResult(
            model_name="PE-Core Tiny ONNX (Backup)",
            model_source="https://huggingface.co/Deckard618/imdet",
            architecture="Perception Encoder PE-Core T16 (6M params)",
            ai_probability=round(ai_prob, 4),
            real_probability=round(1.0 - ai_prob, 4),
            raw_score=round(float(logits[0] - logits[1]) if len(logits) >= 2 else ai_prob, 4),
            threshold_used=threshold,
            screening_label=label,
            confidence_band=band,
            uncertainty_note=note + " (Running lightweight PE-Tiny backup model.)",
            limitations=[
                "Running lightweight backup model (PE-Core Tiny); newer diffusion models may score lower than Detectra v3.",
                "Probabilistic screening only — never definitive proof of origin.",
                "Resizing to 256x256 may lose fine high-frequency artifacts in large images.",
            ],
            inference_time_ms=round(elapsed_ms, 1),
            execution_provider=provider,
            is_fallback=False,
            model_path=str(self.backup_path),
        )

    def _run_heuristic_fallback(self, image: Image.Image, error_detail: str) -> ImageDetectionResult:
        """Transparent non-neural fallback when ONNX model weights are unavailable."""
        t0 = time.perf_counter()
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Measure high-frequency residual smoothness & FFT radial decay
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        f_shift = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.log1p(np.abs(f_shift))
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        max_r = max(1.0, float(np.sqrt(cx**2 + cy**2)))
        outer_energy = float(np.mean(mag[dist > 0.6 * max_r]))
        inner_energy = float(np.mean(mag[(dist > 0.05 * max_r) & (dist <= 0.3 * max_r)]))
        freq_ratio = outer_energy / max(1e-5, inner_energy)

        # Conservative exploratory heuristic centered near uncertain region [0.35, 0.65]
        # Never emits extreme 0% or 100% certainty without neural weights.
        smooth_signal = 1.0 / (1.0 + np.exp((lap_var - 180.0) / 120.0))
        freq_signal = 1.0 / (1.0 + np.exp((freq_ratio - 0.72) / 0.12))
        heuristic_score = float(np.clip(0.30 + 0.35 * (0.5 * smooth_signal + 0.5 * freq_signal), 0.25, 0.70))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return ImageDetectionResult(
            model_name="Heuristic Signal Fallback (ONNX Weights Unavailable)",
            model_source="Local OpenCV / FFT spectral heuristic",
            architecture="Non-neural frequency & Laplacian residual estimator",
            ai_probability=round(heuristic_score, 4),
            real_probability=round(1.0 - heuristic_score, 4),
            raw_score=round(freq_ratio, 4),
            threshold_used=DEFAULT_AI_THRESHOLD,
            screening_label="Inconclusive (Heuristic Fallback Only)",
            confidence_band="Low reliability — neural weights missing",
            uncertainty_note=(
                "ONNX neural detection weights could not be loaded. This heuristic signal "
                "measures basic frequency roll-off and texture smoothness only and cannot reliably "
                "distinguish AI-generated images from real photos."
            ),
            limitations=[
                "CRITICAL: Neural detector weights (Detectra v3 / PE-Tiny) are not loaded.",
                "Heuristic spectral features are exploratory only and have high false-positive/false-negative rates.",
                "Place model.onnx in models/detectra_v3.onnx or models/pe_tiny.onnx for neural screening.",
            ],
            inference_time_ms=round(elapsed_ms, 1),
            execution_provider="NumPy/OpenCV CPU",
            is_fallback=True,
            model_path=None,
            error_detail=error_detail,
        )

    def predict(
        self,
        image: Image.Image,
        preferred_model: str = "auto",
        threshold: float = DEFAULT_AI_THRESHOLD,
    ) -> ImageDetectionResult:
        """Run AI image screening using preferred model, falling back gracefully on error."""
        errors: list[str] = []

        if preferred_model in ("auto", "detectra_v3"):
            if self.detectra_path.is_file():
                try:
                    return self._run_detectra(image, threshold)
                except Exception as exc:
                    errors.append(f"Detectra v3 error: {exc}")
            elif preferred_model == "detectra_v3":
                errors.append(f"Detectra v3 model not found at {self.detectra_path}")

        if preferred_model in ("auto", "pe_tiny"):
            if self.backup_path.is_file():
                try:
                    return self._run_pe_tiny(image, threshold)
                except Exception as exc:
                    errors.append(f"PE-Tiny error: {exc}")
            elif preferred_model == "pe_tiny":
                errors.append(f"PE-Tiny model not found at {self.backup_path}")

        if not errors:
            errors.append(
                f"No ONNX weights found at {self.detectra_path} or {self.backup_path}."
            )
        return self._run_heuristic_fallback(image, "; ".join(errors))


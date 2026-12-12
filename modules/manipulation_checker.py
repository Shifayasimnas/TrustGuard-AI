"""Image manipulation indicator analysis: EXIF metadata, ELA, and OpenCV forensic checks.

NOTE: These checks surface technical anomalies and editing traces. They are strictly
non-conclusive indicators and never prove an image was maliciously manipulated or authentic.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image

_AI_OR_EDIT_SOFTWARE_KEYWORDS = {
    "photoshop": "Adobe Photoshop",
    "lightroom": "Adobe Lightroom",
    "gimp": "GIMP",
    "canva": "Canva",
    "snapseed": "Snapseed",
    "picsart": "Picsart",
    "affinity": "Affinity Photo",
    "pixelmator": "Pixelmator",
    "paint.net": "Paint.NET",
    "midjourney": "Midjourney",
    "dall-e": "DALL-E",
    "stable diffusion": "Stable Diffusion",
    "automatic1111": "Stable Diffusion WebUI",
    "comfyui": "ComfyUI",
    "firefly": "Adobe Firefly",
    "c2pa": "C2PA Content Credentials",
}


@dataclass
class ManipulationAnalysisResult:
    """Structured output for independent image manipulation indicator screening."""

    exif_summary: dict[str, Any]
    format_checks: dict[str, Any]
    ela_metrics: dict[str, Any]
    opencv_metrics: dict[str, Any]
    anomalies: list[dict[str, str]]
    overall_indicator_level: str
    summary_note: str
    limitations: list[str]
    ela_image_rgb: np.ndarray | None = None
    noise_map_rgb: np.ndarray | None = None

    def to_report_dict(self) -> dict[str, Any]:
        """Return JSON-serializable report dictionary (excluding raw image arrays)."""
        data = asdict(self)
        data.pop("ela_image_rgb", None)
        data.pop("noise_map_rgb", None)
        return data


def _sanitize_exif_value(value: Any) -> str:
    if isinstance(value, bytes):
        if len(value) > 64:
            return f"<binary {len(value)} bytes>"
        try:
            return value.decode("utf-8", errors="replace").strip("\x00 ")
        except Exception:
            return repr(value)
    if isinstance(value, (tuple, list)):
        if len(value) > 8:
            return f"<{type(value).__name__} len={len(value)}>"
        return ", ".join(_sanitize_exif_value(v) for v in value)
    text = str(value).strip("\x00 ")
    return text[:200] + ("..." if len(text) > 200 else "")


def extract_exif_metadata(raw_bytes: bytes) -> dict[str, Any]:
    """Extract EXIF, PNG text chunks, and software clues from original image bytes."""
    exif_fields: dict[str, str] = {}
    gps_present = False
    text_chunks: dict[str, str] = {}
    software_clues: list[str] = []

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            info = dict(img.info)
            for k, v in info.items():
                if k in ("exif", "icc_profile"):
                    continue
                if isinstance(k, str):
                    val_str = _sanitize_exif_value(v)
                    if val_str:
                        text_chunks[k] = val_str

            raw_exif = img.getexif()
            if raw_exif:
                for tag_id, val in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
                    if tag_name == "GPSInfo":
                        gps_present = True
                        continue
                    exif_fields[str(tag_name)] = _sanitize_exif_value(val)

                # Extract ExifIFD sub-tags (DateTimeOriginal, LensModel, etc.)
                try:
                    exif_ifd = raw_exif.get_ifd(0x8769)
                    for tag_id, val in exif_ifd.items():
                        tag_name = ExifTags.TAGS.get(tag_id, f"ExifTag_{tag_id}")
                        exif_fields[str(tag_name)] = _sanitize_exif_value(val)
                except Exception:
                    pass
    except Exception as exc:
        return {
            "has_exif": False,
            "tag_count": 0,
            "camera_make": None,
            "camera_model": None,
            "datetime_original": None,
            "software": None,
            "gps_present": False,
            "software_clues": [],
            "fields": {},
            "metadata_chunks": {},
            "extraction_error": str(exc),
        }

    # Scan software / text chunks for editing or generator hints
    searchable = " ".join(
        list(exif_fields.values()) + list(text_chunks.keys()) + list(text_chunks.values())
    ).lower()
    for kw, label in _AI_OR_EDIT_SOFTWARE_KEYWORDS.items():
        if kw in searchable and label not in software_clues:
            software_clues.append(label)

    return {
        "has_exif": len(exif_fields) > 0,
        "tag_count": len(exif_fields),
        "camera_make": exif_fields.get("Make"),
        "camera_model": exif_fields.get("Model"),
        "datetime_original": exif_fields.get("DateTimeOriginal") or exif_fields.get("DateTime"),
        "software": exif_fields.get("Software") or text_chunks.get("Software"),
        "gps_present": gps_present,
        "software_clues": software_clues,
        "fields": exif_fields,
        "metadata_chunks": text_chunks,
        "extraction_error": None,
    }


def check_format_and_dimensions(image_info: dict[str, Any]) -> dict[str, Any]:
    """Evaluate file extension consistency, resolution, and aspect ratio."""
    filename = str(image_info.get("filename", ""))
    actual_fmt = str(image_info.get("format", "UNKNOWN")).upper()
    ext = Path(filename).suffix.lower().lstrip(".")
    ext_norm = "JPEG" if ext in ("jpg", "jpeg") else ("TIFF" if ext in ("tif", "tiff") else ext.upper())
    extension_mismatch = bool(ext_norm and actual_fmt != "UNKNOWN" and ext_norm != actual_fmt)

    w = int(image_info.get("width", 0))
    h = int(image_info.get("height", 0))
    min_dim = min(w, h)
    max_dim = max(w, h)

    return {
        "filename": filename,
        "detected_format": actual_fmt,
        "file_extension": ext or "none",
        "extension_mismatch": extension_mismatch,
        "dimensions": f"{w} x {h}",
        "width": w,
        "height": h,
        "megapixels": image_info.get("megapixels", 0.0),
        "aspect_ratio": image_info.get("aspect_ratio", 0.0),
        "low_resolution": min_dim < 256,
        "standard_square_ai_size": (w == h and w in (512, 768, 1024, 1536, 2048)),
        "color_mode": image_info.get("mode", "RGB"),
        "n_frames": image_info.get("n_frames", 1),
        "max_dimension": max_dim,
    }


def compute_error_level_analysis(image: Image.Image, quality: int = 90) -> tuple[np.ndarray, dict[str, Any]]:
    """Perform JPEG Error Level Analysis (ELA) and quantify spatial residual spread."""
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        recomp_rgb = recomp.convert("RGB")
        orig_arr = np.asarray(rgb, dtype=np.float32)
        recomp_arr = np.asarray(recomp_rgb, dtype=np.float32)

    diff = np.abs(orig_arr - recomp_arr)
    diff_gray = np.mean(diff, axis=2)

    mean_err = float(np.mean(diff_gray))
    std_err = float(np.std(diff_gray))
    p99_err = float(np.percentile(diff_gray, 99))
    max_err = float(np.max(diff_gray))

    # Measure block-level ELA heterogeneity (8x8 spatial grid)
    grid_means = _compute_grid_means(diff_gray, rows=8, cols=8)
    grid_std = float(np.std(grid_means))
    grid_cv = float(grid_std / max(1e-5, float(np.mean(grid_means))))
    high_residual_ratio = float(np.mean(diff_gray > max(12.0, mean_err + 2.5 * std_err)))

    # Amplify residual for clear human visual inspection
    scale = 255.0 / max(15.0, p99_err)
    ela_vis = np.clip(diff * scale, 0, 255).astype(np.uint8)

    metrics = {
        "recompression_quality": quality,
        "mean_error": round(mean_err, 3),
        "std_error": round(std_err, 3),
        "p99_error": round(p99_err, 3),
        "max_error": round(max_err, 3),
        "grid_heterogeneity_cv": round(grid_cv, 3),
        "high_residual_pixel_ratio": round(high_residual_ratio, 4),
    }
    return ela_vis, metrics


def _compute_grid_means(arr: np.ndarray, rows: int = 8, cols: int = 8) -> np.ndarray:
    h, w = arr.shape[:2]
    r_step = max(1, h // rows)
    c_step = max(1, w // cols)
    vals = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * r_step, (r + 1) * r_step if r < rows - 1 else h
            x0, x1 = c * c_step, (c + 1) * c_step if c < cols - 1 else w
            patch = arr[y0:y1, x0:x1]
            if patch.size > 0:
                vals.append(float(np.mean(patch)))
    return np.asarray(vals, dtype=np.float32)


def run_opencv_forensics(image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    """Run OpenCV spatial noise-floor, sharpness variance, and block-boundary checks."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. High-pass noise residual (original - Gaussian blurred)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    noise_residual = np.abs(gray - denoised)

    grid_noise = _compute_grid_means(noise_residual, rows=6, cols=6)
    noise_mean = float(np.mean(noise_residual))
    noise_grid_cv = float(np.std(grid_noise) / max(1e-5, float(np.mean(grid_noise))))

    # 2. Local sharpness / Laplacian variance across 6x6 blocks
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    grid_lap = _compute_grid_means(lap, rows=6, cols=6)
    lap_cv = float(np.std(grid_lap) / max(1e-5, float(np.mean(grid_lap))))

    # 3. 8x8 JPEG block boundary gradient ratio
    h, w = gray.shape
    block_boundary_ratio = 1.0
    if h >= 32 and w >= 32:
        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))
        bx_mask = (np.arange(w - 1) % 8) == 7
        by_mask = (np.arange(h - 1) % 8) == 7
        if np.any(bx_mask) and np.any(~bx_mask) and np.any(by_mask) and np.any(~by_mask):
            b_mean = 0.5 * (float(np.mean(dx[:, bx_mask])) + float(np.mean(dy[by_mask, :])))
            in_mean = 0.5 * (float(np.mean(dx[:, ~bx_mask])) + float(np.mean(dy[~by_mask, :])))
            block_boundary_ratio = b_mean / max(1e-5, in_mean)

    # 4. Saturation / clipping & dynamic range checks
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    high_sat_ratio = float(np.mean(hsv[:, :, 1] > 235))
    clipped_ratio = float(np.mean((rgb <= 2) | (rgb >= 253)))

    # Heatmap visualization for high-pass noise residual
    p99_noise = max(8.0, float(np.percentile(noise_residual, 99)))
    norm_noise = np.clip((noise_residual / p99_noise) * 255.0, 0, 255).astype(np.uint8)
    noise_bgr = cv2.applyColorMap(norm_noise, cv2.COLORMAP_INFERNO)
    noise_rgb = cv2.cvtColor(noise_bgr, cv2.COLOR_BGR2RGB)

    metrics = {
        "noise_residual_mean": round(noise_mean, 3),
        "noise_grid_cv": round(noise_grid_cv, 3),
        "laplacian_grid_cv": round(lap_cv, 3),
        "jpeg_block_boundary_ratio": round(block_boundary_ratio, 3),
        "high_saturation_ratio": round(high_sat_ratio, 4),
        "clipped_pixel_ratio": round(clipped_ratio, 4),
    }
    return noise_rgb, metrics


def analyze_manipulation(
    image: Image.Image,
    raw_bytes: bytes,
    image_info: dict[str, Any],
    ela_quality: int = 90,
) -> ManipulationAnalysisResult:
    """Run all non-destructive manipulation indicator checks independently of AI detection."""
    exif = extract_exif_metadata(raw_bytes)
    fmt_checks = check_format_and_dimensions(image_info)
    ela_rgb, ela_metrics = compute_error_level_analysis(image, quality=ela_quality)
    noise_rgb, cv_metrics = run_opencv_forensics(image)

    anomalies: list[dict[str, str]] = []
    elevated_points = 0

    if fmt_checks["extension_mismatch"]:
        anomalies.append(
            {
                "severity": "elevated",
                "category": "Format Integrity",
                "indicator": "File extension mismatches image header",
                "detail": (
                    f"Filename ends in '.{fmt_checks['file_extension']}', but binary header "
                    f"decodes as {fmt_checks['detected_format']}."
                ),
            }
        )
        elevated_points += 2

    if exif["software_clues"]:
        anomalies.append(
            {
                "severity": "elevated",
                "category": "Metadata Trace",
                "indicator": "Editing or generation software signature found",
                "detail": f"Detected software/tool markers: {', '.join(exif['software_clues'])}.",
            }
        )
        elevated_points += 2

    if not exif["has_exif"]:
        anomalies.append(
            {
                "severity": "notice",
                "category": "EXIF Metadata",
                "indicator": "No EXIF camera metadata present",
                "detail": (
                    "Camera make/model and capture timestamps are absent. Note: most messaging apps, "
                    "social media platforms, screenshots, and web exports strip EXIF automatically."
                ),
            }
        )
        elevated_points += 1

    if ela_metrics["grid_heterogeneity_cv"] >= 0.65:
        anomalies.append(
            {
                "severity": "elevated",
                "category": "Error Level Analysis",
                "indicator": "Elevated spatial variation in ELA compression residuals",
                "detail": (
                    f"Regional ELA coefficient of variation is {ela_metrics['grid_heterogeneity_cv']:.2f} "
                    "(>= 0.65), which can occur with localized edits, pasted overlays, or sharp text."
                ),
            }
        )
        elevated_points += 2
    elif ela_metrics["grid_heterogeneity_cv"] >= 0.42:
        anomalies.append(
            {
                "severity": "notice",
                "category": "Error Level Analysis",
                "indicator": "Moderate regional ELA contrast",
                "detail": (
                    f"Regional ELA CV is {ela_metrics['grid_heterogeneity_cv']:.2f}; "
                    "natural high-contrast edges or sky/texture boundaries can also produce this."
                ),
            }
        )
        elevated_points += 1

    if cv_metrics["noise_grid_cv"] >= 0.70:
        anomalies.append(
            {
                "severity": "notice",
                "category": "OpenCV Noise Forensics",
                "indicator": "Uneven spatial noise floor across image regions",
                "detail": (
                    f"Noise residual grid CV is {cv_metrics['noise_grid_cv']:.2f}; "
                    "differences between smooth background and textured regions or localized retouching can cause this."
                ),
            }
        )
        elevated_points += 1

    if cv_metrics["jpeg_block_boundary_ratio"] >= 1.35:
        anomalies.append(
            {
                "severity": "notice",
                "category": "Compression Grid",
                "indicator": "Strong 8x8 JPEG blocking artifacts",
                "detail": (
                    f"Block boundary ratio is {cv_metrics['jpeg_block_boundary_ratio']:.2f}, "
                    "suggesting heavy JPEG compression or multiple re-saves."
                ),
            }
        )

    if fmt_checks["low_resolution"]:
        anomalies.append(
            {
                "severity": "info",
                "category": "Resolution",
                "indicator": "Low image resolution (< 256 px shortest edge)",
                "detail": "Small thumbnails carry fewer forensic signals and lower ELA precision.",
            }
        )

    if not anomalies:
        anomalies.append(
            {
                "severity": "info",
                "category": "Baseline",
                "indicator": "No strong technical anomalies flagged",
                "detail": "Metadata, format headers, ELA variance, and noise uniformity are within typical bounds.",
            }
        )

    if elevated_points >= 4:
        level = "Elevated"
        summary = (
            "Multiple technical anomaly indicators were observed (e.g., software traces, format mismatch, "
            "or uneven compression residuals). Inspect the ELA map and metadata details before drawing conclusions."
        )
    elif elevated_points >= 2:
        level = "Moderate"
        summary = (
            "Some non-conclusive indicators were observed (such as missing EXIF or moderate regional ELA/noise variation). "
            "These commonly arise from normal social media re-saving or contrasty scenes."
        )
    else:
        level = "Low"
        summary = (
            "Few manipulation indicators were observed across EXIF, format checks, ELA, and OpenCV noise variance. "
            "This does not prove the image has never been edited."
        )

    return ManipulationAnalysisResult(
        exif_summary=exif,
        format_checks=fmt_checks,
        ela_metrics=ela_metrics,
        opencv_metrics=cv_metrics,
        anomalies=anomalies,
        overall_indicator_level=level,
        summary_note=summary,
        limitations=[
            "EXIF metadata is easily stripped by social networks or forged by software; missing EXIF is not proof of tampering.",
            "Error Level Analysis (ELA) highlights JPEG recompression differences, which naturally vary across edges, text, and high-contrast textures.",
            "OpenCV noise and Laplacian variance can reflect shallow depth-of-field, bokeh, or natural lighting rather than splicing.",
        ],
        ela_image_rgb=ela_rgb,
        noise_map_rgb=noise_rgb,
    )


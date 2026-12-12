"""Image loading, validation, and metadata utilities for TrustGuard AI."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
    ".gif",
}
MAX_IMAGE_BYTES = 40 * 1024 * 1024  # 40 MB safety cap


def compute_sha256(data: bytes) -> str:
    """Return the hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def load_image_from_bytes(
    raw_bytes: bytes,
    filename: str = "uploaded_image",
) -> tuple[Image.Image, dict[str, Any]]:
    """Validate and decode image bytes without mutating the original EXIF source bytes.

    Returns:
        Tuple of (normalized RGB PIL Image with EXIF orientation applied,
        dictionary of image properties + raw_bytes).
    Raises:
        ValueError: If the file is empty, oversized, or cannot be decoded as an image.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(f"Image size ({mb:.1f} MB) exceeds the 40 MB safety limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            original_format = opened.format or Path(filename).suffix.lstrip(".").upper() or "UNKNOWN"
            original_mode = opened.mode
            raw_width, raw_height = opened.size
            n_frames = getattr(opened, "n_frames", 1)
            raw_info = dict(opened.info)

            # Respect EXIF orientation for display and model inference, while keeping raw_bytes intact
            oriented = ImageOps.exif_transpose(opened)
            rgb_image = oriented.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Unable to decode '{filename}' as a supported image: {exc}") from exc

    info: dict[str, Any] = {
        "filename": filename,
        "format": original_format,
        "mode": original_mode,
        "width": rgb_image.width,
        "height": rgb_image.height,
        "raw_width": raw_width,
        "raw_height": raw_height,
        "megapixels": round((rgb_image.width * rgb_image.height) / 1_000_000, 2),
        "aspect_ratio": round(rgb_image.width / max(1, rgb_image.height), 3),
        "file_size_bytes": len(raw_bytes),
        "file_size_kb": round(len(raw_bytes) / 1024, 1),
        "sha256": compute_sha256(raw_bytes),
        "n_frames": n_frames,
        "has_icc_profile": "icc_profile" in raw_info,
        "has_exif_bytes": "exif" in raw_info,
    }
    return rgb_image, info


def load_image_from_path(path: str | Path) -> tuple[Image.Image, dict[str, Any], bytes]:
    """Load an image file from disk and return (RGB PIL Image, info dict, raw bytes)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Image file not found: {file_path}")
    raw_bytes = file_path.read_bytes()
    img, info = load_image_from_bytes(raw_bytes, filename=file_path.name)
    return img, info, raw_bytes


def read_uploaded_bytes(uploaded_file: BinaryIO) -> tuple[bytes, str]:
    """Read raw bytes and filename from a Streamlit UploadedFile or file-like object."""
    name = getattr(uploaded_file, "name", "uploaded_image")
    if hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
    else:
        uploaded_file.seek(0)
        data = uploaded_file.read()
    return bytes(data), str(name)


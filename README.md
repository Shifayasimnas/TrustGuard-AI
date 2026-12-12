# TrustGuard AI

**Tagline:** AI-powered image authenticity screening and information verification.

Built for **Hackday Dec 2026**, TrustGuard AI is a local-first, modular verification tool that independently evaluates:

1. **AI-Generated Image Screening** — Local ONNX Runtime inference using **Detectra v3** (ViT-S/16 @384) with **PE-Core Tiny** backup and a labeled heuristic fallback.
2. **Image Manipulation Indicators** — Independent EXIF metadata inspection, format/dimension checks, Error Level Analysis (ELA), and OpenCV spatial noise/edge forensics.
3. **Claim Verification & Evidence Retrieval** — Claim cleaning and extraction paired with an offline **PyMuPDF + Scikit-learn TF-IDF** knowledge base and optional **Google Fact Check Tools API** lookup.

> **Core Principle:** Automated screening produces probabilistic signals and retrieved evidence — it **never** proves an image is definitively fake or genuine. Image authenticity and claim accuracy remain strictly independent (a genuine photo can accompany a false claim, and an AI-generated image can accompany an accurate claim).

---

## Architecture & Project Structure

```text
TrustGuard-AI/
├── app.py                     # Multi-page Streamlit application (6 sections)
├── requirements.txt           # Pinned Python dependencies
├── .env.example               # Optional Google Fact Check Tools API configuration
├── .gitignore
├── README.md
├── modules/
│   ├── image_detector.py      # Detectra v3 ONNX, PE-Tiny ONNX backup, heuristic fallback
│   ├── manipulation_checker.py# EXIF, format checks, ELA, OpenCV forensics
│   ├── claim_extractor.py     # Caption cleaning, claim splitting, evidence stance logic
│   ├── offline_retriever.py   # PyMuPDF PDF/TXT chunking + TF-IDF cosine retrieval
│   ├── online_retriever.py    # Optional Google Fact Check Tools API client
│   └── report_generator.py    # Structured report builder + HTML & PDF (PyMuPDF) export
├── utils/
│   ├── image_utils.py         # Safe decoding, EXIF orientation, SHA-256 metadata
│   └── source_utils.py        # Text cleaning, citation formatting, deduplication
├── models/                    # Local ONNX weights (detectra_v3.onnx, pe_tiny.onnx)
├── knowledge_base/            # Local reference TXT/PDF documents
├── data/
├── assets/
└── tests/
    └── test_trustguard.py     # Automated end-to-end module tests
```

---

## Models & Preprocessing

- **Primary AI Detector:** [TensorFold/detectra-v1](https://huggingface.co/TensorFold/detectra-v1) (**Detectra v3**, ViT-S/16 @384, MIT license, `model.onnx` fp16).
  - Exact preprocessing: resize shortest edge to `440` px (bilinear) → center crop `384 × 384` → rescale `[0, 1]` → ImageNet normalize (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) → `sigmoid(logit)`.
  - Reference screening threshold: `0.65` with an explicit uncertain band (`0.35–0.65`).
- **Backup AI Detector:** [Deckard618/imdet](https://huggingface.co/Deckard618/imdet) (**PE-Core Tiny**, 6M params, `pe_tiny/model.onnx`).
  - Exact preprocessing: resize shorter side to `256` px (bilinear) → center crop `256 × 256` → rescale `[0, 1]` RGB → 2-class `softmax(logits)`.
- **Graceful Fallback:** If ONNX weights are absent, `AIImageDetector` activates a clearly labeled OpenCV/FFT spectral heuristic so the app never crashes or fabricates model predictions.
- **Streamlit Community Cloud:** The app downloads the public ONNX weights on its first startup because large model files are intentionally excluded from GitHub. The first boot can take a few minutes. If a download fails or outbound access is unavailable, the app stays available in labeled fallback mode.

---

## Quick Start

### 1. Install Dependencies

Python 3.11 or 3.12 is recommended.

```bash
python -m pip install -r requirements.txt
```

### 2. Optional Configuration

Copy `.env.example` to `.env` if you want to enable online fact-check lookups:

```bash
GOOGLE_FACT_CHECK_API_KEY=your_key_here
```

If omitted, TrustGuard AI operates **100% offline** using the local knowledge base.

For Streamlit Community Cloud, add the key in the app's **Settings → Secrets** using TOML:

```toml
GOOGLE_FACT_CHECK_API_KEY = "your_key_here"
```

Keep this key in Streamlit Secrets; never commit it to GitHub. If no key is configured, the optional online lookup remains in Offline Mode.

### 3. Download ONNX Weights (optional locally; automatic on Streamlit Cloud)

```python
from modules.image_detector import (
    download_model,
    DETECTRA_URL,
    DETECTRA_MODEL_PATH,
    DETECTRA_SHA256,
    PE_TINY_URL,
    PE_TINY_MODEL_PATH,
)

download_model(DETECTRA_URL, DETECTRA_MODEL_PATH, expected_sha256=DETECTRA_SHA256)
download_model(PE_TINY_URL, PE_TINY_MODEL_PATH)
```

### 4. Launch the Application

```bash
python -m streamlit run app.py
```

Run the command from the project directory (`TrustGuard-AI/`). The app resolves model and knowledge-base paths from its own files, so it also works when launched from another current directory.

### 5. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

## Hackathon Demo (2–3 minutes)

1. Start the app and open the local Streamlit URL. In the sidebar, confirm both ONNX models are **Ready**, the local knowledge base is loaded, and **Fact Check API** shows **Offline Mode** unless you intentionally configured and enabled online lookup.
2. On **Home Dashboard**, upload a JPG or PNG and enter a claim. Click **Run Full TrustGuard Screening**. The image AI score is a screening signal; the independent manipulation checks report technical indicators; claim status reflects retrieved evidence only.
3. To demonstrate claim citations, use the included `knowledge_base/media_verification_reference.txt` with a relevant claim about EXIF or C2PA. For an unrelated claim, expect **Insufficient evidence**. The app does not create evidence when the local documents or optional online service return no matching records.
4. Open **Final Trust Report** and download the HTML, PDF, and JSON reports. The report includes the image and model signals, manipulation indicators, claim status, rationale, citations, and limitations.

No API key or network access is required for the offline demo. If online lookup is enabled but cannot complete, the app shows **Offline Mode** and the API error; absent matching offline evidence, claim status remains **Insufficient evidence**.

---

## Limitations

- **AI Detection:** Neural detectors output probabilistic scores that can be affected by heavy social-media compression, aggressive cropping, unseen generative models, or non-photographic artwork.
- **Manipulation Analysis:** Social media platforms routinely strip EXIF metadata, and ELA/noise variance naturally highlights sharp edges, text, or shallow depth-of-field. These are screening indicators, not proof of tampering.
- **Claim Verification:** Offline TF-IDF retrieval relies on lexical and numerical overlap within user-supplied or preloaded documents; if no sufficient evidence exists, TrustGuard AI reports **Insufficient evidence** rather than inventing citations.
- The optional Google Fact Check Tools API requires the user's own key and network access. Its availability is not guaranteed; a lookup failure does not establish whether a claim is true or false.


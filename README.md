# VisionAI — Image & Text Recognition Pipeline

> **DecodeLabs Industrial Training Kit · Project 4 · Batch 2026**
> *Optional Mastery Phase — Model Implementation Track*

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)
![Tesseract](https://img.shields.io/badge/Tesseract-OCR-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Overview

VisionAI demonstrates the integration of pre-trained AI libraries into a professional, production-ready recognition pipeline. It bridges structured data engineering with **machine perception** — the ability to extract intelligence from raw visual input.

Two execution paths are available:

| Path | Task | Primary Library | Output |
|------|------|-----------------|--------|
| **1 — OCR** | Extract machine-readable text from images | `pytesseract` + OpenCV | Formatted text strings |
| **2 — Object Detection** | Identify & locate physical entities | MobileNet-SSD + `cv2.dnn` | Bounding boxes with labels |

---

## Architecture

```
vision_ai/
├── main.py                        # Entry point
├── requirements.txt
│
├── src/
│   ├── ui/
│   │   ├── display.py             # ANSI terminal UI (colours, tables, progress)
│   │   └── menu.py                # Interactive menu controller
│   │
│   ├── ocr/
│   │   ├── preprocessor.py        # Grayscale → Blur → Threshold → Deskew
│   │   └── pipeline.py            # pytesseract inference + confidence scoring
│   │
│   ├── detection/
│   │   ├── model_loader.py        # Auto-download & cache MobileNet-SSD weights
│   │   └── pipeline.py            # Blob → Forward Pass → NMS → Bounding Boxes
│   │
│   └── utils/
│       ├── dependency_check.py    # Startup environment validation
│       └── file_utils.py          # Path validation, sample listing, JSON logging
│
├── tests/
│   └── test_pipeline.py           # pytest unit & integration tests
│
├── models/                        # Downloaded model weights (auto-managed)
├── assets/sample_images/          # Place test images here
└── output/                        # Generated logs & annotated images
```

---

## Prerequisites

### 1. Python 3.10+

```bash
python --version   # must be ≥ 3.10
```

### 2. Tesseract OCR Engine (required for Path 1)

| Platform | Command |
|----------|---------|
| **Windows** | Download installer from [UB Mannheim](tesseract --version) |
| **macOS** | `brew install tesseract` |
| **Ubuntu / Debian** | `sudo apt install tesseract-ocr` |
| **Arch Linux** | `sudo pacman -S tesseract` |

Verify installation:

```bash
tesseract --version
```

### 3. Python Packages

```bash
pip install -r requirements.txt
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/vision-ai.git
cd vision-ai

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add a test image
cp /assets

# 5. Launch
python main.py
```

---

## Usage

The application presents an interactive terminal menu:

```
  [1]  OCR  —  Optical Character Recognition
  [2]  Object Detection
  [3]  About / Project Info
  [0]  Exit
```

### Path 1 — OCR

1. Select `[1]`
2. Enter image path (or select from listed samples)
3. Choose PSM (Page Segmentation Mode):

   | PSM | Best for |
   |-----|----------|
   | 3  | Varied layouts (default) |
   | 6  | Book pages, uniform text blocks |
   | 7  | Single-line text, number plates |
   | 11 | Invoices, sparse scattered text |

4. View extracted text and confidence score
5. Optionally save result as a JSON log

**Milestone requirement:** confidence score ≥ 80%

### Path 2 — Object Detection

1. Select `[2]`
2. Enter image path
3. Set confidence threshold (default 80%)
4. Optionally save annotated output image
5. View detected objects, confidence scores, and bounding box coordinates

**Milestone requirement:** at least one detection above threshold

---

## Image Pre-Processing Pipeline (OCR)

Raw visual data is pre-processed in three steps before OCR to maximise accuracy:

```
Input Image
    │
    ▼
Step 1: Grayscale Conversion
    Collapses 3D RGB matrix → 1D intensity matrix.
    Removes distracting colour data.
    │
    ▼
Step 2: Gaussian Blur  (kernel 3×3)
    Smooths micro-imperfections and artifact noise.
    │
    ▼
Step 3: Adaptive Thresholding  (Otsu's Method)
    Forces every pixel to binary (0 or 255).
    IF pixel_intensity >= threshold → 255 (White)
    IF pixel_intensity <  threshold →   0 (Black)
    │
    ▼
Step 4: Deskewing
    Calculates rotation angle via minAreaRect.
    Snaps tilted text back to horizontal baseline.
    │
    ▼
pytesseract OCR → text + confidence
```

---

## Object Detection Pipeline

```
Input Image
    │
    ▼
blobFromImage()
    Mean subtraction (127.5, 127.5, 127.5)
    Resize to 300×300 (network input dimensions)
    │
    ▼
MobileNet-SSD Forward Pass
    Depthwise separable convolutions
    Single Shot Detector — one pass, multiple scales
    │
    ▼
Raw Detections  (shape: 1, 1, N, 7)
    [_, class_id, confidence, x1, y1, x2, y2]
    │
    ▼
Confidence Filter  (≥ threshold)
    Drops low-confidence guesses
    │
    ▼
Coordinate De-normalisation
    pixel_x = normalised_x × image_width
    │
    ▼
Bounding Box Overlay + Label  →  output image
```

**Detectable classes (Pascal VOC 20):**
aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow,
dining table, dog, horse, motorbike, person, potted plant, sheep,
sofa, train, TV monitor

---

## Milestone Validation Checklist

The project passes four Gatekeeper validations:

- [x] **Library Integration** — error-free implementation of `pytesseract` and `cv2.dnn`
- [x] **Pre-Processing Integrity** — grayscale conversion and adaptive thresholding applied
- [x] **Accuracy Benchmarking** — minimum 80% validated confidence score on output
- [x] **Visual Confirmation** — legible OCR strings and/or accurate labelled bounding boxes

---

## Running Tests

```bash
# Run all tests with coverage
pytest tests/ -v --tb=short

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Manual Model Download (if auto-download fails)

For Object Detection, the MobileNet-SSD Caffe model is downloaded automatically. If it fails:

1. Download `MobileNetSSD_deploy.caffemodel` from [this mirror](https://github.com/djmv/MobilNet_SSD_opencv)
2. Download `MobileNetSSD_deploy.prototxt` from [chuanqi305/MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD)
3. Place both files in the `models/` directory
4. Re-run `python main.py`

---

## Output Files

All outputs are saved to the `output/` directory:

| File type | Naming convention | Contents |
|-----------|-------------------|----------|
| OCR log | `ocr_YYYYMMDD_HHMMSS.json` | Extracted text, confidence, metadata |
| Detection log | `detection_YYYYMMDD_HHMMSS.json` | Detections list, bounding boxes, timing |
| Annotated image | `<source>_annotated.jpg` | Image with drawn bounding boxes |

---

## Concepts Demonstrated

| Concept | Where |
|---------|-------|
| Transfer Learning | `model_loader.py` — leverages ImageNet pre-trained weights |
| Image as Matrix (H×W×C) | `preprocessor.py` — channel manipulation |
| Gaussian Blur & Otsu Thresholding | `preprocessor.py` |
| Deskewing with minAreaRect | `preprocessor.py` |
| 4D Blob Construction | `detection/pipeline.py` |
| Softmax Confidence Filtering | `detection/pipeline.py` |
| Bounding Box Coordinate Scaling | `detection/pipeline.py` |
| PSM Tuning for OCR | `ocr/pipeline.py` + menu |

---

## License

MIT License — see `LICENSE` for details.

---

*Built for DecodeLabs Industrial Training Kit · Project 4 · Batch 2026*

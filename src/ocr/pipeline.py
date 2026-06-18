"""
OCR Pipeline — orchestrates pre-processing + pytesseract inference.
"""

import time
import os

from src.ocr.preprocessor import OCRPreprocessor

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class OCRPipeline:
    """
    End-to-end OCR pipeline.

    Flow
    ----
    1. Validate input
    2. Pre-process image (grayscale, blur, threshold, deskew)
    3. Run pytesseract with chosen PSM
    4. Parse confidence scores from data dict
    5. Return structured result dict
    """

    def __init__(self):
        if not PYTESSERACT_AVAILABLE:
            raise ImportError(
                "pytesseract is not installed. "
                "Run: pip install pytesseract\n"
                "Also install Tesseract OCR engine from: "
                "https://github.com/UB-Mannheim/tesseract/wiki"
            )
        if not PIL_AVAILABLE:
            raise ImportError("Pillow is required. Run: pip install pillow")

        self.preprocessor = OCRPreprocessor()
        self._configure_tesseract()

    def _configure_tesseract(self) -> None:
        """Auto-detect Tesseract binary on common install paths."""
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",          # Windows
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            "/usr/bin/tesseract",                                       # Linux
            "/usr/local/bin/tesseract",                                 # macOS Homebrew
            "/opt/homebrew/bin/tesseract",                              # macOS Apple Silicon
        ]
        for path in candidates:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                return
        # If none found, rely on system PATH (may still work)

    def run(self, image_path: str, psm: int = 3) -> dict:
        """
        Execute the full OCR pipeline.

        Parameters
        ----------
        image_path : str   Path to the input image.
        psm        : int   Tesseract Page Segmentation Mode (3/6/7/11).

        Returns
        -------
        dict with keys:
            image_path, psm, text, confidence, char_count,
            word_count, preprocessing_steps, processing_time_ms
        """
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        t_start = time.perf_counter()

        # ── Pre-process ──────────────────────────────────────────────────────
        processed, steps = self.preprocessor.process(image_path)

        # ── Convert to PIL Image for pytesseract ─────────────────────────────
        pil_image = self._to_pil(processed)

        # ── OCR config ───────────────────────────────────────────────────────
        config = f"--oem 3 --psm {psm}"

        # ── Extract text ─────────────────────────────────────────────────────
        raw_text: str = pytesseract.image_to_string(pil_image, config=config)

        # ── Extract confidence data ───────────────────────────────────────────
        confidence = self._extract_confidence(pil_image, config)

        t_end = time.perf_counter()

        words = [w for w in raw_text.split() if w.strip()]

        return {
            "image_path":          image_path,
            "psm":                 psm,
            "text":                raw_text,
            "char_count":          len(raw_text.replace("\n", "").replace(" ", "")),
            "word_count":          len(words),
            "confidence":          confidence,
            "preprocessing_steps": steps,
            "processing_time_ms":  (t_end - t_start) * 1000,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_pil(self, processed) -> "Image.Image":
        """Convert OpenCV array or PIL Image to PIL RGB Image."""
        if PIL_AVAILABLE and isinstance(processed, Image.Image):
            return processed.convert("RGB")
        if CV2_AVAILABLE and isinstance(processed, np.ndarray):
            # OpenCV uses BGR; tesseract works fine with grayscale arrays too
            return Image.fromarray(processed)
        raise RuntimeError("Cannot convert processed image to PIL format.")

    def _extract_confidence(self, pil_image: "Image.Image", config: str) -> float:
        """
        Compute mean word-level confidence from pytesseract data output.
        Ignores words with confidence == -1 (layout artefacts).
        """
        try:
            data = pytesseract.image_to_data(
                pil_image,
                config=config,
                output_type=pytesseract.Output.DICT,
            )
            confs = [
                int(c) for c in data["conf"]
                if str(c).lstrip("-").isdigit() and int(c) >= 0
            ]
            return sum(confs) / len(confs) if confs else 0.0
        except Exception:
            return 0.0

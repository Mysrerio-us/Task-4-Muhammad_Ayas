"""
Image pre-processing for OCR accuracy.
Pipeline: Grayscale → Gaussian Blur → Adaptive Thresholding → Deskew
"""

import math
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class OCRPreprocessor:
    """
    Applies systematic pre-processing to raw images before OCR.

    Steps
    -----
    1. Grayscale conversion  — collapses 3D RGB → 1D intensity matrix
    2. Gaussian Blur         — removes micro-imperfections and artifact noise
    3. Adaptive Thresholding — forces binary black/white decision (Otsu's)
    4. Deskewing             — rotates tilted text to horizontal baseline
    """

    STEPS_APPLIED: list[str] = []

    def process(self, image_path: str) -> tuple:
        """
        Pre-process an image file and return (processed_array, steps_applied).

        Parameters
        ----------
        image_path : str
            Absolute path to the input image.

        Returns
        -------
        tuple[np.ndarray | PIL.Image, list[str]]
        """
        self.STEPS_APPLIED = []

        if CV2_AVAILABLE:
            return self._process_cv2(image_path)
        elif PIL_AVAILABLE:
            return self._process_pil(image_path)
        else:
            raise ImportError(
                "Neither opencv-python nor Pillow is installed. "
                "Run: pip install opencv-python pillow"
            )

    # ── OpenCV path (preferred) ───────────────────────────────────────────────

    def _process_cv2(self, image_path: str) -> tuple:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"OpenCV could not read image: {image_path}")

        # Step 1 — Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.STEPS_APPLIED.append("Grayscale Conversion")

        # Step 2 — Gaussian Blur (kernel 3×3, light blur to preserve detail)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        self.STEPS_APPLIED.append("Gaussian Blur")

        # Step 3 — Adaptive Threshold (Otsu binarisation)
        _, thresh = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        self.STEPS_APPLIED.append("Adaptive Thresholding (Otsu)")

        # Step 4 — Deskew
        deskewed = self._deskew(thresh)
        self.STEPS_APPLIED.append("Deskewing")

        return deskewed, list(self.STEPS_APPLIED)

    def _deskew(self, img: np.ndarray) -> np.ndarray:
        """Calculate skew angle and rotate image to horizontal baseline."""
        coords = np.column_stack(np.where(img > 0))
        if len(coords) < 5:
            return img

        angle = cv2.minAreaRect(coords)[-1]

        # minAreaRect returns angles in [-90, 0); convert to meaningful range
        if angle < -45:
            angle = 90 + angle
        else:
            angle = -angle  # flip sign convention

        # Only deskew if skew is significant (> 0.5°) to avoid artefacts
        if abs(angle) < 0.5:
            return img

        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated

    # ── Pillow fallback ───────────────────────────────────────────────────────

    def _process_pil(self, image_path: str) -> tuple:
        """Minimal pre-processing via Pillow when OpenCV is unavailable."""
        img = Image.open(image_path).convert("L")  # grayscale
        self.STEPS_APPLIED.append("Grayscale Conversion (PIL)")

        # Pillow-based binarisation (simple point threshold)
        img = img.point(lambda p: 255 if p > 128 else 0, "1")
        self.STEPS_APPLIED.append("Binary Thresholding (PIL)")

        return img, list(self.STEPS_APPLIED)

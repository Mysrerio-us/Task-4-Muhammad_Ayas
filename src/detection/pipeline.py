"""
Object Detection Pipeline — MobileNet-SSD via OpenCV DNN module.

Flow
----
1. Load / cache MobileNet-SSD model
2. Build 4D blob (blobFromImage)  — mean subtraction + 300×300 resize
3. Forward pass → raw detections
4. Filter by confidence threshold
5. Scale normalised coordinates → pixel bounding boxes
6. (Optional) draw annotated output image
7. Return structured result dict
"""

import os
import time

from src.detection.model_loader import ModelLoader

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# Input dimensions required by MobileNet-SSD
_NETWORK_SIZE = 300
# Mean BGR subtraction values (ImageNet statistics)
_MEAN_BGR = (127.5, 127.5, 127.5)
_SCALE_FACTOR = 0.007843          # 1/127.5


class DetectionPipeline:
    """End-to-end object detection via MobileNet-SSD + OpenCV DNN."""

    def __init__(self):
        if not CV2_AVAILABLE:
            raise ImportError(
                "opencv-python is required for object detection. "
                "Run: pip install opencv-python"
            )
        loader = ModelLoader()
        self.net, self.labels = loader.load()

    def run(
        self,
        image_path: str,
        confidence_threshold: float = 0.80,
        save_annotated: bool = True,
    ) -> dict:
        """
        Execute detection pipeline.

        Parameters
        ----------
        image_path            : str   Path to input image.
        confidence_threshold  : float Minimum confidence to report (0–1).
        save_annotated        : bool  Save bounding-box overlay to output/.

        Returns
        -------
        dict with keys:
            image_path, confidence_threshold, detections,
            model, processing_time_ms, annotated_path
        """
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        t_start = time.perf_counter()

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"OpenCV could not read image: {image_path}")

        (h, w) = image.shape[:2]

        # ── Step 1: Blob construction ─────────────────────────────────────────
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (_NETWORK_SIZE, _NETWORK_SIZE)),
            scalefactor=_SCALE_FACTOR,
            size=(_NETWORK_SIZE, _NETWORK_SIZE),
            mean=_MEAN_BGR,
        )

        # ── Step 2: Forward pass ──────────────────────────────────────────────
        self.net.setInput(blob)
        raw_detections = self.net.forward()

        # ── Step 3: Parse & filter ────────────────────────────────────────────
        detections = self._parse_detections(
            raw_detections, h, w, confidence_threshold
        )

        # ── Step 4: Annotate ──────────────────────────────────────────────────
        annotated_path = None
        if save_annotated and detections:
            annotated_path = self._draw_and_save(image, detections, image_path)

        t_end = time.perf_counter()

        return {
            "image_path":           image_path,
            "confidence_threshold": confidence_threshold,
            "detections":           detections,
            "model":                "MobileNet-SSD (Caffe)",
            "processing_time_ms":   (t_end - t_start) * 1000,
            "annotated_path":       annotated_path,
        }

    # ── Internals ─────────────────────────────────────────────────────────────

    def _parse_detections(
        self,
        raw: np.ndarray,
        img_h: int,
        img_w: int,
        threshold: float,
    ) -> list[dict]:
        """
        Convert raw network output to list of detection dicts.

        raw shape: (1, 1, N, 7)
        Each detection row: [_, class_id, confidence, x1, y1, x2, y2]
        Coordinates are normalised [0, 1].
        """
        results = []
        for i in range(raw.shape[2]):
            row = raw[0, 0, i]
            confidence = float(row[2])

            if confidence < threshold:
                continue

            class_id = int(row[1])
            if class_id >= len(self.labels):
                continue

            label = self.labels[class_id]
            if label == "background":
                continue

            # De-normalise to pixel coordinates
            x1 = max(0, int(row[3] * img_w))
            y1 = max(0, int(row[4] * img_h))
            x2 = min(img_w, int(row[5] * img_w))
            y2 = min(img_h, int(row[6] * img_h))

            results.append({
                "label":      label,
                "confidence": confidence,
                "class_id":   class_id,
                "bbox": {
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                },
            })

        # Sort by descending confidence
        results.sort(key=lambda d: d["confidence"], reverse=True)
        return results

    def _draw_and_save(
        self, image: np.ndarray, detections: list[dict], source_path: str
    ) -> str:
        """Draw bounding boxes and labels; save to output/ directory."""
        annotated = image.copy()

        for det in detections:
            bbox = det["bbox"]
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            label = det["label"]
            conf  = det["confidence"]

            # Bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 50), 2)

            # Label background
            text = f"{label}: {conf * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x, y - th - 8), (x + tw + 4, y), (0, 200, 50), -1)

            # Label text
            cv2.putText(
                annotated, text, (x + 2, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1,
            )

        # Build output path
        out_dir = os.path.join(os.path.dirname(source_path), "..", "output")
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(source_path))[0]
        out_path = os.path.abspath(
            os.path.join(out_dir, f"{base}_annotated.jpg")
        )
        cv2.imwrite(out_path, annotated)
        return out_path

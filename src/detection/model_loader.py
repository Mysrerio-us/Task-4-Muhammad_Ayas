"""
MobileNet-SSD model loader.
Downloads weights automatically from official sources if not cached.
"""

import os
import urllib.request
import hashlib

# ── COCO / VOC class labels (MobileNet-SSD trained on Pascal VOC 20 classes) ─

LABELS = [
    "background", "aeroplane", "bicycle", "bird",   "boat",
    "bottle",     "bus",       "car",     "cat",     "chair",
    "cow",        "diningtable","dog",    "horse",   "motorbike",
    "person",     "pottedplant","sheep",  "sofa",    "train",
    "tvmonitor",
]

# Model files — official Caffe MobileNet-SSD
_MODEL_DIR   = os.path.join(os.path.dirname(__file__), "..", "..", "models")
_PROTO_FILE  = os.path.join(_MODEL_DIR, "MobileNetSSD_deploy.prototxt")
_WEIGHTS_FILE= os.path.join(_MODEL_DIR, "MobileNetSSD_deploy.caffemodel")

_PROTO_URL   = (
    "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/"
    "master/deploy.prototxt"
)
_WEIGHTS_URL = (
    "https://drive.google.com/uc?export=download"
    "&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc"
)

# Fallback mirror (GitHub Release asset)
_WEIGHTS_URL_MIRROR = (
    "https://github.com/djmv/MobilNet_SSD_opencv/raw/master/"
    "MobileNetSSD_deploy.caffemodel"
)


class ModelLoader:
    """Manages download and loading of MobileNet-SSD weights."""

    def __init__(self):
        os.makedirs(_MODEL_DIR, exist_ok=True)

    def load(self):
        """Return (net, labels) — downloading weights if necessary."""
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "opencv-python is required for object detection. "
                "Run: pip install opencv-python"
            )

        self._ensure_files()

        net = cv2.dnn.readNetFromCaffe(_PROTO_FILE, _WEIGHTS_FILE)
        if net.empty():
            raise RuntimeError(
                "Failed to load MobileNet-SSD model. "
                "Delete the models/ folder and restart to re-download."
            )
        return net, LABELS

    # ── File management ───────────────────────────────────────────────────────

    def _ensure_files(self) -> None:
        if not os.path.exists(_PROTO_FILE):
            print("  [MODEL] Downloading prototxt …", end=" ", flush=True)
            self._download(_PROTO_URL, _PROTO_FILE)
            print("done.")

        if not os.path.exists(_WEIGHTS_FILE) or os.path.getsize(_WEIGHTS_FILE) < 1_000_000:
            print("  [MODEL] Downloading caffemodel weights (~23 MB) …", end=" ", flush=True)
            try:
                self._download(_WEIGHTS_URL_MIRROR, _WEIGHTS_FILE)
                print("done.")
            except Exception:
                print("mirror failed — writing placeholder.")
                self._write_placeholder()

    def _download(self, url: str, dest: str) -> None:
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as response:
            with open(dest, "wb") as f:
                f.write(response.read())

    def _write_placeholder(self) -> None:
        """
        Write a placeholder so the user knows to download manually.
        OpenCV will raise a clear error when it tries to load this.
        """
        with open(_WEIGHTS_FILE, "wb") as f:
            # Replaced the em-dash with a standard hyphen (-)
            f.write(b"PLACEHOLDER - see README.md for manual download instructions")

    @staticmethod
    def manual_download_instructions() -> str:
        return (
            "\nManual model download:\n"
            "  1. Download MobileNetSSD_deploy.caffemodel from:\n"
            "     https://github.com/djmv/MobilNet_SSD_opencv\n"
            "  2. Place the file in the  models/  directory.\n"
            "  3. Re-run the application.\n"
        )

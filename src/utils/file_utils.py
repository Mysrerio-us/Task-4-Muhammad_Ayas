"""
File utilities — path validation, sample listing, output logging.
"""

import os
import json
import datetime

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
_SAMPLES_DIR = os.path.abspath(os.path.join(_ROOT, "assets", "sample_images"))
_OUTPUT_DIR  = os.path.abspath(os.path.join(_ROOT, "output"))

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def validate_image_path(raw_path: str) -> str:
    """
    Resolve and validate an image path.

    Returns the absolute path if valid.
    Raises FileNotFoundError if the file doesn't exist or is unsupported.
    """
    path = os.path.abspath(os.path.expanduser(raw_path.strip()))

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File not found: {path}\n"
            "  Tip: drag-and-drop the file into the terminal to get its full path."
        )

    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise FileNotFoundError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    return path


def list_sample_images() -> list[str]:
    """Return list of absolute paths for images in assets/sample_images/."""
    if not os.path.isdir(_SAMPLES_DIR):
        return []
    files = []
    for fname in sorted(os.listdir(_SAMPLES_DIR)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            files.append(os.path.join(_SAMPLES_DIR, fname))
    return files


def save_output_log(result: dict, prefix: str = "result") -> str:
    """Serialise a result dict to a timestamped JSON log file."""
    os.makedirs(_OUTPUT_DIR, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{ts}.json"
    path = os.path.join(_OUTPUT_DIR, filename)

    # Make result JSON-serialisable (strip numpy types etc.)
    safe = _make_serialisable(result)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(safe, f, indent=2, ensure_ascii=False)

    return path


def _make_serialisable(obj):
    """Recursively convert non-JSON-serialisable types."""
    if isinstance(obj, dict):
        return {k: _make_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serialisable(i) for i in obj]
    if hasattr(obj, "item"):        # numpy scalar
        return obj.item()
    if isinstance(obj, float):
        return round(obj, 4)
    return obj

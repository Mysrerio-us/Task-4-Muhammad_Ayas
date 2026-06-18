"""
Dependency checker — verifies all required packages at startup.
"""

import importlib
import sys


# (package_name_to_import, display_name, required)
_DEPS = [
    ("pytesseract", "pytesseract",     True),
    ("PIL",         "Pillow",          True),
    ("cv2",         "opencv-python",   False),   # optional but recommended
    ("numpy",       "numpy",           False),
]


def check_dependencies() -> dict[str, tuple[bool, str]]:
    """
    Check all dependencies.

    Returns
    -------
    dict mapping display_name → (is_installed: bool, version_or_hint: str)
    """
    results = {}
    for import_name, display_name, required in _DEPS:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed")
            results[display_name] = (True, f"v{version}")
        except ImportError:
            hint = "REQUIRED — pip install " + _pip_name(import_name)
            if not required:
                hint = "optional  — pip install " + _pip_name(import_name)
            results[display_name] = (False, hint)

    # Check Tesseract binary separately
    results["Tesseract Engine"] = _check_tesseract_binary()

    return results


def _check_tesseract_binary() -> tuple[bool, str]:
    """Verify the Tesseract OCR binary is accessible."""
    try:
        import pytesseract
        version = pytesseract.get_tesseract_version()
        return (True, f"v{version}")
    except Exception:
        return (
            False,
            "NOT FOUND — install from https://github.com/UB-Mannheim/tesseract/wiki",
        )


def _pip_name(import_name: str) -> str:
    mapping = {
        "PIL": "pillow",
        "cv2": "opencv-python",
        "pytesseract": "pytesseract",
        "numpy": "numpy",
    }
    return mapping.get(import_name, import_name)

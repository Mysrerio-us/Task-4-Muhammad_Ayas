"""
Tests for OCR pre-processing module.
Run with:  python -m pytest tests/ -v
"""

import os
import sys
import pytest

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_image_path(tmp_path):
    """Create a minimal test image with white background and black text."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (300, 100), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((10, 30), "HELLO WORLD 123", fill=(0, 0, 0))
        path = str(tmp_path / "test.png")
        img.save(path)
        return path
    except ImportError:
        pytest.skip("Pillow not installed — skipping image fixture")


# ── Pre-processor tests ───────────────────────────────────────────────────────

class TestOCRPreprocessor:

    def test_import(self):
        from src.ocr.preprocessor import OCRPreprocessor
        p = OCRPreprocessor()
        assert p is not None

    def test_process_returns_tuple(self, sample_image_path):
        from src.ocr.preprocessor import OCRPreprocessor
        p = OCRPreprocessor()
        result, steps = p.process(sample_image_path)
        assert result is not None
        assert isinstance(steps, list)
        assert len(steps) > 0

    def test_preprocessing_steps_present(self, sample_image_path):
        from src.ocr.preprocessor import OCRPreprocessor
        _, steps = OCRPreprocessor().process(sample_image_path)
        assert any("Grayscale" in s for s in steps)

    def test_missing_file_raises(self):
        from src.ocr.preprocessor import OCRPreprocessor
        p = OCRPreprocessor()
        with pytest.raises((FileNotFoundError, Exception)):
            p.process("/nonexistent/path/image.jpg")


# ── File utilities tests ──────────────────────────────────────────────────────

class TestFileUtils:

    def test_validate_existing_image(self, sample_image_path):
        from src.utils.file_utils import validate_image_path
        result = validate_image_path(sample_image_path)
        assert os.path.isabs(result)
        assert os.path.exists(result)

    def test_validate_missing_file_raises(self):
        from src.utils.file_utils import validate_image_path
        with pytest.raises(FileNotFoundError):
            validate_image_path("/no/such/file.jpg")

    def test_validate_unsupported_extension(self, tmp_path):
        from src.utils.file_utils import validate_image_path
        p = tmp_path / "file.xyz"
        p.write_text("data")
        with pytest.raises(FileNotFoundError, match="Unsupported"):
            validate_image_path(str(p))

    def test_save_output_log(self, tmp_path, monkeypatch):
        from src.utils import file_utils
        monkeypatch.setattr(file_utils, "_OUTPUT_DIR", str(tmp_path))
        from src.utils.file_utils import save_output_log
        path = save_output_log({"text": "hello", "confidence": 92.5}, prefix="test")
        assert os.path.exists(path)
        import json
        with open(path) as f:
            data = json.load(f)
        assert data["text"] == "hello"


# ── Dependency checker tests ──────────────────────────────────────────────────

class TestDependencyCheck:

    def test_returns_dict(self):
        from src.utils.dependency_check import check_dependencies
        deps = check_dependencies()
        assert isinstance(deps, dict)
        assert len(deps) > 0

    def test_all_values_are_tuples(self):
        from src.utils.dependency_check import check_dependencies
        for name, value in check_dependencies().items():
            assert isinstance(value, tuple), f"{name} should map to a tuple"
            assert len(value) == 2


# ── OCR Pipeline integration test (skips if tesseract not installed) ──────────

class TestOCRPipeline:

    def test_pipeline_run(self, sample_image_path):
        pytest.importorskip("pytesseract")
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
        except Exception:
            pytest.skip("Tesseract binary not found")

        from src.ocr.pipeline import OCRPipeline
        pipeline = OCRPipeline()
        result = pipeline.run(sample_image_path, psm=6)

        assert "text" in result
        assert "confidence" in result
        assert "preprocessing_steps" in result
        assert isinstance(result["word_count"], int)

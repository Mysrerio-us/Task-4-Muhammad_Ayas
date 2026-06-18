"""
Main Menu — orchestrates Path 1 (OCR) and Path 2 (Object Detection).
"""

import os
import sys

from src.ui.display import (
    print_banner, section, success, error, warn, info,
    menu_item, prompt, confirm, divider, blank, label, result_table, progress_bar
)
from src.utils.dependency_check import check_dependencies
from src.utils.file_utils import validate_image_path, list_sample_images, save_output_log
from src.ocr.pipeline import OCRPipeline
from src.detection.pipeline import DetectionPipeline


class MainMenu:
    """Top-level application controller."""

    def __init__(self):
        self.ocr_pipeline = None
        self.detection_pipeline = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Start the application."""
        print_banner()
        self._check_environment()
        self._main_loop()

    def _check_environment(self) -> None:
        section("ENVIRONMENT CHECK")
        deps = check_dependencies()
        all_ok = True
        for name, (ok, version) in deps.items():
            status = "✔  OK" if ok else "✖  MISSING"
            color_fn = success if ok else error
            color_fn(f"{name:<25} {status}  {version}")
            if not ok:
                all_ok = False
        blank()
        if not all_ok:
            warn("Some dependencies are missing. Run:  pip install -r requirements.txt")
            warn("Object Detection additionally requires:  pip install opencv-python")
            blank()
        else:
            success("All dependencies satisfied — pipeline ready.")

    def _main_loop(self) -> None:
        """Interactive main loop."""
        while True:
            self._print_main_menu()
            choice = prompt("Select option")

            if choice == "1":
                self._run_ocr_flow()
            elif choice == "2":
                self._run_detection_flow()
            elif choice == "3":
                self._show_about()
            elif choice in ("0", "q", "exit", "quit"):
                self._exit()
            else:
                warn(f"Invalid option '{choice}'. Please try again.")

    # ── Menus ─────────────────────────────────────────────────────────────────

    def _print_main_menu(self) -> None:
        section("MAIN MENU  —  Choose Execution Path")
        menu_item(1, "OCR  —  Optical Character Recognition",
                  "Extract text from images using pytesseract")
        menu_item(2, "Object Detection",
                  "Identify & locate objects using MobileNet-SSD")
        menu_item(3, "About / Project Info")
        menu_item(0, "Exit")
        blank()

    # ── OCR Flow ──────────────────────────────────────────────────────────────

    def _run_ocr_flow(self) -> None:
        section("PATH 1  —  OPTICAL CHARACTER RECOGNITION")
        image_path = self._get_image_path()
        if not image_path:
            return

        # PSM selection
        blank()
        info("Select Page Segmentation Mode (PSM):")
        menu_item(3, "PSM 3", "Fully automatic (default for varied layouts)")
        menu_item(6, "PSM 6", "Single uniform block of text (book pages)")
        menu_item(7, "PSM 7", "Single text line (number plates / headers)")
        menu_item(11, "PSM 11", "Sparse scattered text (invoices)")
        psm_raw = prompt("PSM value [default: 3]")
        psm = int(psm_raw) if psm_raw.isdigit() and int(psm_raw) in (3, 6, 7, 11) else 3

        progress_bar("Running OCR pipeline", steps=15, delay=0.05)

        try:
            if self.ocr_pipeline is None:
                self.ocr_pipeline = OCRPipeline()

            result = self.ocr_pipeline.run(image_path, psm=psm)
            self._display_ocr_result(result)

            if confirm("Save result to output log?"):
                log_path = save_output_log(result, prefix="ocr")
                success(f"Log saved → {log_path}")

        except ImportError as exc:
            error(f"Dependency error: {exc}")
            warn("Install with:  pip install pytesseract pillow opencv-python")
        except FileNotFoundError as exc:
            error(str(exc))
        except RuntimeError as exc:
            error(str(exc))
        except Exception as exc:
            error(f"Unexpected error: {exc}")
            if confirm("Show traceback?"):
                import traceback
                traceback.print_exc()

    def _display_ocr_result(self, result: dict) -> None:
        rows = [
            ("Image",            os.path.basename(result["image_path"])),
            ("PSM Mode",         str(result["psm"])),
            ("Characters Found", str(result["char_count"])),
            ("Words Found",      str(result["word_count"])),
            ("Confidence",       f"{result['confidence']:.1f}%"),
            ("Pre-processing",   ", ".join(result["preprocessing_steps"])),
        ]
        result_table(rows, title="OCR RESULTS")

        blank()
        divider()
        print(f"  {' EXTRACTED TEXT ':─^68}")
        divider()
        text = result["text"].strip()
        if text:
            for line_text in text.splitlines():
                print(f"  {line_text}")
        else:
            warn("No text detected — try a different PSM or a clearer image.")
        divider()

        conf = result["confidence"]
        blank()
        if conf >= 80:
            success(f"Confidence {conf:.1f}% ≥ 80% threshold  ✔  MILESTONE PASSED")
        elif conf > 0:
            warn(f"Confidence {conf:.1f}% < 80% threshold  —  try pre-processing improvements")
        else:
            warn("Confidence unavailable for this image type.")

    # ── Detection Flow ────────────────────────────────────────────────────────

    def _run_detection_flow(self) -> None:
        section("PATH 2  —  OBJECT DETECTION  (MobileNet-SSD)")

        image_path = self._get_image_path()
        if not image_path:
            return

        conf_raw = prompt("Confidence threshold % [default: 80]")
        threshold = float(conf_raw) / 100 if conf_raw.isdigit() else 0.80
        threshold = max(0.1, min(threshold, 0.99))

        save_annotated = confirm("Save annotated output image?")

        progress_bar("Running detection pipeline", steps=20, delay=0.06)

        try:
            if self.detection_pipeline is None:
                self.detection_pipeline = DetectionPipeline()

            result = self.detection_pipeline.run(
                image_path,
                confidence_threshold=threshold,
                save_annotated=save_annotated,
            )
            self._display_detection_result(result)

            if confirm("Save result to output log?"):
                log_path = save_output_log(result, prefix="detection")
                success(f"Log saved → {log_path}")

        except ImportError as exc:
            error(f"Dependency error: {exc}")
            warn("Install with:  pip install opencv-python")
        except FileNotFoundError as exc:
            error(str(exc))
        except RuntimeError as exc:
            error(str(exc))
        except Exception as exc:
            error(f"Unexpected error: {exc}")
            if confirm("Show traceback?"):
                import traceback
                traceback.print_exc()

    def _display_detection_result(self, result: dict) -> None:
        detections = result.get("detections", [])
        rows = [
            ("Image",              os.path.basename(result["image_path"])),
            ("Threshold",          f"{result['confidence_threshold'] * 100:.0f}%"),
            ("Objects Detected",   str(len(detections))),
            ("Model",              result.get("model", "MobileNet-SSD")),
            ("Processing Time",    f"{result.get('processing_time_ms', 0):.1f} ms"),
        ]
        if result.get("annotated_path"):
            rows.append(("Annotated Image", result["annotated_path"]))

        result_table(rows, title="DETECTION RESULTS")

        if detections:
            blank()
            divider()
            print(f"  {' DETECTED OBJECTS ':─^68}")
            divider()
            print(f"  {'#':<4} {'Label':<20} {'Confidence':>12}  {'Bounding Box (X,Y,W,H)'}")
            divider("·")
            for i, det in enumerate(detections, 1):
                bbox = det.get("bbox", {})
                bbox_str = f"({bbox.get('x',0)}, {bbox.get('y',0)}, {bbox.get('w',0)}, {bbox.get('h',0)})"
                conf_str = f"{det['confidence'] * 100:.1f}%"
                print(f"  {i:<4} {det['label']:<20} {conf_str:>12}  {bbox_str}")
            divider()
        else:
            blank()
            warn("No objects detected above the confidence threshold.")
            info("Try lowering the threshold or use a clearer image.")

        blank()
        passed = len(detections) > 0 and all(d["confidence"] >= result["confidence_threshold"] for d in detections)
        if passed:
            success("Objects detected above threshold  ✔  MILESTONE PASSED")
        else:
            warn("No high-confidence detections — milestone not yet satisfied.")

    # ── Shared helpers ─────────────────────────────────────────────────────────

    def _get_image_path(self) -> str | None:
        """Prompt user for an image path with sample listing."""
        blank()
        samples = list_sample_images()
        if samples:
            info("Sample images available:")
            for i, s in enumerate(samples, 1):
                print(f"    [{i}] {s}")
            blank()

        raw = prompt("Enter image path (or sample number above)")

        # Allow numeric shortcut
        if raw.isdigit() and samples:
            idx = int(raw) - 1
            if 0 <= idx < len(samples):
                raw = samples[idx]
            else:
                error("Invalid sample index.")
                return None

        try:
            return validate_image_path(raw)
        except FileNotFoundError as exc:
            error(str(exc))
            return None

    # ── About ─────────────────────────────────────────────────────────────────

    def _show_about(self) -> None:
        section("ABOUT  —  VisionAI Project 4")
        label("Project",     "Image & Text Recognition (Basic)")
        label("Organisation","DecodeLabs Industrial Training Kit")
        label("Batch",       "2026")
        label("Track",       "Optional Mastery Phase")
        label("Path 1",      "OCR  via pytesseract + OpenCV pre-processing")
        label("Path 2",      "Object Detection  via MobileNet-SSD + OpenCV DNN")
        label("Validation",  "80% minimum confidence threshold required")
        label("Author",      "github.com/your-username")
        blank()

    def _exit(self) -> None:
        blank()
        print("  Goodbye, Architect.  > SESSION_TERMINATED")
        blank()
        sys.exit(0)

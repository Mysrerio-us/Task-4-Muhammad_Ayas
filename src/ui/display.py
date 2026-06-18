"""
Terminal UI helpers — colors, banners, progress, tables.
"""

import sys
import time
import os


# ── ANSI color codes ─────────────────────────────────────────────────────────

class Color:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"

    BLACK   = "\033[30m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"

    BG_BLACK  = "\033[40m"
    BG_BLUE   = "\033[44m"
    BG_CYAN   = "\033[46m"

    @staticmethod
    def supported() -> bool:
        """Check if the terminal supports ANSI colors."""
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def c(text: str, *codes: str) -> str:
    """Wrap text with ANSI codes (gracefully skipped if not supported)."""
    if not Color.supported():
        return text
    return "".join(codes) + str(text) + Color.RESET


# ── Layout constants ──────────────────────────────────────────────────────────

WIDTH = 72


def line(char: str = "─", width: int = WIDTH) -> str:
    return char * width


def divider(char: str = "─") -> None:
    print(c(line(char), Color.DIM, Color.CYAN))


def blank() -> None:
    print()


# ── Banner ────────────────────────────────────────────────────────────────────

BANNER = r"""
 ██╗   ██╗██╗███████╗██╗ ██████╗ ███╗   ██╗ █████╗ ██╗
 ██║   ██║██║██╔════╝██║██╔═══██╗████╗  ██║██╔══██╗██║
 ██║   ██║██║███████╗██║██║   ██║██╔██╗ ██║███████║██║
 ╚██╗ ██╔╝██║╚════██║██║██║   ██║██║╚██╗██║██╔══██║██║
  ╚████╔╝ ██║███████║██║╚██████╔╝██║ ╚████║██║  ██║██║
   ╚═══╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝
"""

SUBTITLE = "  Image & Text Recognition Pipeline  |  DecodeLabs Project 4  |  2026 Batch"


def print_banner() -> None:
    """Print the application banner."""
    blank()
    print(c(BANNER, Color.BOLD, Color.CYAN))
    print(c(SUBTITLE.center(WIDTH), Color.DIM, Color.WHITE))
    divider("═")
    blank()


# ── Section headers ───────────────────────────────────────────────────────────

def section(title: str) -> None:
    blank()
    divider("─")
    print(c(f"  ▶  {title}", Color.BOLD, Color.YELLOW))
    divider("─")


def success(msg: str) -> None:
    print(c(f"  ✔  {msg}", Color.GREEN, Color.BOLD))


def error(msg: str) -> None:
    print(c(f"  ✖  {msg}", Color.RED, Color.BOLD))


def warn(msg: str) -> None:
    print(c(f"  ⚠  {msg}", Color.YELLOW))


def info(msg: str) -> None:
    print(c(f"  ℹ  {msg}", Color.CYAN))


def label(key: str, value: str) -> None:
    print(f"  {c(key + ':', Color.DIM, Color.WHITE):<30} {c(value, Color.BOLD, Color.WHITE)}")


# ── Progress bar ──────────────────────────────────────────────────────────────

def progress_bar(label_text: str, steps: int = 20, delay: float = 0.04) -> None:
    """Render an animated progress bar."""
    bar_width = 40
    sys.stdout.write(f"\n  {c(label_text, Color.CYAN)}  [")
    sys.stdout.flush()
    for i in range(steps):
        filled = int(bar_width * (i + 1) / steps)
        bar = "█" * filled + "░" * (bar_width - filled)
        pct = int(100 * (i + 1) / steps)
        sys.stdout.write(f"\r  {c(label_text, Color.CYAN)}  [{c(bar, Color.GREEN)}] {c(str(pct) + '%', Color.BOLD, Color.WHITE)}")
        sys.stdout.flush()
        time.sleep(delay)
    print(c("  ✔  Done", Color.GREEN))


# ── Result table ──────────────────────────────────────────────────────────────

def result_table(rows: list[tuple[str, str]], title: str = "RESULTS") -> None:
    """Print a two-column key/value result table."""
    blank()
    print(c(f"  {'─' * 64}", Color.DIM))
    print(c(f"  {'  ' + title:^66}", Color.BOLD, Color.BG_BLUE, Color.WHITE))
    print(c(f"  {'─' * 64}", Color.DIM))
    for key, val in rows:
        key_fmt = c(f"  {key:<28}", Color.CYAN)
        val_fmt = c(str(val), Color.BOLD, Color.WHITE)
        print(f"{key_fmt}  {val_fmt}")
    print(c(f"  {'─' * 64}", Color.DIM))
    blank()


# ── Menu ──────────────────────────────────────────────────────────────────────

def menu_item(index: int | str, label_text: str, desc: str = "") -> None:
    idx = c(f"  [{index}]", Color.BOLD, Color.YELLOW)
    lbl = c(f" {label_text}", Color.BOLD, Color.WHITE)
    dsc = c(f"  —  {desc}", Color.DIM) if desc else ""
    print(f"{idx}{lbl}{dsc}")


def prompt(text: str) -> str:
    return input(c(f"\n  ➤  {text}: ", Color.BOLD, Color.GREEN)).strip()


def confirm(text: str) -> bool:
    ans = prompt(f"{text} [y/N]").lower()
    return ans in ("y", "yes")

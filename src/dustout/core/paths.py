"""Where bundled files live, both in the source tree and in a packaged app."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def bundle_dir() -> Path | None:
    """Folder of bundled files when running as a packaged app (PyInstaller), else ``None``."""
    folder = getattr(sys, "_MEIPASS", None)
    return Path(folder) if folder and getattr(sys, "frozen", False) else None


def bundled_library(name: str) -> list[Path]:
    """Candidate path of a native library inside a packaged app; empty in the source tree."""
    folder = bundle_dir()
    return [folder / "native" / name] if folder else []


__all__ = ["REPO_ROOT", "bundle_dir", "bundled_library"]

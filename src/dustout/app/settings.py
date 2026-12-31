"""Choices that are remembered between starts, in a small JSON file."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("dustout.app")


def load_settings(path: Path | None) -> dict[str, Any]:
    """The saved settings, or an empty dict if there are none or they can't be read."""
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_setting(path: Path | None, key: str, value: Any) -> None:
    """Change one setting and keep the others. Failing to save is not an error."""
    if path is None:
        return
    settings = load_settings(path) | {key: value}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2), "utf-8")
    except OSError as exc:
        log.warning("could not save settings: %s", exc)


__all__ = ["load_settings", "save_setting"]

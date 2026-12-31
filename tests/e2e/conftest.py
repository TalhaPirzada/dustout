"""Pytest configuration, custom markers, and deterministic fixtures for tests/e2e/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from .fixtures.audio_gen import (
    generate_fan_noise_wav,
    generate_keyboard_typing_wav,
    generate_mixed_meeting_wav,
    generate_snap_wav,
    generate_speech_wav,
)
from .fixtures.video_gen import generate_clean_room_plate, generate_person_sequence
from .harness import DustoutE2EHarness

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"

for _p in (_REPO_ROOT, _SRC_DIR):
    if _p.exists():
        _p_str = str(_p)
        if _p_str not in sys.path:
            sys.path.insert(0, _p_str)


def pytest_configure(config: pytest.Config) -> None:
    """Register Dustout E2E test markers."""
    markers = (
        "sanity: unconditional E2E fixture and harness self-tests",
        "tier1: Tier 1 isolated happy-path feature tests (F01-F19)",
        "tier2: Tier 2 boundary, corner, and negative tests (F01-F19)",
        "tier3: Tier 3 pairwise cross-feature combination tests",
        "tier4: Tier 4 real-world multi-second workload & visual rubric scenarios",
        "visual_rubric: exports 6-panel PNG contact strip for Agent-as-Judge inspection",
        "slow: longer-running workload or HD media scenarios",
    )
    for spec in markers:
        config.addinivalue_line("markers", spec)


@pytest.fixture
def e2e_harness() -> DustoutE2EHarness:
    """Provide opaque-box Dustout E2E harness instance."""
    return DustoutE2EHarness(repo_root=_REPO_ROOT)


@pytest.fixture
def rubric_artifacts_dir(tmp_path: Path) -> Path:
    """Directory for exported PNG contact strips (overridable via DUSTOUT_E2E_ARTIFACTS)."""
    override = os.environ.get("DUSTOUT_E2E_ARTIFACTS")
    out = Path(override) if override else (tmp_path / "e2e_strips")
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(scope="session")
def clean_room_plate_vga() -> np.ndarray:
    """Deterministic 640x480 textured empty-room plate."""
    return generate_clean_room_plate(width=640, height=480, seed=42)


@pytest.fixture(scope="session")
def person_sequence_vga() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Deterministic 90-frame 640x480 swaying person sequence + GT masks."""
    return generate_person_sequence(
        width=640,
        height=480,
        num_frames=90,
        fps=30,
        seed=42,
        motion_mode="sway",
    )


@pytest.fixture
def snap_wav_path(tmp_path: Path) -> Path:
    return generate_snap_wav(tmp_path / "snap.wav", snap_times_s=(0.5,), seed=42)


@pytest.fixture
def typing_wav_path(tmp_path: Path) -> Path:
    return generate_keyboard_typing_wav(tmp_path / "typing.wav", seed=42)


@pytest.fixture
def fan_wav_path(tmp_path: Path) -> Path:
    return generate_fan_noise_wav(tmp_path / "fan.wav", seed=42)


@pytest.fixture
def speech_wav_path(tmp_path: Path) -> Path:
    return generate_speech_wav(tmp_path / "speech.wav", seed=42)


@pytest.fixture
def mixed_meeting_wav_path(tmp_path: Path) -> Path:
    return generate_mixed_meeting_wav(
        tmp_path / "mixed_meeting.wav",
        duration_s=5.0,
        snap_times_s=(1.5, 3.8),
        seed=42,
    )

"""Cross-platform ONNX Runtime foreground person segmenter with lazy import."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import cv2
import numpy as np

from dustout.core.paths import REPO_ROOT, bundle_dir
from dustout.core.types import MaskResult, QualityTier
from dustout.segmentation.base import (
    SegmenterBackend,
    SegmenterUnavailableError,
    validate_clean_plate_rgb,
    validate_frame_rgb,
    validate_quality_tier,
    validate_timestamp_ns,
)
from dustout.segmentation.conditioning import (
    compute_edge_distance,
    compute_mask_centroid,
)


def find_person_model() -> Path | None:
    """The person-detection model to use: ``DUSTOUT_PERSON_MODEL``, or the installed one.

    ``scripts/get_person_model.py`` installs it as ``models/person.onnx``.
    """
    env_path = os.environ.get("DUSTOUT_PERSON_MODEL")
    candidates = [Path(env_path)] if env_path else []
    candidates.append((bundle_dir() or REPO_ROOT) / "models" / "person.onnx")
    return next((c for c in candidates if c.is_file()), None)


MODEL_INPUT = (256, 256)
"""Picture size (height, width) for models that don't fix one themselves."""


def select_execution_providers(
    available_providers: Sequence[str] | None = None,
    *,
    platform: str | None = None,
) -> list[str]:
    """Select preferred ONNX Runtime execution providers for the target OS."""
    plat = platform if platform is not None else sys.platform
    if plat == "darwin":
        preferred = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif plat == "win32":
        preferred = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        preferred = ["CPUExecutionProvider"]

    if available_providers is None:
        return preferred

    avail_set = set(available_providers)
    selected = [p for p in preferred if p in avail_set]
    if selected:
        return selected
    if "CPUExecutionProvider" in avail_set:
        return ["CPUExecutionProvider"]
    return list(available_providers)


def _tier_scale(tier: QualityTier) -> float:
    if tier is QualityTier.HIGH:
        return 1.0
    if tier is QualityTier.MEDIUM:
        return 0.5
    return 0.25


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def _softmax_two_class(raw: np.ndarray, *, axis: int) -> np.ndarray:
    if axis == 0:
        nan_mask = np.isnan(raw[0]) | np.isnan(raw[1])
    else:
        nan_mask = np.isnan(raw[:, :, 0]) | np.isnan(raw[:, :, 1])
    safe_raw = np.nan_to_num(raw, nan=0.0, posinf=40.0, neginf=-40.0)
    shifted = safe_raw - np.max(safe_raw, axis=axis, keepdims=True)
    ex = np.exp(np.clip(shifted, -80.0, 0.0))
    denom = np.sum(ex, axis=axis)
    if axis == 0:
        prob = (ex[1] / np.maximum(denom, 1e-12)).astype(np.float32)
    else:
        prob = (ex[:, :, 1] / np.maximum(denom, 1e-12)).astype(np.float32)
    if np.any(nan_mask):
        prob = prob.copy()
        prob[nan_mask] = 0.0
    return prob


def _extract_prob_2d(
    raw: np.ndarray,
    *,
    layout: str,
    target_hw: tuple[int, int],
    input_hw: tuple[int, int],
) -> np.ndarray:
    if raw.ndim == 4 and raw.shape[0] == 1:
        raw = raw[0]

    if raw.ndim == 2:
        prob_2d = raw
    elif raw.ndim == 3:
        shape_3d = raw.shape
        c_first_spatial = (shape_3d[1], shape_3d[2])
        c_last_spatial = (shape_3d[0], shape_3d[1])
        matches_first = c_first_spatial in (target_hw, input_hw)
        matches_last = c_last_spatial in (target_hw, input_hw)

        prefer_last = (
            (matches_last and not matches_first)
            or (layout == "nhwc" and not (matches_first and not matches_last))
        )

        if prefer_last:
            if shape_3d[-1] == 1:
                prob_2d = raw[:, :, 0]
            elif shape_3d[-1] == 2:
                return _softmax_two_class(raw, axis=-1)
            elif shape_3d[0] == 1:
                prob_2d = raw[0]
            elif shape_3d[0] == 2:
                return _softmax_two_class(raw, axis=0)
            else:
                raise SegmenterUnavailableError(
                    f"Unsupported ONNX 3D output shape {raw.shape}"
                )
        else:
            if shape_3d[0] == 1:
                prob_2d = raw[0]
            elif shape_3d[0] == 2:
                return _softmax_two_class(raw, axis=0)
            elif shape_3d[-1] == 1:
                prob_2d = raw[:, :, 0]
            elif shape_3d[-1] == 2:
                return _softmax_two_class(raw, axis=-1)
            else:
                raise SegmenterUnavailableError(
                    f"Unsupported ONNX 3D output shape {raw.shape}"
                )
    else:
        raise SegmenterUnavailableError(f"Unsupported ONNX output rank {raw.ndim}")

    finite_mask = np.isfinite(prob_2d)
    if np.all(finite_mask):
        if float(prob_2d.min()) < 0.0 or float(prob_2d.max()) > 1.0:
            prob_2d = _sigmoid(prob_2d)
        return prob_2d

    if not np.any(finite_mask):
        return np.nan_to_num(prob_2d, nan=0.0, posinf=1.0, neginf=0.0)

    finite_vals = prob_2d[finite_mask]
    if float(finite_vals.min()) < 0.0 or float(finite_vals.max()) > 1.0:
        nan_mask = np.isnan(prob_2d)
        prob_2d = _sigmoid(np.nan_to_num(prob_2d, nan=-40.0, posinf=40.0, neginf=-40.0))
        if np.any(nan_mask):
            prob_2d = prob_2d.copy()
            prob_2d[nan_mask] = 0.0
        return prob_2d

    return np.nan_to_num(prob_2d, nan=0.0, posinf=1.0, neginf=0.0)


class OnnxPersonSegmenter:
    """Optional cross-platform ONNX Runtime person segmentation backend."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
        input_size: tuple[int, int] | None = None,
        layout: Literal["auto", "nchw", "nhwc"] = "auto",
        ort_module: Any | None = None,
        session_factory: Callable[..., Any] | None = None,
        session: Any | None = None,
        platform: str | None = None,
    ) -> None:
        if layout not in ("auto", "nchw", "nhwc"):
            raise ValueError(f"layout must be 'auto', 'nchw', or 'nhwc', got {layout!r}")
        if input_size is not None:
            if len(input_size) != 2 or input_size[0] <= 0 or input_size[1] <= 0:
                raise ValueError(f"input_size must be positive (height, width), got {input_size!r}")

        self._model_path = Path(model_path) if model_path is not None else None
        self._explicit_providers = list(providers) if providers is not None else None
        self._input_size = input_size
        self._layout = layout
        self._ort_module = ort_module
        self._session_factory = session_factory
        self._session = session
        self._platform = platform if platform is not None else sys.platform
        self._selected_providers: list[str] = []
        self._init_attempted = session is not None
        self._last_error: str | None = None

    @property
    def backend_name(self) -> str:
        return SegmenterBackend.ONNX.value

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def active_providers(self) -> list[str]:
        return list(self._selected_providers)

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if self._init_attempted:
            return False
        self._init_attempted = True

        if self._session_factory is not None:
            chosen = self._explicit_providers or select_execution_providers(
                platform=self._platform
            )
            self._selected_providers = list(chosen)
            try:
                model_arg = str(self._model_path) if self._model_path is not None else ""
                self._session = self._session_factory(model_arg, providers=self._selected_providers)
                self._last_error = None
                return self._session is not None
            except Exception as exc:
                self._last_error = f"ONNX session_factory failed: {exc}"
                self._session = None
                return False

        if self._model_path is None:
            self._last_error = "No ONNX model_path provided"
            return False

        if self._ort_module is None and not self._model_path.is_file():
            self._last_error = f"ONNX model file not found: {self._model_path}"
            return False

        ort = self._ort_module
        if ort is None:
            try:
                ort = importlib.import_module("onnxruntime")
            except ImportError as exc:
                self._last_error = f"onnxruntime is not installed: {exc}"
                return False

        try:
            avail = ort.get_available_providers() if hasattr(ort, "get_available_providers") else None
            chosen = (
                self._explicit_providers
                if self._explicit_providers is not None
                else select_execution_providers(avail, platform=self._platform)
            )
            self._selected_providers = list(chosen)
            self._session = ort.InferenceSession(
                str(self._model_path), providers=self._selected_providers
            )
            self._last_error = None
            return True
        except Exception as exc:
            self._last_error = f"Failed to initialize ONNX InferenceSession: {exc}"
            self._session = None
            return False

    def is_available(self) -> bool:
        """Return True iff ONNX Runtime and a valid session/model are ready."""
        return self._ensure_session()

    def _resolve_input_spec(
        self, frame_h: int, frame_w: int, tier: QualityTier
    ) -> tuple[str, str, int, int]:
        assert self._session is not None
        input_name = "input"
        shape: Sequence[Any] = ()
        if hasattr(self._session, "get_inputs"):
            inputs = self._session.get_inputs()
            if inputs:
                input_name = str(inputs[0].name)
                shape = getattr(inputs[0], "shape", ()) or ()

        resolved_layout = self._layout
        if resolved_layout == "auto":
            if len(shape) == 4 and shape[1] == 3:
                resolved_layout = "nchw"
            elif len(shape) == 4 and shape[3] == 3:
                resolved_layout = "nhwc"
            else:
                resolved_layout = "nchw"

        fixed_h: int | None = None
        fixed_w: int | None = None
        if len(shape) == 4:
            h_idx, w_idx = (2, 3) if resolved_layout == "nchw" else (1, 2)
            if isinstance(shape[h_idx], int) and shape[h_idx] > 0:
                fixed_h = int(shape[h_idx])
            if isinstance(shape[w_idx], int) and shape[w_idx] > 0:
                fixed_w = int(shape[w_idx])

        if fixed_h is not None and fixed_w is not None:
            return input_name, resolved_layout, fixed_h, fixed_w
        if self._input_size is not None:
            return input_name, resolved_layout, self._input_size[0], self._input_size[1]

        scale = _tier_scale(tier)
        in_h = max(32, int(round(frame_h * scale)))
        in_w = max(32, int(round(frame_w * scale)))
        return input_name, resolved_layout, in_h, in_w

    def segment(
        self,
        frame_rgb: np.ndarray,
        clean_plate_rgb: np.ndarray | None,
        quality_tier: QualityTier = QualityTier.HIGH,
        timestamp_ns: int = 0,
    ) -> MaskResult:
        """Run ONNX person segmentation on ``frame_rgb``."""
        frame = validate_frame_rgb(frame_rgb)
        validate_clean_plate_rgb(clean_plate_rgb, frame.shape)
        tier = validate_quality_tier(quality_tier)
        ts = validate_timestamp_ns(timestamp_ns)

        if not self._ensure_session() or self._session is None:
            raise SegmenterUnavailableError(
                self._last_error or "OnnxPersonSegmenter is unavailable"
            )

        h, w = frame.shape[:2]
        input_name, layout, in_h, in_w = self._resolve_input_spec(h, w, tier)

        resized = (
            frame
            if (in_h == h and in_w == w)
            else cv2.resize(frame, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        )
        tensor = resized.astype(np.float32) * np.float32(1.0 / 255.0)
        if layout == "nchw":
            tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        else:
            tensor = tensor[None, ...]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)

        try:
            outputs = self._session.run(None, {input_name: tensor})
        except Exception as exc:
            self._last_error = f"ONNX inference failed: {exc}"
            raise SegmenterUnavailableError(self._last_error) from exc

        if not outputs:
            raise SegmenterUnavailableError("ONNX session returned empty outputs")

        raw = np.asarray(outputs[0], dtype=np.float32)
        prob_2d = _extract_prob_2d(
            raw,
            layout=layout,
            target_hw=(h, w),
            input_hw=(in_h, in_w),
        )

        if prob_2d.shape != (h, w):
            prob_2d = cv2.resize(prob_2d, (w, h), interpolation=cv2.INTER_LINEAR)
            prob_2d = np.nan_to_num(prob_2d, nan=0.0, posinf=1.0, neginf=0.0)

        soft_mask = np.ascontiguousarray(np.clip(prob_2d, 0.0, 1.0), dtype=np.float32)
        binary_mask = np.ascontiguousarray((soft_mask >= 0.5).astype(np.uint8))
        edge_distance = compute_edge_distance(binary_mask, quality_tier=tier)
        centroid_xy = compute_mask_centroid(binary_mask)

        return MaskResult(
            soft_mask=soft_mask,
            binary_mask=binary_mask,
            edge_distance=edge_distance,
            centroid_xy=centroid_xy,
            backend=self.backend_name,
            timestamp_ns=ts,
        )


__all__ = ["OnnxPersonSegmenter", "MODEL_INPUT", "find_person_model", "select_execution_providers"]

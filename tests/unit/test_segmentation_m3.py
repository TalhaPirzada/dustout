"""Unit and performance tests for Dustout — Milestone M3 segmentation."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dustout.core.rng import SeededRNG
from dustout.core.types import MaskResult as CoreMaskResult, QualityTier
from dustout.segmentation import (
    BackgroundRefSegmenter,
    ForegroundSegmenter,
    MacVisionSegmenter,
    MaskResult,
    OnnxPersonSegmenter,
    SegmenterBackend,
    SegmenterRouter,
    SegmenterUnavailableError,
    TemporalMaskStabilizer,
    compute_edge_distance,
    compute_mask_centroid,
    generate_coherent_noise,
    select_execution_providers,
)
from dustout.segmentation.base import (
    validate_clean_plate_rgb,
    validate_frame_rgb,
    validate_quality_tier,
    validate_timestamp_ns,
)
from tests.e2e.fixtures.video_gen import generate_person_sequence


def _iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return float(inter / union) if union > 0 else 1.0


def _assert_valid_mask_result(
    res: MaskResult,
    height: int,
    width: int,
    *,
    expected_backend: str | None = None,
) -> None:
    assert isinstance(res, CoreMaskResult)
    assert res.soft_mask.shape == (height, width)
    assert res.binary_mask.shape == (height, width)
    assert res.edge_distance.shape == (height, width)

    assert res.soft_mask.dtype == np.float32
    assert res.binary_mask.dtype == np.uint8
    assert res.edge_distance.dtype == np.float32

    assert res.soft_mask.flags.c_contiguous
    assert res.binary_mask.flags.c_contiguous
    assert res.edge_distance.flags.c_contiguous

    assert float(res.soft_mask.min()) >= 0.0
    assert float(res.soft_mask.max()) <= 1.0
    assert set(np.unique(res.binary_mask).tolist()).issubset({0, 1})
    assert float(res.edge_distance.min()) >= 0.0
    assert float(res.edge_distance.max()) <= 1.0

    cx, cy = res.centroid_xy
    assert math.isfinite(cx) and math.isfinite(cy)
    assert 0.0 <= cx <= float(width)
    assert 0.0 <= cy <= float(height)

    if expected_backend is not None:
        assert res.backend == expected_backend


# ---------------------------------------------------------------------------
# 1. Protocol, Re-exports, and Input Validation
# ---------------------------------------------------------------------------


def test_protocol_and_validation_helpers() -> None:
    assert MaskResult is CoreMaskResult
    assert isinstance(BackgroundRefSegmenter(), ForegroundSegmenter)
    assert isinstance(MacVisionSegmenter(), ForegroundSegmenter)
    assert isinstance(OnnxPersonSegmenter(), ForegroundSegmenter)
    assert isinstance(SegmenterRouter(), ForegroundSegmenter)

    err = SegmenterUnavailableError("sandbox failure", native_code=-6662)
    assert err.native_code == -6662

    valid_frame = np.zeros((32, 48, 3), dtype=np.uint8)
    assert validate_frame_rgb(valid_frame) is valid_frame
    assert validate_clean_plate_rgb(None, valid_frame.shape) is None
    assert validate_clean_plate_rgb(valid_frame, valid_frame.shape) is valid_frame

    with pytest.raises(TypeError):
        validate_frame_rgb([[0, 0, 0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_frame_rgb(np.zeros((32, 48, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_frame_rgb(np.zeros((32, 48, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        validate_clean_plate_rgb(np.zeros((16, 48, 3), dtype=np.uint8), valid_frame.shape)

    assert validate_quality_tier("medium") is QualityTier.MEDIUM
    with pytest.raises(TypeError):
        validate_quality_tier(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_quality_tier("ultra")

    assert validate_timestamp_ns(123) == 123
    with pytest.raises(TypeError):
        validate_timestamp_ns(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_timestamp_ns(-5)


# ---------------------------------------------------------------------------
# 2. Edge Conditioning: compute_edge_distance, centroid, noise, EMA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tier",
    [QualityTier.HIGH, QualityTier.MEDIUM, QualityTier.LOW, QualityTier.CPU_FALLBACK],
)
def test_compute_edge_distance_boundary_zero_and_monotonic_interior(tier: QualityTier) -> None:
    h, w = 96, 128
    yy, xx = np.ogrid[:h, :w]
    cy, cx, radius = 48.0, 64.0, 28.0
    dist_from_center = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    circle = (dist_from_center <= radius).astype(np.uint8)

    edge_dist = compute_edge_distance(circle, quality_tier=tier)
    assert edge_dist.shape == (h, w)
    assert edge_dist.dtype == np.float32
    assert edge_dist.flags.c_contiguous

    # Strictly 0.0 outside the mask
    assert float(edge_dist[circle == 0].max()) == 0.0

    # Strictly 0.0 on EVERY 8-connected boundary pixel
    eroded = cv2.erode(circle, np.ones((3, 3), dtype=np.uint8), iterations=1)
    boundary_8 = (circle > 0) & (eroded == 0)
    assert np.any(boundary_8)
    assert float(edge_dist[boundary_8].max()) == 0.0

    # Deep center reaches 1.0 and increases monotonically from boundary toward center
    assert float(edge_dist[int(cy), int(cx)]) == pytest.approx(1.0, abs=1e-4)
    profile = [float(edge_dist[int(cy), int(cx) + offset]) for offset in range(int(radius), -1, -4)]
    assert profile[0] == 0.0
    assert profile[-1] == pytest.approx(1.0, abs=1e-4)
    for earlier, later in zip(profile, profile[1:]):
        assert later >= earlier - 1e-5


def test_compute_edge_distance_empty_and_thin_masks() -> None:
    empty = np.zeros((40, 60), dtype=np.uint8)
    res_empty = compute_edge_distance(empty)
    assert res_empty.shape == (40, 60)
    assert res_empty.dtype == np.float32
    assert res_empty.flags.c_contiguous
    assert float(res_empty.max()) == 0.0

    # 2px-wide horizontal stripe has no surviving interior after 3x3 erosion
    thin = np.zeros((40, 60), dtype=np.uint8)
    thin[15:17, 10:50] = 1
    res_thin = compute_edge_distance(thin)
    assert res_thin.shape == (40, 60)
    assert float(res_thin.max()) == 0.0
    assert np.all(np.isfinite(res_thin))


def test_compute_mask_centroid_accuracy_and_empty_fallback() -> None:
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[20:40, 70:90] = 1
    cx, cy = compute_mask_centroid(mask)
    assert cx == pytest.approx(79.5, abs=0.5)
    assert cy == pytest.approx(29.5, abs=0.5)

    empty = np.zeros((100, 120), dtype=np.float32)
    ecx, ecy = compute_mask_centroid(empty)
    assert (ecx, ecy) == pytest.approx((60.0, 50.0))


def test_generate_coherent_noise_determinism_bounds_and_smoothness() -> None:
    n1 = generate_coherent_noise(120, 160, seed=42, octaves=3)
    n2 = generate_coherent_noise(120, 160, seed=42, octaves=3)
    n3 = generate_coherent_noise(120, 160, seed=99, octaves=3)

    assert n1.shape == (120, 160)
    assert n1.dtype == np.float32
    assert n1.flags.c_contiguous
    assert float(n1.min()) >= 0.0
    assert float(n1.max()) <= 1.0
    assert np.array_equal(n1, n2)
    assert not np.array_equal(n1, n3)

    # SeededRNG determinism
    r1 = generate_coherent_noise(64, 64, seed=SeededRNG(77))
    r2 = generate_coherent_noise(64, 64, seed=SeededRNG(77))
    assert np.array_equal(r1, r2)

    # Lag-1 spatial autocorrelation should be strongly positive (smooth coherent field)
    flat_a = n1[:, :-1].ravel()
    flat_b = n1[:, 1:].ravel()
    corr = float(np.corrcoef(flat_a, flat_b)[0, 1])
    assert corr > 0.90

    with pytest.raises(ValueError):
        generate_coherent_noise(0, 64)
    with pytest.raises(ValueError):
        generate_coherent_noise(64, 64, persistence=1.5)


def test_temporal_mask_stabilizer_smoothing_reset_hysteresis_and_threads() -> None:
    stab = TemporalMaskStabilizer(temporal_alpha=0.5, hysteresis_low=0.35, hysteresis_high=0.65)
    base = np.zeros((48, 64), dtype=np.float32)
    base[12:36, 16:48] = 1.0

    s0, b0 = stab.update(base)
    assert np.allclose(s0, base)
    assert b0.dtype == np.uint8
    assert s0.flags.c_contiguous and b0.flags.c_contiguous

    # Single-frame drop at core to 0.45 -> smoothed to 0.725 (> 0.35 hysteresis_low), stays 1
    jittered = base.copy()
    jittered[12:36, 16:48] = 0.45
    s1, b1 = stab.update(jittered)
    assert float(s1[24, 32]) == pytest.approx(0.725, abs=1e-4)
    assert int(b1[24, 32]) == 1

    # Step jitter reduction: variance of EMA delta < raw delta
    raw_delta = float(np.mean(np.abs(jittered - base)))
    ema_delta = float(np.mean(np.abs(s1 - s0)))
    assert ema_delta < raw_delta

    # reset() clears temporal state so next frame initializes cleanly
    stab.reset()
    zeros = np.zeros((48, 64), dtype=np.float32)
    s2, b2 = stab.update(zeros)
    assert float(s2.max()) == 0.0
    assert int(b2.max()) == 0

    # Shape change auto-resets without crashing
    small = np.ones((24, 32), dtype=np.float32)
    s3, b3 = stab.update(small)
    assert s3.shape == (24, 32)
    assert int(b3.min()) == 1

    # Concurrent updates stay valid and race-free
    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(20):
                stab.update(small)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ---------------------------------------------------------------------------
# 3. BackgroundRefSegmenter Accuracy, Tiers, & Null Clean Plate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drift", [0.0, 0.20, -0.20])
def test_background_ref_iou_under_illumination_drift(drift: float) -> None:
    seg = BackgroundRefSegmenter()
    clean, frames, gt_masks = generate_person_sequence(
        width=640,
        height=480,
        num_frames=18,
        motion_mode="wave",
        illumination_drift=drift,
    )
    ious: list[float] = []
    for idx, (frame, gt) in enumerate(zip(frames, gt_masks)):
        res = seg.segment(frame, clean, quality_tier=QualityTier.HIGH, timestamp_ns=idx * 33_333_333)
        _assert_valid_mask_result(res, 480, 640, expected_backend="background_ref")
        ious.append(_iou(res.binary_mask, gt))

    assert min(ious) > 0.90, f"min IoU {min(ious):.4f} <= 0.90 for drift={drift}"


def test_background_ref_awb_warmth_and_cast_shadow_suppression() -> None:
    seg = BackgroundRefSegmenter()
    clean, frames, gt_masks = generate_person_sequence(
        width=640,
        height=480,
        num_frames=8,
        motion_mode="sway",
        illumination_drift=0.0,
    )
    frame = frames[4].astype(np.float32)
    gt = gt_masks[4]

    # Simulate auto-white-balance warmth shift + 0.58x cast shadow on left background wall
    frame[..., 0] *= 1.12
    frame[..., 1] *= 0.96
    frame[..., 2] *= 0.84
    bg_shadow_region = gt == 0
    shadow_box = np.zeros_like(gt, dtype=bool)
    shadow_box[180:400, 40:190] = True
    frame[shadow_box & bg_shadow_region] *= 0.58
    perturbed = np.clip(np.rint(frame), 0.0, 255.0).astype(np.uint8)

    res = seg.segment(perturbed, clean, quality_tier=QualityTier.HIGH)
    _assert_valid_mask_result(res, 480, 640, expected_backend="background_ref")
    assert _iou(res.binary_mask, gt) > 0.90
    # Verify shadow patch on background was suppressed (false positive rate < 2%)
    shadow_fp_rate = float(np.mean(res.binary_mask[shadow_box & bg_shadow_region] > 0))
    assert shadow_fp_rate < 0.02


def test_background_ref_none_clean_plate_and_quality_tiers() -> None:
    seg = BackgroundRefSegmenter()
    clean, frames, gt_masks = generate_person_sequence(
        width=320,
        height=240,
        num_frames=3,
        motion_mode="static",
    )
    frame = frames[0]

    # clean_plate_rgb=None returns deterministic zeroed MaskResult
    res_none = seg.segment(frame, None, quality_tier=QualityTier.HIGH, timestamp_ns=42)
    _assert_valid_mask_result(res_none, 240, 320, expected_backend="background_ref")
    assert float(res_none.soft_mask.max()) == 0.0
    assert int(res_none.binary_mask.max()) == 0
    assert float(res_none.edge_distance.max()) == 0.0
    assert res_none.centroid_xy == (160.0, 120.0)
    assert res_none.timestamp_ns == 42

    # All QualityTier values produce exact (H, W) output and strong IoU
    for tier in QualityTier:
        res_tier = seg.segment(frame, clean, quality_tier=tier)
        _assert_valid_mask_result(res_tier, 240, 320, expected_backend="background_ref")
        assert _iou(res_tier.binary_mask, gt_masks[0]) > 0.88

    # Tiny < 64px frame safe under LOW / CPU_FALLBACK
    tiny_clean = np.full((32, 48, 3), 200, dtype=np.uint8)
    tiny_frame = tiny_clean.copy()
    tiny_frame[8:24, 12:36] = np.array([30, 140, 210], dtype=np.uint8)
    res_tiny = seg.segment(tiny_frame, tiny_clean, quality_tier=QualityTier.CPU_FALLBACK)
    _assert_valid_mask_result(res_tiny, 32, 48, expected_backend="background_ref")


# ---------------------------------------------------------------------------
# 4. MacVisionSegmenter & OnnxPersonSegmenter + Fallback
# ---------------------------------------------------------------------------


def test_mac_vision_segmenter_probe_mock_and_fallback() -> None:
    # Non-darwin returns unavailable cleanly
    non_mac = MacVisionSegmenter(platform="win32")
    assert not non_mac.is_available()
    assert non_mac.last_error is not None

    # Missing explicit dylib path returns unavailable cleanly
    missing = MacVisionSegmenter(lib_path=Path("/nonexistent/libgf_vision.dylib"), platform="darwin")
    assert not missing.is_available()

    # Built dylib probe (if present in build/native) never crashes and handles -6662 cleanly
    real_dylib = Path(__file__).resolve().parents[2] / "build" / "native" / "libgf_vision.dylib"
    if real_dylib.is_file():
        real_seg = MacVisionSegmenter(lib_path=real_dylib, platform="darwin")
        avail = real_seg.is_available()
        if not avail:
            assert real_seg.last_native_code == -6662 or real_seg.last_error is not None

    # Injected -6662 probe failure
    class FailProbeBridge:
        def probe(self) -> tuple[bool, int | None, str]:
            return False, -6662, "CVPixelBufferCreate failed (-6662)"

        def segment_rgb(self, frame_rgb: np.ndarray, quality_level: int) -> np.ndarray:
            raise AssertionError("Should not be called when probe fails")

    fail_probe = MacVisionSegmenter(bridge=FailProbeBridge(), platform="darwin")
    assert not fail_probe.is_available()
    assert fail_probe.last_native_code == -6662

    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(SegmenterUnavailableError) as exc_info:
        fail_probe.segment(dummy, None)
    assert exc_info.value.native_code == -6662

    # Injected working bridge that later fails at runtime with -6662
    calls: list[int] = []

    class FlakyBridge:
        def __init__(self) -> None:
            self.fail_next = False

        def probe(self) -> tuple[bool, int | None, str]:
            return True, None, ""

        def segment_rgb(self, frame_rgb: np.ndarray, quality_level: int) -> np.ndarray:
            calls.append(quality_level)
            if self.fail_next:
                raise SegmenterUnavailableError("runtime -6662", native_code=-6662)
            out = np.zeros(frame_rgb.shape[:2], dtype=np.float32)
            out[16:48, 16:48] = 1.0
            return out

    bridge = FlakyBridge()
    vis = MacVisionSegmenter(bridge=bridge, platform="darwin")
    assert vis.is_available()

    res_high = vis.segment(dummy, None, quality_tier=QualityTier.HIGH)
    res_med = vis.segment(dummy, None, quality_tier=QualityTier.MEDIUM)
    res_low = vis.segment(dummy, None, quality_tier=QualityTier.LOW)
    assert calls == [2, 1, 0]
    _assert_valid_mask_result(res_high, 64, 64, expected_backend="vision")
    _assert_valid_mask_result(res_med, 64, 64, expected_backend="vision")
    _assert_valid_mask_result(res_low, 64, 64, expected_backend="vision")

    bridge.fail_next = True
    with pytest.raises(SegmenterUnavailableError) as rt_exc:
        vis.segment(dummy, None)
    assert rt_exc.value.native_code == -6662
    assert not vis.is_available()


def test_onnx_provider_selection_and_mocked_inference() -> None:
    assert select_execution_providers(["CPUExecutionProvider", "CoreMLExecutionProvider"], platform="darwin") == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_execution_providers(["CPUExecutionProvider", "DmlExecutionProvider"], platform="win32") == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_execution_providers(["CPUExecutionProvider", "DmlExecutionProvider"], platform="linux") == [
        "CPUExecutionProvider"
    ]

    # Unavailable when no model / runtime
    unavail = OnnxPersonSegmenter()
    assert not unavail.is_available()
    with pytest.raises(SegmenterUnavailableError):
        unavail.segment(np.zeros((32, 32, 3), dtype=np.uint8), None)

    # Mock NCHW 1-channel logit session via ort_module
    seen_providers: list[list[str]] = []

    class FakeNchwSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]

        def run(self, _out_names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            inp = feed["images"]
            assert inp.shape == (1, 3, 64, 64)
            assert inp.dtype == np.float32
            logits = np.full((1, 1, 64, 64), -8.0, dtype=np.float32)
            logits[:, :, 16:48, 16:48] = 8.0
            return [logits]

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider", "DmlExecutionProvider"],
        InferenceSession=lambda model_path, providers: (
            seen_providers.append(list(providers)),
            FakeNchwSession(),
        )[1],
    )
    onnx_win = OnnxPersonSegmenter(
        model_path="mock_model.onnx",
        ort_module=fake_ort,
        platform="win32",
    )
    assert onnx_win.is_available()
    assert seen_providers == [["DmlExecutionProvider", "CPUExecutionProvider"]]
    res_nchw = onnx_win.segment(np.zeros((120, 160, 3), dtype=np.uint8), None, QualityTier.MEDIUM)
    _assert_valid_mask_result(res_nchw, 120, 160, expected_backend="onnx")
    assert float(res_nchw.soft_mask[60, 80]) > 0.99
    assert float(res_nchw.soft_mask[5, 5]) < 0.01

    # Mock NHWC 2-channel class-score session via session_factory
    class FakeNhwcSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="rgb", shape=[1, None, None, 3])]

        def run(self, _out_names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            inp = feed["rgb"]
            _, ih, iw, ch = inp.shape
            assert ch == 3
            logits = np.zeros((1, ih, iw, 2), dtype=np.float32)
            logits[:, :, :, 0] = 4.0
            logits[:, ih // 4 : 3 * ih // 4, iw // 4 : 3 * iw // 4, 0] = -4.0
            logits[:, ih // 4 : 3 * ih // 4, iw // 4 : 3 * iw // 4, 1] = 4.0
            return [logits]

    onnx_nhwc = OnnxPersonSegmenter(
        session_factory=lambda _path, providers: FakeNhwcSession(),
        platform="darwin",
    )
    assert onnx_nhwc.is_available()
    res_nhwc = onnx_nhwc.segment(np.zeros((80, 100, 3), dtype=np.uint8), None, QualityTier.LOW)
    _assert_valid_mask_result(res_nhwc, 80, 100, expected_backend="onnx")
    assert int(res_nhwc.binary_mask[40, 50]) == 1
    assert int(res_nhwc.binary_mask[2, 2]) == 0


# ---------------------------------------------------------------------------
# 5. SegmenterRouter Priority & Fallback
# ---------------------------------------------------------------------------


def test_segmenter_router_auto_priority_and_runtime_fallback() -> None:
    clean, frames, gt_masks = generate_person_sequence(320, 240, num_frames=4, motion_mode="static")
    frame = frames[0]

    # Mock available Vision + ONNX -> AUTO picks VISION
    class StubSegmenter:
        def __init__(self, name: str, *, avail: bool = True, fail_runtime: bool = False) -> None:
            self._name = name
            self._avail = avail
            self._fail_runtime = fail_runtime
            self.calls = 0

        @property
        def backend_name(self) -> str:
            return self._name

        def is_available(self) -> bool:
            return self._avail

        def segment(
            self,
            frame_rgb: np.ndarray,
            clean_plate_rgb: np.ndarray | None,
            quality_tier: QualityTier = QualityTier.HIGH,
            timestamp_ns: int = 0,
        ) -> MaskResult:
            self.calls += 1
            if self._fail_runtime:
                raise SegmenterUnavailableError(f"{self._name} failed", native_code=-6662)
            h, w = frame_rgb.shape[:2]
            soft = np.zeros((h, w), dtype=np.float32)
            soft[40:200, 80:240] = 1.0
            binary = (soft >= 0.5).astype(np.uint8)
            return MaskResult(
                soft_mask=soft,
                binary_mask=binary,
                edge_distance=compute_edge_distance(binary),
                centroid_xy=compute_mask_centroid(binary),
                backend=self._name,
                timestamp_ns=timestamp_ns,
            )

    vis_ok = StubSegmenter("vision", avail=True)
    onnx_ok = StubSegmenter("onnx", avail=True)
    router_vis = SegmenterRouter(
        preferred_backend=SegmenterBackend.AUTO,
        vision_segmenter=vis_ok,
        onnx_segmenter=onnx_ok,
    )
    res_vis = router_vis.segment(frame, clean)
    assert res_vis.backend == "vision"
    assert router_vis.active_backend == "vision"
    assert router_vis.last_fallback_reason is None
    assert vis_ok.calls == 1 and onnx_ok.calls == 0

    # Vision unavailable -> AUTO picks ONNX
    router_onnx = SegmenterRouter(
        preferred_backend=SegmenterBackend.AUTO,
        vision_segmenter=StubSegmenter("vision", avail=False),
        onnx_segmenter=onnx_ok,
    )
    res_onnx = router_onnx.segment(frame, clean)
    assert res_onnx.backend == "onnx"
    assert router_onnx.active_backend == "onnx"
    assert router_onnx.last_fallback_reason is not None

    # Vision fails at runtime & ONNX unavailable -> falls back to BackgroundRef
    flaky_vis = StubSegmenter("vision", avail=True, fail_runtime=True)
    router_bg = SegmenterRouter(
        preferred_backend=SegmenterBackend.AUTO,
        vision_segmenter=flaky_vis,
        onnx_segmenter=StubSegmenter("onnx", avail=False),
    )
    res_bg = router_bg.segment(frame, clean)
    assert res_bg.backend == "background_ref"
    assert router_bg.active_backend == "background_ref"
    assert router_bg.last_fallback_reason is not None
    assert _iou(res_bg.binary_mask, gt_masks[0]) > 0.90

    # allow_fallback=False raises SegmenterUnavailableError
    strict_router = SegmenterRouter(
        preferred_backend=SegmenterBackend.VISION,
        allow_fallback=False,
        vision_segmenter=flaky_vis,
    )
    with pytest.raises(SegmenterUnavailableError):
        strict_router.segment(frame, clean)

    # reset() and temporal_alpha configurability
    router_bg.temporal_alpha = 0.8
    assert router_bg.temporal_alpha == pytest.approx(0.8)
    router_bg.reset()


# ---------------------------------------------------------------------------
# 6. Real-Time Throughput Benchmark
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resolution", [(640, 480), (1280, 720)])
def test_segmentation_throughput_meets_realtime_and_target(resolution: tuple[int, int]) -> None:
    width, height = resolution
    clean, frames, _ = generate_person_sequence(
        width=width,
        height=height,
        num_frames=4,
        motion_mode="sway",
    )
    frame = frames[2]
    seg = BackgroundRefSegmenter()

    # Warmup
    seg.segment(frame, clean, QualityTier.HIGH)

    iters = 40
    t0 = time.perf_counter()
    for i in range(iters):
        seg.segment(frame, clean, QualityTier.HIGH, timestamp_ns=i * 1_000_000)
    elapsed = time.perf_counter() - t0
    fps = float(iters) / elapsed

    assert fps >= 24.0, f"Segmentation FPS {fps:.1f} fell below 24 FPS floor at {width}x{height}"
    assert fps > 100.0, f"BackgroundRefSegmenter HIGH FPS {fps:.1f} below 100 FPS target at {width}x{height}"

    # Verify SegmenterRouter (AUTO + EMA stabilization) also exceeds real-time floor comfortably
    router = SegmenterRouter(preferred_backend=SegmenterBackend.BACKGROUND_REF, stabilize=True)
    router.segment(frame, clean, QualityTier.HIGH)
    t1 = time.perf_counter()
    for i in range(iters):
        router.segment(frame, clean, QualityTier.HIGH, timestamp_ns=i * 1_000_000)
    router_fps = float(iters) / (time.perf_counter() - t1)
    assert router_fps >= 24.0, f"Router FPS {router_fps:.1f} fell below 24 FPS at {width}x{height}"


# ---------------------------------------------------------------------------
# 7. Iteration 2 Regression Tests (Defects 1–4)
# ---------------------------------------------------------------------------


def test_segmenter_router_allow_fallback_false_preserves_native_code() -> None:
    class UnavailableVisionBridge:
        def probe(self) -> tuple[bool, int | None, str]:
            return False, -6662, "CVPixelBufferCreate failed (-6662)"

        def segment_rgb(self, frame_rgb: np.ndarray, quality_level: int) -> np.ndarray:
            raise AssertionError("segment_rgb must not be called when probe fails")

    vis_unavail = MacVisionSegmenter(bridge=UnavailableVisionBridge(), platform="darwin")
    assert not vis_unavail.is_available()
    assert vis_unavail.last_native_code == -6662

    strict_router = SegmenterRouter(
        preferred_backend=SegmenterBackend.VISION,
        allow_fallback=False,
        vision_segmenter=vis_unavail,
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(SegmenterUnavailableError) as exc_info:
        strict_router.segment(frame, None)
    assert exc_info.value.native_code == -6662

    # Also verify real sandbox router (if Vision is unavailable with -6662) preserves native_code
    real_router = SegmenterRouter(
        preferred_backend=SegmenterBackend.VISION,
        allow_fallback=False,
    )
    if not real_router.is_available():
        with pytest.raises(SegmenterUnavailableError) as real_exc:
            real_router.segment(frame, None)
        expected_code = real_router._backends[SegmenterBackend.VISION].last_native_code  # type: ignore[attr-defined]
        assert real_exc.value.native_code == expected_code

    # When allow_fallback=True and ALL backends fail, preserve last_native_code
    class UnavailableBg:
        backend_name = "background_ref"
        last_error = "bg unavailable"
        last_native_code = None

        def is_available(self) -> bool:
            return False

        def segment(self, *args: object, **kwargs: object) -> MaskResult:
            raise AssertionError("unreachable")

    all_fail_router = SegmenterRouter(
        preferred_backend=SegmenterBackend.AUTO,
        allow_fallback=True,
        vision_segmenter=vis_unavail,
        onnx_segmenter=OnnxPersonSegmenter(),
        background_segmenter=UnavailableBg(),  # type: ignore[arg-type]
    )
    with pytest.raises(SegmenterUnavailableError) as all_exc:
        all_fail_router.segment(frame, None)
    assert all_exc.value.native_code == -6662


def test_nan_inf_sanitization_stabilizer_vision_and_onnx() -> None:
    # 1. TemporalMaskStabilizer must sanitize NaN/Inf and never poison subsequent clean frames
    stab = TemporalMaskStabilizer(0.65)
    stab.update(np.ones((32, 32), dtype=np.float32))
    poisoned = np.zeros((32, 32), dtype=np.float32)
    poisoned[4, 4] = np.nan
    poisoned[4, 5] = np.inf
    poisoned[4, 6] = -np.inf
    s1, b1 = stab.update(poisoned)
    assert np.all(np.isfinite(s1))
    assert float(s1.min()) >= 0.0 and float(s1.max()) <= 1.0
    assert set(np.unique(b1).tolist()).issubset({0, 1})

    s2, _ = stab.update(np.zeros((32, 32), dtype=np.float32))
    assert np.all(np.isfinite(s2))

    # 2. MacVisionSegmenter must sanitize NaN/Inf from native bridge
    class NanVisionBridge:
        def probe(self) -> tuple[bool, int | None, str]:
            return True, None, ""

        def segment_rgb(self, frame_rgb: np.ndarray, quality_level: int) -> np.ndarray:
            out = np.zeros(frame_rgb.shape[:2], dtype=np.float32)
            out[2, 2] = np.nan
            out[2, 3] = np.inf
            out[2, 4] = -np.inf
            return out

    vis = MacVisionSegmenter(bridge=NanVisionBridge(), platform="darwin")
    res_v = vis.segment(np.zeros((16, 16, 3), dtype=np.uint8), None)
    _assert_valid_mask_result(res_v, 16, 16, expected_backend="vision")
    assert np.all(np.isfinite(res_v.soft_mask))
    assert float(res_v.soft_mask[2, 2]) == 0.0
    assert float(res_v.soft_mask[2, 3]) == 1.0
    assert float(res_v.soft_mask[2, 4]) == 0.0

    # 3. OnnxPersonSegmenter must sanitize NaN/Inf in 1-ch probs, 1-ch logits, and 2-ch logits
    class StaticOnnxSession:
        def __init__(self, out: np.ndarray) -> None:
            self._out = out

        def run(self, _out_names: object, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [self._out]

    frame = np.zeros((1, 4, 3), dtype=np.uint8)
    for tensor in (
        np.array([[[[np.nan, np.inf, -np.inf, 0.8]]]], dtype=np.float32),
        np.array([[[[np.nan, -8.0, 8.0, np.inf]]]], dtype=np.float32),
        np.array([[[[np.nan, 0.0], [4.0, -4.0], [-4.0, 4.0], [np.inf, -np.inf]]]], dtype=np.float32),
    ):
        onnx_seg = OnnxPersonSegmenter(session=StaticOnnxSession(tensor), layout="nhwc")
        res_o = onnx_seg.segment(frame, None)
        _assert_valid_mask_result(res_o, 1, 4, expected_backend="onnx")
        assert np.all(np.isfinite(res_o.soft_mask))
        assert float(res_o.soft_mask[0, 0]) == 0.0


def test_background_ref_highlight_clipping_dark_shadow_large_fg_and_neutral_clothing() -> None:
    seg = BackgroundRefSegmenter()
    clean, frames, gt_masks = generate_person_sequence(
        width=640,
        height=480,
        num_frames=6,
        motion_mode="sway",
        illumination_drift=0.0,
    )
    gt = gt_masks[4]
    shadow_box = np.zeros_like(gt, dtype=bool)
    shadow_box[120:420, 60:240] = True
    bg_shadow = shadow_box & (gt == 0)

    # 1. Highlight clipping + warm AWB + 0.45x cast shadow
    clipped_frame = frames[4].astype(np.float32)
    clipped_frame[bg_shadow] *= 0.45
    clipped_frame[..., 0] *= 1.512
    clipped_frame[..., 1] *= 1.323
    clipped_frame[..., 2] *= 1.107
    res_clip = seg.segment(np.clip(np.rint(clipped_frame), 0.0, 255.0).astype(np.uint8), clean)
    _assert_valid_mask_result(res_clip, 480, 640, expected_backend="background_ref")
    assert _iou(res_clip.binary_mask, gt) > 0.90
    assert float(np.mean(res_clip.binary_mask[bg_shadow] > 0)) < 0.02

    # 2. Dark 0.30x cast shadow suppression
    dark_shadow_frame = frames[4].astype(np.float32)
    dark_shadow_frame[bg_shadow] *= 0.30
    res_dark_sh = seg.segment(
        np.clip(np.rint(dark_shadow_frame), 0.0, 255.0).astype(np.uint8), clean
    )
    _assert_valid_mask_result(res_dark_sh, 480, 640, expected_backend="background_ref")
    assert _iou(res_dark_sh.binary_mask, gt) > 0.90
    assert float(np.mean(res_dark_sh.binary_mask[bg_shadow] > 0)) < 0.02

    # 3. Neutral/tan clothing matching wall hue & dark-on-dark clothing over chair
    for rgb in ([135, 130, 123], [140, 135, 128], [20, 22, 26], [38, 40, 46]):
        f_col = clean.copy()
        f_col[gt > 0] = np.array(rgb, dtype=np.uint8)
        res_col = seg.segment(f_col, clean)
        _assert_valid_mask_result(res_col, 480, 640, expected_backend="background_ref")
        assert _iou(res_col.binary_mask, gt) > 0.90, f"Low IoU for color {rgb}"

    # 4. >50% (60%) foreground coverage + 1.15x illumination gain
    clean_sm, _, _ = generate_person_sequence(
        width=320, height=240, num_frames=2, motion_mode="static"
    )
    gt_large = np.zeros((240, 320), dtype=np.uint8)
    gt_large[20:220, 50:280] = 1
    assert float(np.mean(gt_large)) > 0.55
    f_large = clean_sm.astype(np.float32) * 1.15
    f_large[gt_large > 0] = np.array([40.0, 90.0, 140.0], dtype=np.float32)
    res_large = seg.segment(np.clip(np.rint(f_large), 0.0, 255.0).astype(np.uint8), clean_sm)
    _assert_valid_mask_result(res_large, 240, 320, expected_backend="background_ref")
    assert _iou(res_large.binary_mask, gt_large) > 0.90


def test_onnx_nhwc_1x1xwx1_and_nchw_1x1xhx1_squeeze_ordering() -> None:
    class RampSession:
        def __init__(self, out: np.ndarray) -> None:
            self._out = out

        def run(self, _out_names: object, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [self._out]

    # NHWC (1, 1, 64, 1) on (1, 64) frame must squeeze trailing channel axis, not H=1
    ramp_nhwc = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(1, 1, 64, 1)
    frame_1x64 = np.zeros((1, 64, 3), dtype=np.uint8)
    for layout in ("nhwc", "auto"):
        seg_nhwc = OnnxPersonSegmenter(session=RampSession(ramp_nhwc), layout=layout)  # type: ignore[arg-type]
        res = seg_nhwc.segment(frame_1x64, None)
        _assert_valid_mask_result(res, 1, 64, expected_backend="onnx")
        assert float(res.soft_mask[0, 0]) == pytest.approx(0.0, abs=1e-5)
        assert float(res.soft_mask[0, 32]) == pytest.approx(32.0 / 63.0, abs=1e-5)
        assert float(res.soft_mask[0, 63]) == pytest.approx(1.0, abs=1e-5)

    # NHWC (1, 1, 64, 2) 2-class logits on (1, 64) frame must apply softmax on last axis
    logits_2ch = np.zeros((1, 1, 64, 2), dtype=np.float32)
    logits_2ch[0, 0, :32, 0] = 6.0
    logits_2ch[0, 0, 32:, 1] = 6.0
    seg_2ch = OnnxPersonSegmenter(session=RampSession(logits_2ch), layout="nhwc")
    res_2ch = seg_2ch.segment(frame_1x64, None)
    assert float(res_2ch.soft_mask[0, 0]) < 0.01
    assert float(res_2ch.soft_mask[0, 63]) > 0.99

    # NCHW (1, 1, 64, 1) on (64, 1) frame must squeeze channel axis 0
    ramp_nchw = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(1, 1, 64, 1)
    frame_64x1 = np.zeros((64, 1, 3), dtype=np.uint8)
    seg_nchw = OnnxPersonSegmenter(session=RampSession(ramp_nchw), layout="nchw")
    res_nchw = seg_nchw.segment(frame_64x1, None)
    _assert_valid_mask_result(res_nchw, 64, 1, expected_backend="onnx")
    assert float(res_nchw.soft_mask[0, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(res_nchw.soft_mask[63, 0]) == pytest.approx(1.0, abs=1e-5)

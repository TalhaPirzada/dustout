"""Public exports for Dustout foreground segmentation and edge conditioning."""

from dustout.core.types import MaskResult
from dustout.segmentation.background_ref import BackgroundRefSegmenter
from dustout.segmentation.base import (
    ForegroundSegmenter,
    SegmenterBackend,
    SegmenterUnavailableError,
)
from dustout.segmentation.conditioning import (
    TemporalMaskStabilizer,
    compute_edge_distance,
    compute_mask_centroid,
    generate_coherent_noise,
)
from dustout.segmentation.factory import SegmenterRouter
from dustout.segmentation.mac_vision import MacVisionSegmenter, find_vision_library
from dustout.segmentation.onnx_segmenter import (
    OnnxPersonSegmenter,
    select_execution_providers,
)

__all__ = [
    "BackgroundRefSegmenter",
    "ForegroundSegmenter",
    "MacVisionSegmenter",
    "MaskResult",
    "OnnxPersonSegmenter",
    "SegmenterBackend",
    "SegmenterRouter",
    "SegmenterUnavailableError",
    "TemporalMaskStabilizer",
    "compute_edge_distance",
    "compute_mask_centroid",
    "find_vision_library",
    "generate_coherent_noise",
    "select_execution_providers",
]

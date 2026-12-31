"""Public exports for Dustout camera ingestion, clean plate, and pacing pipeline."""

from dustout.pipeline.clean_plate import CleanPlate, CleanPlateManager
from dustout.pipeline.frame_source import (
    CameraPermissionStatus,
    FixtureFrameSource,
    FrameSource,
    LiveCameraSource,
    SourceCapabilities,
    SyntheticPersonSource,
    VideoFixtureSource,
    probe_camera_permission,
    request_camera_permission,
)
from dustout.pipeline.pacer import (
    FrameRenderer,
    OutputPacer,
    PacerStats,
    RenderContext,
    render_privacy_shutter_card,
)
from dustout.pipeline.ring_buffer import CapturePump, FrameRingBuffer, RingBufferStats

__all__ = [
    "CameraPermissionStatus",
    "CapturePump",
    "CleanPlate",
    "CleanPlateManager",
    "FixtureFrameSource",
    "FrameRenderer",
    "FrameRingBuffer",
    "FrameSource",
    "LiveCameraSource",
    "OutputPacer",
    "PacerStats",
    "RenderContext",
    "RingBufferStats",
    "SourceCapabilities",
    "SyntheticPersonSource",
    "VideoFixtureSource",
    "probe_camera_permission",
    "render_privacy_shutter_card",
    "request_camera_permission",
]

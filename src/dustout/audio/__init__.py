"""Privacy-friendly local audio capture streams and finger-snap DSP detector."""

from dustout.audio.snap_detector import SnapDetector, SnapEvent
from dustout.audio.stream import (
    AudioInputStream,
    FixtureAudioInputStream,
    MacCoreAudioStream,
    WinWasapiAudioStream,
    create_audio_stream,
)

__all__ = [
    "AudioInputStream",
    "FixtureAudioInputStream",
    "MacCoreAudioStream",
    "SnapDetector",
    "SnapEvent",
    "WinWasapiAudioStream",
    "create_audio_stream",
]

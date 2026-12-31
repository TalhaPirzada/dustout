"""Deterministic video and audio fixture generators for Dustout E2E tests."""

from .audio_gen import (
    generate_fan_noise_samples,
    generate_fan_noise_wav,
    generate_keyboard_typing_samples,
    generate_keyboard_typing_wav,
    generate_mixed_meeting_samples,
    generate_mixed_meeting_wav,
    generate_snap_samples,
    generate_snap_wav,
    generate_speech_samples,
    generate_speech_wav,
    write_wav_i16,
)
from .video_gen import (
    generate_clean_room_plate,
    generate_person_sequence,
    write_video_file,
)

__all__ = [
    "generate_clean_room_plate",
    "generate_person_sequence",
    "write_video_file",
    "write_wav_i16",
    "generate_snap_samples",
    "generate_snap_wav",
    "generate_keyboard_typing_samples",
    "generate_keyboard_typing_wav",
    "generate_fan_noise_samples",
    "generate_fan_noise_wav",
    "generate_speech_samples",
    "generate_speech_wav",
    "generate_mixed_meeting_samples",
    "generate_mixed_meeting_wav",
]

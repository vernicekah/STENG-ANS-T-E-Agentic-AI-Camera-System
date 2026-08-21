"""Helpers for WhisperEngine: env-var parsing, audio-level scoring, and
reading the 'whisper' section of live_config.yaml. Mirrors the split in
yamnet_utils.py -- pure functions here, the engine class itself in main.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from live_audio import AudioSettings
from yamnet_utils import load_yaml


def parse_device_ids(value: str | None) -> list[int] | None:
    """Parse a comma-separated WHISPER_DEVICE_IDS env var into a list of ints."""
    if not value:
        return None

    return [int(item.strip()) for item in value.split(",") if item.strip()]


def audio_level(audio: np.ndarray) -> float:
    """RMS amplitude of a mono float32 waveform."""
    if audio.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))


def load_whisper_settings(config_path: Path) -> dict[str, Any]:
    """Read the audio/live_inference/whisper sections of live_config.yaml into
    what WhisperEngine needs: the shared AudioSettings (must match YAMNet's,
    since both subscribe to the same AudioHub) plus the pre/post-roll segment
    parameters from the 'whisper' section.
    """
    config = load_yaml(config_path)
    audio_config = config.get("audio", {})
    live_config = config.get("live_inference", {})
    whisper_config = config.get("whisper", {})

    sample_rate = int(audio_config.get("sample_rate", 16000))
    if sample_rate != 16000:
        raise ValueError("Whisper expects 16,000 Hz audio.")

    audio_settings = AudioSettings(
        sample_rate=sample_rate,
        channels=1,
        hop_seconds=float(live_config.get("hop_seconds", 0.48)),
        device=audio_config.get("device"),
    )

    pre_roll_s = float(whisper_config.get("pre_roll_s", 2.0))
    post_roll_s = float(whisper_config.get("post_roll_s", 1.5))
    max_segment_s = float(whisper_config.get("max_segment_s", 20.0))
    min_segment_s = float(whisper_config.get("min_segment_s", 1.0))
    minimum_audio_level = float(whisper_config.get("minimum_audio_level", 0.01))

    if min(pre_roll_s, post_roll_s, max_segment_s, min_segment_s) < 0:
        raise ValueError("Whisper segment durations cannot be negative.")

    if max_segment_s == 0:
        raise ValueError("whisper.max_segment_s must be greater than zero.")

    return {
        "audio_settings": audio_settings,
        "pre_roll_s": pre_roll_s,
        "post_roll_s": post_roll_s,
        "max_segment_s": max_segment_s,
        "min_segment_s": min_segment_s,
        "minimum_audio_level": minimum_audio_level,
    }


def transcribe(pipeline, generate_kwargs: dict, audio: np.ndarray) -> str:
    """Run a loaded MERA ASR pipeline over one audio array."""
    if pipeline is None:
        raise RuntimeError("Whisper pipeline is not loaded.")
    result = pipeline(audio.astype(np.float32), generate_kwargs=generate_kwargs)
    if not isinstance(result, dict):
        raise RuntimeError("Whisper returned an unexpected result format.")
    return str(result.get("text", "")).strip()

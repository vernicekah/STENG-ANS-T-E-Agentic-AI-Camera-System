from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from live_audio import AudioSettings


@dataclass(frozen=True)
class LookupEntry:
    category: str
    priority: str
    description: str


@dataclass(frozen=True)
class Detection:
    class_name: str
    score: float
    category: str
    priority: str


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"YAML file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML mapping in {path}"
        )

    return data


def load_class_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Class map not found: {path}"
        )

    # reads the reference CSV file, converts the CSV into a python list
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as csvfile:
        reader = csv.DictReader(csvfile)

        if "display_name" not in (
            reader.fieldnames or []
        ):
            raise ValueError(
                "The class-map CSV must contain "
                "a display_name column."
            )

        return [
            row["display_name"]
            for row in reader
        ]


def load_audio_lookup(
    # interprets the structure of the audio_lookup.yaml file
    # converts YAML into a lookup dictionary
    path: Path,
) -> dict[str, LookupEntry]:
    raw_lookup = load_yaml(path)
    class_lookup: dict[str, LookupEntry] = {}

    for category, category_data in raw_lookup.items():
        if not isinstance(category_data, dict):
            continue

        priority = str(
            category_data.get("priority", "P3")
        )

        description = str(
            category_data.get("description", "")
        )

        classes = category_data.get("classes", [])

        if not isinstance(classes, list):
            raise ValueError(
                f"{category}.classes must be a YAML list."
            )

        for raw_class_name in classes:
            class_name = str(raw_class_name)

            if class_name in class_lookup:
                previous_category = (
                    class_lookup[class_name].category
                )

                raise ValueError(
                    f"'{class_name}' appears in both "
                    f"'{previous_category}' and "
                    f"'{category}'."
                )

            class_lookup[class_name] = LookupEntry(
                category=str(category),
                priority=priority,
                description=description,
            )

    return class_lookup


def aggregate_class_score(
    decision_scores: np.ndarray,
    class_index: int,
    method: str,
) -> float:
    class_scores = decision_scores[:, class_index]

    if method == "mean":
        return float(np.mean(class_scores))

    if method == "max":
        return float(np.max(class_scores))

    if method == "top_2_mean":
        top_count = min(2, len(class_scores))
        top_scores = np.sort(
            class_scores
        )[-top_count:]

        return float(np.mean(top_scores))

    raise ValueError(
        f"Unsupported aggregation method '{method}'. "
        "Use mean, max or top_2_mean."
    )


def find_detections(
    # Receives YAMNet scores and returns a list of Detection objects    
    decision_scores: np.ndarray,
    class_names: list[str],
    class_lookup: dict[str, LookupEntry],
    priority_thresholds: dict[str, float],
    aggregation_methods: dict[str, str],
    top_k: int,
) -> list[Detection]:
    detections: list[Detection] = []

    for class_index, class_name in enumerate(
        class_names
    ):
        lookup_entry = class_lookup.get(class_name)

        # Ignore YAMNet classes that are not configured
        # in audio_lookup.yaml.
        if lookup_entry is None:
            continue

        priority = lookup_entry.priority

        method = aggregation_methods.get(
            priority,
            "mean",
        )


        # combines class score across multiple windows
        score = aggregate_class_score(
            decision_scores=decision_scores,
            class_index=class_index,
            method=method,
        )

        # threshold decision
        threshold = float(
            priority_thresholds.get(
                priority,
                1.0,
            )
        )

        if score < threshold:
            continue

        detections.append(
            Detection(
                class_name=class_name,
                score=score,
                category=lookup_entry.category,
                priority=priority,
            )
        )

    detections.sort(
        key=lambda detection: detection.score,
        reverse=True,
    )

    return detections[:top_k]


def validate_aggregation_methods(
    aggregation_methods: dict[str, str],
) -> None:
    valid_methods = {
        "mean",
        "max",
        "top_2_mean",
    }

    invalid_methods = {
        method
        for method in aggregation_methods.values()
        if method not in valid_methods
    }

    if invalid_methods:
        raise ValueError(
            "Unsupported aggregation method(s): "
            + ", ".join(sorted(invalid_methods))
        )


def validate_lookup_classes(
    class_names: list[str],
    class_lookup: dict[str, LookupEntry],
) -> None:
    unknown_classes = sorted(
        set(class_lookup) - set(class_names)
    )

    if unknown_classes:
        raise ValueError(
            "These audio lookup classes do not match "
            "the YAMNet class map:\n- "
            + "\n- ".join(unknown_classes)
        )


def load_yamnet_settings(config_path: Path) -> dict[str, Any]:
    """Read the audio/live_inference sections of live_config.yaml into what
    YamnetEngine needs: the AudioSettings plus block/window sizing and
    scoring thresholds. Mirrors the split in whisper_utils.load_whisper_settings.
    """
    config = load_yaml(config_path)

    audio_config = config.get("audio", {})
    live_config = config.get("live_inference", {})

    sample_rate = int(audio_config.get("sample_rate", 16000))
    device = audio_config.get("device")

    window_seconds = float(live_config.get("window_seconds", 0.96))
    hop_seconds = float(live_config.get("hop_seconds", 0.48))
    block_seconds = float(live_config.get("block_seconds", 5.0))

    top_k = int(live_config.get("top_k", 10))
    warmup_runs = int(live_config.get("warmup_runs", 1))

    priority_thresholds = {
        str(priority): float(threshold)
        for priority, threshold in live_config.get(
            "priority_thresholds",
            {
                "P1": 0.35,
                "P2": 0.50,
                "P3": 0.65,
                "P4": 1.00,
            },
        ).items()
    }

    aggregation_methods = {
        str(priority): str(method).lower()
        for priority, method in live_config.get(
            "aggregation",
            {
                "P1": "max",
                "P2": "mean",
                "P3": "mean",
                "P4": "mean",
            },
        ).items()
    }

    speech_trigger_config = live_config.get("speech_trigger", {})
    speech_trigger_threshold = float(speech_trigger_config.get("threshold", 0.3))

    if sample_rate != 16000:
        raise ValueError("YAMNet expects a 16,000 Hz waveform.")

    window_samples = round(sample_rate * window_seconds)
    hop_samples = round(sample_rate * hop_seconds)
    block_samples = round(sample_rate * block_seconds)

    if block_samples < window_samples:
        raise ValueError("block_seconds must be at least window_seconds.")

    # How many rolling windows fit inside one block; any samples left over
    # at the end of the block (block doesn't divide evenly into window +
    # N*hop) are discarded so the *next* block still starts exactly
    # block_seconds after this one.
    windows_per_block = ((block_samples - window_samples) // hop_samples) + 1

    validate_aggregation_methods(aggregation_methods)

    audio_settings = AudioSettings(
        sample_rate=sample_rate,
        channels=1,
        hop_seconds=hop_seconds,
        device=device,
    )

    return {
        "audio_settings": audio_settings,
        "window_samples": window_samples,
        "hop_samples": hop_samples,
        "block_samples": block_samples,
        "windows_per_block": windows_per_block,
        "top_k": top_k,
        "warmup_runs": warmup_runs,
        "priority_thresholds": priority_thresholds,
        "aggregation_methods": aggregation_methods,
        "speech_trigger_threshold": speech_trigger_threshold,
    }


def format_detections(detections: list[Detection]) -> list[dict]:
    return [
        {
            "class_name": detection.class_name,
            "score": detection.score,
            "category": detection.category,
            "priority": detection.priority,
        }
        for detection in detections
    ]


def has_high_priority_detection(detections: list[Detection]) -> bool:
    return any(detection.priority == "P1" for detection in detections)


def build_yamnet_result(
    decision_number: int,
    detections: list[Detection],
    speech_detected: bool,
    inference_ms: float,
    total_window_count: int,
    dropped_chunks: int,
) -> dict:
    return {
        "status": "running",
        "mode": "live_yamnet",
        "decision_number": decision_number,
        "total_window_count": total_window_count,
        "inference_ms": inference_ms,
        "speech_detected": speech_detected,
        "call_whisper": speech_detected,
        "high_priority_detected": has_high_priority_detection(detections),
        "dropped_audio_chunks": dropped_chunks,
        "detections": format_detections(detections),
        "timestamp": time.time(),
    }
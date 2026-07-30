from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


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
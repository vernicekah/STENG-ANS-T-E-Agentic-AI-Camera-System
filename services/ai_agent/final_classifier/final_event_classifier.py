#!/usr/bin/env python3
"""
Final zero-shot event classifier for the surveillance pipeline.

Input:
    Raw model outputs OR the output of evidence_normalizer.py.

Uses:
    typeform/distilbert-base-uncased-mnli

Canonical event types:
    - arson
    - fighting
    - vehicle accident
    - shooting
    - abuse
    - explosion
    - assault
    - normal activity

The classifier is multi-label:
    more than one dangerous event type may be supported at the same time.

Conservative alert logic:
    1. If any dangerous event score >= danger threshold -> ALERT
    2. Else if normal score is very high AND all danger scores are low -> SUPPRESS
    3. Otherwise -> REVIEW (treat as operator-visible uncertainty)

IMPORTANT:
    Zero-shot scores are not calibrated probabilities. Thresholds must be
    validated on representative surveillance data before deployment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import pipeline

from evidence_normalizer import normalize_event


DEFAULT_MODEL = "typeform/distilbert-base-uncased-mnli"

EVENT_TYPES = [
    "arson",
    "fighting",
    "vehicle accident",
    "shooting",
    "abuse",
    "explosion",
    "assault",
    "normal activity",
]

DANGER_EVENT_TYPES = [
    label for label in EVENT_TYPES
    if label != "normal activity"
]

# This template turns each candidate label into an NLI hypothesis.
DEFAULT_HYPOTHESIS_TEMPLATE = (
    "The surveillance event involves {}."
)


def _load_input(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _get_evidence(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Accept either:
      1. raw engine outputs
      2. evidence_normalizer.py output:
            {
              "structured_evidence": {...},
              "evidence_text": "..."
            }
    """
    evidence_text = raw.get("evidence_text")

    if isinstance(evidence_text, str) and evidence_text.strip():
        return {
            "structured_evidence": raw.get("structured_evidence"),
            "evidence_text": evidence_text.strip(),
        }

    return normalize_event(
        raw,
        include_confidence_in_text=True,
    )


class FinalEventClassifier:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
    ):
        self.model_name = model_name

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device_name = device

        if device == "cpu":
            pipeline_device = -1
        elif device.startswith("cuda"):
            if ":" in device:
                pipeline_device = int(device.split(":", 1)[1])
            else:
                pipeline_device = 0
        else:
            raise ValueError(
                "This version supports --device cpu or cuda[:N]. "
                "NPU deployment can be added later."
            )

        print(
            f"[event_classifier] loading {self.model_name} "
            f"on {self.device_name}..."
        )

        self.classifier = pipeline(
            task="zero-shot-classification",
            model=self.model_name,
            device=pipeline_device,
        )

        print("[event_classifier] model ready")

    def classify(
        self,
        evidence_text: str,
        danger_threshold: float = 0.50,
        normal_suppress_threshold: float = 0.90,
        suppress_danger_ceiling: float = 0.30,
        hypothesis_template: str = DEFAULT_HYPOTHESIS_TEMPLATE,
    ) -> dict[str, Any]:
        if not evidence_text or evidence_text.strip() == "[NO EVIDENCE]":
            return {
                "primary_event": "unknown",
                "event_scores": {},
                "dangerous_events": [],
                "normal_score": None,
                "max_danger_score": None,
                "decision": "review",
                "reason": "No usable evidence was supplied.",
            }

        # multi_label=True means labels are evaluated independently.
        result = self.classifier(
            evidence_text,
            candidate_labels=EVENT_TYPES,
            hypothesis_template=hypothesis_template,
            multi_label=True,
        )

        scores = {
            str(label): float(score)
            for label, score in zip(
                result["labels"],
                result["scores"],
            )
        }

        # Ensure every canonical event type is present in the output.
        for label in EVENT_TYPES:
            scores.setdefault(label, 0.0)

        danger_scores = {
            label: scores[label]
            for label in DANGER_EVENT_TYPES
        }

        ranked_danger = sorted(
            danger_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        primary_danger, max_danger_score = ranked_danger[0]
        normal_score = scores["normal activity"]

        dangerous_events = [
            {
                "event_type": label,
                "score": score,
            }
            for label, score in ranked_danger
            if score >= danger_threshold
        ]

        # Conservative alert/suppress logic.
        if dangerous_events:
            decision = "alert"
            primary_event = primary_danger
            reason = (
                f"{primary_danger!r} reached the danger threshold "
                f"({max_danger_score:.3f} >= {danger_threshold:.3f})."
            )

        elif (
            normal_score >= normal_suppress_threshold
            and max_danger_score < suppress_danger_ceiling
        ):
            decision = "suppress"
            primary_event = "normal activity"
            reason = (
                "Normal activity is strongly supported and all dangerous "
                "event scores are below the suppression danger ceiling."
            )

        else:
            # Uncertain cases are not silently discarded.
            decision = "review"
            primary_event = (
                primary_danger
                if max_danger_score >= normal_score
                else "normal activity"
            )
            reason = (
                "Evidence is not strong enough to safely suppress the event "
                "and no dangerous class passed the alert threshold."
            )

        ranked_all = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return {
            "primary_event": primary_event,
            "decision": decision,
            "reason": reason,

            # Multi-label dangerous events that crossed threshold.
            "dangerous_events": dangerous_events,

            # Full score table.
            "event_scores": {
                label: score
                for label, score in ranked_all
            },

            "normal_score": normal_score,
            "max_danger_score": max_danger_score,

            "thresholds": {
                "danger_alert": danger_threshold,
                "normal_suppress": normal_suppress_threshold,
                "suppress_danger_ceiling": suppress_danger_ceiling,
            },

            "model": self.model_name,
            "multi_label": True,
        }


def classify_event(
    raw_or_normalized_event: dict[str, Any],
    model_name: str = DEFAULT_MODEL,
    device: str | None = None,
    danger_threshold: float = 0.50,
    normal_suppress_threshold: float = 0.90,
    suppress_danger_ceiling: float = 0.30,
) -> dict[str, Any]:
    """
    Convenience function for the future inference pipeline.

    Loads the model, normalizes evidence if needed, classifies it,
    and returns one combined result.
    """
    evidence = _get_evidence(raw_or_normalized_event)

    classifier = FinalEventClassifier(
        model_name=model_name,
        device=device,
    )

    classification = classifier.classify(
        evidence_text=evidence["evidence_text"],
        danger_threshold=danger_threshold,
        normal_suppress_threshold=normal_suppress_threshold,
        suppress_danger_ceiling=suppress_danger_ceiling,
    )

    return {
        "evidence": evidence,
        "classification": classification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-shot DistilBERT final event classifier "
            "for normalized surveillance evidence."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Raw event JSON or normalized JSON produced by "
            "evidence_normalizer.py"
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON file",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Default: {DEFAULT_MODEL}",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="cpu or cuda[:N]. Default: auto",
    )

    parser.add_argument(
        "--danger-threshold",
        type=float,
        default=0.50,
        help=(
            "Danger score required to alert. "
            "Default is only a starting point."
        ),
    )

    parser.add_argument(
        "--normal-suppress-threshold",
        type=float,
        default=0.90,
        help=(
            "Minimum normal-activity score required for suppression. "
            "Default is only a starting point."
        ),
    )

    parser.add_argument(
        "--suppress-danger-ceiling",
        type=float,
        default=0.30,
        help=(
            "All dangerous classes must stay below this value before "
            "the event can be suppressed."
        ),
    )

    args = parser.parse_args()

    raw = _load_input(args.input)
    evidence = _get_evidence(raw)

    print("\n=== EVIDENCE SENT TO FINAL CLASSIFIER ===")
    print(evidence["evidence_text"])

    classifier = FinalEventClassifier(
        model_name=args.model,
        device=args.device,
    )

    classification = classifier.classify(
        evidence_text=evidence["evidence_text"],
        danger_threshold=args.danger_threshold,
        normal_suppress_threshold=args.normal_suppress_threshold,
        suppress_danger_ceiling=args.suppress_danger_ceiling,
    )

    print("\n=== FINAL EVENT CLASSIFICATION ===")
    print(json.dumps(classification, indent=2))

    output_payload = {
        "evidence": evidence,
        "classification": classification,
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(
                output_payload,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"\nSaved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()

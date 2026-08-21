#!/usr/bin/env python3
"""
End-to-end test using the rule-based evidence splicer.

Required files:
    evidence_normalizer.py
    final_event_classifier.py
    rule_based_evidence_splicer.py

Flow:
    raw model output
        -> normalizer
        -> DistilBERT final classifier
        -> rule-based operator caption
        -> combined result
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evidence_normalizer import normalize_event
from final_event_classifier import FinalEventClassifier
from evidence_splicer import RuleBasedEvidenceSplicer


def build_final_event_description(
    classification: dict,
) -> str:
    primary = classification.get(
        "primary_event",
        "unknown",
    )
    decision = classification.get(
        "decision",
        "review",
    )

    dangerous = classification.get(
        "dangerous_events"
    ) or []

    lines = [
        f"Primary event type: {primary}",
        f"Alert decision: {decision.upper()}",
    ]

    if dangerous:
        ranked = ", ".join(
            f"{item['event_type']} "
            f"({item['score']:.3f})"
            for item in dangerous
        )
        lines.append(
            f"Dangerous event matches: {ranked}"
        )
    else:
        normal_score = classification.get(
            "normal_score"
        )
        if normal_score is not None:
            lines.append(
                f"Normal activity score: "
                f"{normal_score:.3f}"
            )

    reason = classification.get("reason")
    if reason:
        lines.append(
            f"Reason: {reason}"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--output",
        default="full_pipeline_result.json",
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--danger-threshold",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--normal-suppress-threshold",
        type=float,
        default=0.90,
    )

    parser.add_argument(
        "--suppress-danger-ceiling",
        type=float,
        default=0.30,
    )

    args = parser.parse_args()

    with Path(args.input).open(
        "r",
        encoding="utf-8",
    ) as f:
        raw_event = json.load(f)

    total_start = time.perf_counter()

    # ------------------------------------------------------------
    # 1. Normalizer
    # ------------------------------------------------------------
    print("\n" + "=" * 72)
    print("1. EVIDENCE NORMALIZER")
    print("=" * 72)

    normalized = normalize_event(
        raw_event,
        include_confidence_in_text=True,
    )

    print("\n--- Evidence text for classifier ---")
    print(normalized["evidence_text"])

    # ------------------------------------------------------------
    # 2. Final classifier
    # ------------------------------------------------------------
    print("\n" + "=" * 72)
    print("2. FINAL EVENT CLASSIFIER")
    print("=" * 72)

    classifier = FinalEventClassifier(
        device=args.device,
    )

    classifier_start = time.perf_counter()

    classification = classifier.classify(
        evidence_text=normalized[
            "evidence_text"
        ],
        danger_threshold=args.danger_threshold,
        normal_suppress_threshold=(
            args.normal_suppress_threshold
        ),
        suppress_danger_ceiling=(
            args.suppress_danger_ceiling
        ),
    )

    classifier_latency = (
        time.perf_counter()
        - classifier_start
    )

    print(
        json.dumps(
            classification,
            indent=2,
            ensure_ascii=False,
        )
    )

    # ------------------------------------------------------------
    # 3. Rule-based splicer
    # ------------------------------------------------------------
    print("\n" + "=" * 72)
    print("3. RULE-BASED EVIDENCE SPLICER")
    print("=" * 72)

    splicer = RuleBasedEvidenceSplicer()

    splicer_start = time.perf_counter()
    splice_result = splicer.splice(
        normalized
    )
    splicer_latency = (
        time.perf_counter()
        - splicer_start
    )

    print("\nFinal operator caption:")
    print(splice_result["final_caption"])

    # ------------------------------------------------------------
    # 4. Combined output
    # ------------------------------------------------------------
    print("\n" + "=" * 72)
    print("4. COMBINED PIPELINE RESULT")
    print("=" * 72)

    final_event_description = (
        build_final_event_description(
            classification
        )
    )

    decision = classification["decision"]
    operator_visible = (
        decision in ("alert", "review")
    )

    combined = {
        "normalized_evidence": normalized[
            "structured_evidence"
        ],
        "classifier_evidence_text": normalized[
            "evidence_text"
        ],
        "classification": classification,
        "final_event_description": (
            final_event_description
        ),
        "final_caption": splice_result[
            "final_caption"
        ],
        "splicer_method": "rule_based",
        "operator_action": {
            "decision": decision,
            "operator_visible": (
                operator_visible
            ),
            "primary_event": classification[
                "primary_event"
            ],
            "caption": (
                splice_result[
                    "final_caption"
                ]
                if operator_visible
                else None
            ),
        },
        "timing_seconds": {
            "classifier": classifier_latency,
            "splicer": splicer_latency,
            "total": (
                time.perf_counter()
                - total_start
            ),
        },
    }

    print("\nFINAL EVENT DESCRIPTION:")
    print(final_event_description)

    print("\nFINAL OPERATOR CAPTION:")
    print(splice_result["final_caption"])

    output_path = Path(args.output)

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            combined,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\nFull result saved to: "
        f"{output_path.resolve()}"
    )


if __name__ == "__main__":
    main()

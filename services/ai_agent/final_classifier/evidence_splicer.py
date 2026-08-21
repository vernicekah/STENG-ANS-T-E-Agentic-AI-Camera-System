#!/usr/bin/env python3
"""
Rule-based evidence splicer for the surveillance pipeline.

This file replaces the T5/FLAN-T5 splicer.

Pipeline:
    raw model outputs
        -> evidence_normalizer.py
        -> final_event_classifier.py
        -> rule_based_evidence_splicer.py
        -> operator-facing caption

Design goals:
- NO generative model
- NO hallucination from the splicer
- Preserve all available evidence
- Work when some models were not called
- Preserve the exact InternVL3 caption
- Preserve the exact Whisper transcript
- Deduplicate repeated labels for readability
- Do not infer relationships that were not explicitly provided
- Keep model source/confidence in structured JSON, but omit them from the caption
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .evidence_normalizer import normalize_event


def load_json(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_normalized_event(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Accept either:
      1. raw engine outputs
      2. evidence_normalizer.py output
    """
    structured = raw.get("structured_evidence")

    if isinstance(structured, dict):
        return {
            "structured_evidence": structured,
            "evidence_text": raw.get("evidence_text"),
        }

    return normalize_event(
        raw,
        include_confidence_in_text=True,
    )


def dedupe_labels(
    items: list[dict[str, Any]] | None,
) -> list[str]:
    """
    Deduplicate labels only for the operator-facing caption.

    Structured evidence still preserves separate source-model results.
    """
    labels: list[str] = []
    seen: set[str] = set()

    for item in items or []:
        label = str(item.get("label") or "").strip()
        if not label:
            continue

        key = label.casefold()
        if key in seen:
            continue

        seen.add(key)
        labels.append(label)

    return labels


def natural_join(items: list[str]) -> str:
    if not items:
        return ""

    if len(items) == 1:
        return items[0]

    if len(items) == 2:
        return f"{items[0]} and {items[1]}"

    return ", ".join(items[:-1]) + f", and {items[-1]}"


def ensure_sentence(text: str) -> str:
    text = str(text or "").strip()

    if not text:
        return ""

    if text[-1] not in ".!?":
        text += "."

    return text


def build_rule_based_caption(
    structured: dict[str, Any] | None,
) -> str:
    """
    Build a detailed, deterministic operator caption.

    The structure remains evidence-preserving, but the wording is more natural.
    No new relationships are inferred between separate pieces of evidence.
    """
    if not structured:
        return "No usable event evidence was available."

    sentences: list[str] = []

    # ------------------------------------------------------------
    # Visual scene from InternVL3
    # ------------------------------------------------------------
    visual = structured.get("visual") or {}
    visual_caption = str(
        visual.get("caption") or ""
    ).strip()

    if visual_caption:
        sentences.append(
            ensure_sentence(visual_caption)
        )

    # ------------------------------------------------------------
    # Objects
    # ------------------------------------------------------------
    objects = dedupe_labels(
        structured.get("objects") or []
    )

    if objects:
        if len(objects) == 1:
            sentences.append(
                f"The scene also contains {objects[0]}."
            )
        else:
            sentences.append(
                "The scene also contains "
                + natural_join(objects)
                + "."
            )

    # ------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------
    actions = dedupe_labels(
        structured.get("actions") or []
    )

    if actions:
        if len(actions) == 1:
            sentences.append(
                f"The observed activity includes {actions[0]}."
            )
        else:
            sentences.append(
                "The observed activity includes "
                + natural_join(actions)
                + "."
            )

    # ------------------------------------------------------------
    # Audio
    # ------------------------------------------------------------
    audio = dedupe_labels(
        structured.get("audio") or []
    )

    if audio:
        if len(audio) == 1:
            sentences.append(
                f"The audio also contains {audio[0]}."
            )
        else:
            sentences.append(
                "The audio also contains "
                + natural_join(audio)
                + "."
            )

    # ------------------------------------------------------------
    # Speech
    # ------------------------------------------------------------
    speech = structured.get("speech") or {}

    transcript = str(
        speech.get("transcript") or ""
    ).strip()

    if transcript:
        sentences.append(
            f'The captured speech says, "{transcript}"'
        )

    semantic_tags = dedupe_labels(
        speech.get("semantic_tags") or []
    )

    if semantic_tags:
        if len(semantic_tags) == 1:
            sentences.append(
                "The speech is interpreted as "
                + semantic_tags[0]
                + "."
            )
        else:
            sentences.append(
                "The speech is interpreted as "
                + natural_join(semantic_tags)
                + "."
            )

    if not sentences:
        return "No usable event evidence was available."

    return " ".join(sentences)


class RuleBasedEvidenceSplicer:
    """
    Drop-in replacement for the previous EvidenceSplicer.

    Instantiate once and call .splice(...) for each event.
    """

    def __init__(self) -> None:
        print("[evidence_splicer] rule-based splicer ready")

    def splice(
        self,
        raw_or_normalized_event: dict[str, Any],
    ) -> dict[str, Any]:

        normalized = get_normalized_event(
            raw_or_normalized_event
        )

        structured = normalized.get(
            "structured_evidence"
        )

        caption = build_rule_based_caption(
            structured
        )

        return {
            "final_caption": caption,
            "method": "rule_based",
            "generation_used": False,
            "fallback_used": False,
            "structured_evidence": structured,
            "evidence_text": normalized.get(
                "evidence_text"
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a deterministic operator caption "
            "from normalized surveillance evidence."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Raw model-output JSON or normalized JSON "
            "from evidence_normalizer.py"
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path",
    )

    args = parser.parse_args()

    raw = load_json(args.input)

    normalized = get_normalized_event(raw)

    splicer = RuleBasedEvidenceSplicer()

    result = splicer.splice(normalized)

    print("\n=== FINAL RULE-BASED EVENT CAPTION ===")
    print(result["final_caption"])

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                result,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"\nSaved to: "
            f"{output_path.resolve()}"
        )


if __name__ == "__main__":
    main()

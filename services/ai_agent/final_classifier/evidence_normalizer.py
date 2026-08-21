#!/usr/bin/env python3
"""
Evidence normalizer for the agentic surveillance pipeline.

Supported optional model outputs:
- InternVL3 caption
- YOLOE object tags
- DINO-YOLO Fusion object tags
- XCLIP action tags
- VideoMAE action tags
- YAMNet audio tags
- Whisper transcript
- DistilBERT speech-semantic tags

Important behavior:
- Every model output is optional.
- Missing / None / empty outputs are accepted.
- InternVL3 keeps its caption text unchanged EXCEPT that one outer
  <description> ... </description> pair is removed if present.
- The normalizer does not infer event types or create new evidence.
- Source model and confidence are preserved where available.
- XCLIP and VideoMAE agreement is preserved as two separate evidence items.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def clean_text(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()
    return text or None


def strip_internvl_description_tags(text: Any) -> str | None:
    """
    Remove ONLY one outer <description>...</description> wrapper.

    Examples:
        <description>A person is walking.</description>
            -> A person is walking.

        <description>
        A person is walking.
        </description>
            -> A person is walking.

        A person is walking.
            -> A person is walking.

    Other XML/text inside the caption is not modified.
    """
    text = clean_text(text)
    if text is None:
        return None

    match = re.fullmatch(
        r"\s*<description>\s*(.*?)\s*</description>\s*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if match:
        return match.group(1).strip()

    return text


def first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value not in (None, "", [], {}):
                return value
    return None


def as_items(value: Any) -> list[Any]:
    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        return list(value)

    if isinstance(value, dict):
        # Common wrapper shapes returned by model engines.
        for key in (
            "detections",
            "predictions",
            "results",
            "outputs",
            "labels",
            "tags",
            "classes",
            "items",
        ):
            nested = value.get(key)
            if isinstance(nested, (list, tuple, set)):
                return list(nested)

        return [value]

    return [value]


def extract_label(item: Any) -> str | None:
    if item is None:
        return None

    if isinstance(item, str):
        return clean_text(item)

    if isinstance(item, dict):
        for key in (
            "label",
            "class_name",
            "class",
            "name",
            "tag",
            "prediction",
            "category",
            "event_type",
        ):
            if key in item and item[key] is not None:
                return clean_text(item[key])

        # Accept simple {"fight": 0.91} style output.
        if len(item) == 1:
            only_key = next(iter(item.keys()))
            return clean_text(only_key)

    return clean_text(item)


def extract_confidence(item: Any) -> float | None:
    if not isinstance(item, dict):
        return None

    for key in (
        "confidence",
        "score",
        "probability",
        "prob",
        "similarity",
    ):
        if key not in item or item[key] is None:
            continue

        try:
            return float(item[key])
        except (TypeError, ValueError):
            return None

    # Accept {"fight": 0.91}
    if len(item) == 1:
        only_value = next(iter(item.values()))
        try:
            return float(only_value)
        except (TypeError, ValueError):
            pass

    return None


def normalize_tag_items(
    raw_value: Any,
    source: str,
) -> list[dict[str, Any]]:
    """
    Normalize object/action/audio/semantic tags to:
        {
          "label": "...",
          "confidence": 0.91 or null,
          "source": "..."
        }

    Exact duplicates from the SAME source are removed.
    Duplicate labels from DIFFERENT sources are deliberately preserved.
    """
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float | None]] = set()

    for item in as_items(raw_value):
        label = extract_label(item)
        if not label:
            continue

        confidence = extract_confidence(item)

        dedupe_key = (
            source,
            label.casefold(),
            None if confidence is None else round(confidence, 6),
        )

        if dedupe_key in seen:
            continue

        seen.add(dedupe_key)

        normalized.append(
            {
                "label": label,
                "confidence": confidence,
                "source": source,
            }
        )

    return normalized


def extract_text_output(raw_value: Any, *possible_keys: str) -> str | None:
    """
    Extract a text result from either:
      - a plain string
      - {"text": "..."}
      - {"caption": "..."}
      - nested {"outputs": {"text": "..."}}
    """
    if raw_value is None:
        return None

    if isinstance(raw_value, str):
        return clean_text(raw_value)

    if isinstance(raw_value, dict):
        for key in possible_keys:
            if key in raw_value and raw_value[key] is not None:
                return clean_text(raw_value[key])

        outputs = raw_value.get("outputs")
        if isinstance(outputs, dict):
            for key in possible_keys:
                if key in outputs and outputs[key] is not None:
                    return clean_text(outputs[key])

    return clean_text(raw_value)


# ---------------------------------------------------------------------------
# Evidence normalization
# ---------------------------------------------------------------------------

def normalize_evidence(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Convert all currently supported model outputs into one stable schema.

    All input fields are optional.
    """

    # ------------------------------------------------------------------
    # InternVL3
    # ------------------------------------------------------------------
    raw_internvl = first_present(
        raw,
        "internvl3",
        "internvl",
        "internvl3_output",
        "internvl_output",
        "internvl3_caption",
        "internvl_caption",
        "visual_caption",
    )

    internvl_caption = extract_text_output(
        raw_internvl,
        "text",
        "caption",
        "description",
    )

    internvl_caption = strip_internvl_description_tags(internvl_caption)

    # ------------------------------------------------------------------
    # Object detection
    # ------------------------------------------------------------------
    yoloe_raw = first_present(
        raw,
        "yoloe",
        "yoloe_output",
        "yoloe_object_tags",
        "yoloe_tags",
    )

    fusion_raw = first_present(
        raw,
        "dino_yolo_fusion",
        "dino_yolo_fusion_output",
        "dino_yolo_fusion_object_tags",
        "dino_yolo_fusion_tags",
        "fusion",
        "fusion_output",
        "fusion_object_tags",
    )

    objects = []
    objects.extend(normalize_tag_items(yoloe_raw, "yoloe"))
    objects.extend(normalize_tag_items(fusion_raw, "dino_yolo_fusion"))

    # ------------------------------------------------------------------
    # Action recognition
    # ------------------------------------------------------------------
    xclip_raw = first_present(
        raw,
        "xclip",
        "xclip_output",
        "xclip_action_tags",
        "xclip_tags",
    )

    videomae_raw = first_present(
        raw,
        "videomae",
        "videomae_output",
        "videomae_action_tags",
        "videomae_tags",
    )

    actions = []
    actions.extend(normalize_tag_items(xclip_raw, "xclip"))
    actions.extend(normalize_tag_items(videomae_raw, "videomae"))

    # ------------------------------------------------------------------
    # Audio
    # ------------------------------------------------------------------
    yamnet_raw = first_present(
        raw,
        "yamnet",
        "yamnet_output",
        "yamnet_audio_tags",
        "yamnet_tags",
        "audio_tags",
    )

    audio = normalize_tag_items(yamnet_raw, "yamnet")

    # ------------------------------------------------------------------
    # Whisper
    # ------------------------------------------------------------------
    whisper_raw = first_present(
        raw,
        "whisper",
        "whisper_output",
        "whisper_transcript",
        "speech_transcript",
        "transcript",
    )

    whisper_transcript = extract_text_output(
        whisper_raw,
        "text",
        "transcript",
    )

    # ------------------------------------------------------------------
    # DistilBERT speech semantics
    # ------------------------------------------------------------------
    distilbert_raw = first_present(
        raw,
        "distilbert",
        "distilbert_output",
        "distilbert_tags",
        "distilbert_labels",
        "distilbert_label",
        "speech_semantic_tags",
    )

    semantic_tags = normalize_tag_items(
        distilbert_raw,
        "distilbert",
    )

    normalized = {
        "visual": {
            "caption": internvl_caption,
            "source": "internvl3" if internvl_caption else None,
        },

        "objects": objects,

        "actions": actions,

        "audio": audio,

        "speech": {
            "transcript": whisper_transcript,
            "transcript_source": (
                "whisper" if whisper_transcript else None
            ),
            "semantic_tags": semantic_tags,
        },
    }

    return normalized


# ---------------------------------------------------------------------------
# Text representation for T5 / final event classifier
# ---------------------------------------------------------------------------

def evidence_to_text(
    normalized: dict[str, Any],
    include_confidence: bool = True,
) -> str:
    """
    Deterministically render normalized evidence as text.

    No inference or summarization happens here.
    """

    sections: list[str] = []

    visual = normalized.get("visual", {})
    caption = visual.get("caption")

    if caption:
        sections.append(
            "[VISUAL]\n"
            f"{caption}"
        )

    objects = normalized.get("objects", [])
    if objects:
        lines = []
        for item in objects:
            line = f"{item['source']}: {item['label']}"

            if include_confidence and item.get("confidence") is not None:
                line += f" ({item['confidence']:.3f})"

            lines.append(line)

        sections.append(
            "[OBJECTS]\n" + "\n".join(lines)
        )

    actions = normalized.get("actions", [])
    if actions:
        lines = []
        for item in actions:
            line = f"{item['source']}: {item['label']}"

            if include_confidence and item.get("confidence") is not None:
                line += f" ({item['confidence']:.3f})"

            lines.append(line)

        sections.append(
            "[ACTIONS]\n" + "\n".join(lines)
        )

    audio = normalized.get("audio", [])
    if audio:
        lines = []
        for item in audio:
            line = f"{item['source']}: {item['label']}"

            if include_confidence and item.get("confidence") is not None:
                line += f" ({item['confidence']:.3f})"

            lines.append(line)

        sections.append(
            "[AUDIO]\n" + "\n".join(lines)
        )

    speech = normalized.get("speech", {})
    transcript = speech.get("transcript")

    if transcript:
        sections.append(
            "[SPEECH]\n"
            f"{transcript}"
        )

    semantic_tags = speech.get("semantic_tags", [])
    if semantic_tags:
        lines = []

        for item in semantic_tags:
            line = f"{item['source']}: {item['label']}"

            if include_confidence and item.get("confidence") is not None:
                line += f" ({item['confidence']:.3f})"

            lines.append(line)

        sections.append(
            "[SPEECH SEMANTICS]\n" + "\n".join(lines)
        )

    if not sections:
        return "[NO EVIDENCE]"

    return "\n\n".join(sections)


def normalize_event(
    raw: dict[str, Any],
    include_confidence_in_text: bool = True,
) -> dict[str, Any]:
    """
    Convenience function used by the future pipeline.

    Returns both:
      - structured normalized JSON
      - deterministic text for the classifier / T5
    """
    structured = normalize_evidence(raw)

    return {
        "structured_evidence": structured,
        "evidence_text": evidence_to_text(
            structured,
            include_confidence=include_confidence_in_text,
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize surveillance model evidence."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw event JSON",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path",
    )

    parser.add_argument(
        "--no-confidence-text",
        action="store_true",
        help=(
            "Keep confidences in structured JSON but exclude them "
            "from the text representation."
        ),
    )

    args = parser.parse_args()

    with Path(args.input).open("r", encoding="utf-8") as f:
        raw = json.load(f)

    result = normalize_event(
        raw,
        include_confidence_in_text=not args.no_confidence_text,
    )

    print("\n=== STRUCTURED EVIDENCE ===")
    print(
        json.dumps(
            result["structured_evidence"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n=== EVIDENCE TEXT ===")
    print(result["evidence_text"])

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(
                result,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"\nSaved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()

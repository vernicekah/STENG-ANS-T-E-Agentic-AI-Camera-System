#!/usr/bin/env python3
"""
Final zero-shot DistilBERT event classifier for the surveillance pipeline.

This version is designed for ALL of the current evidence sources:

    InternVL3                  -> visual caption
    YOLOE                      -> object labels
    DINO-YOLO Fusion           -> object labels
    XCLIP                      -> action labels
    VideoMAE                   -> action labels
    YAMNet                     -> audio labels
    DistilBERT speech model    -> speech semantic tags

Whisper transcript is intentionally NOT passed to the final classifier.
If a Whisper transcript exists in the input, it is ignored here.

Any model may be absent because the model-calling agent does not necessarily
call every specialist for every event.

Input may be:
    1. raw model outputs accepted by evidence_normalizer.py, or
    2. evidence_normalizer.py output containing structured_evidence.

Canonical event types:
    - arson
    - fighting
    - vehicle accident
    - shooting
    - abuse
    - explosion
    - assault
    - normal activity

The classifier is multi-label. More than one dangerous event may be supported.

Conservative decision logic:
    - any dangerous class >= danger threshold -> ALERT
    - very strong normal + all danger scores low -> SUPPRESS
    - otherwise -> REVIEW

IMPORTANT:
Zero-shot NLI scores are model scores, not calibrated probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import pipeline

from .evidence_normalizer import normalize_event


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
    label
    for label in EVENT_TYPES
    if label != "normal activity"
]

# Instead of asking the NLI model whether an event merely "involves abuse" or
# "involves shooting", each label is described as a concrete surveillance event.
# The descriptions are used as zero-shot candidate labels.
EVENT_HYPOTHESES = {
    "arson": (
        "a person deliberately setting a fire, intentionally igniting "
        "something, or carrying out an arson attack"
    ),
    "fighting": (
        "two or more people physically fighting, punching, kicking, "
        "or attacking each other"
    ),
    "vehicle accident": (
        "a vehicle collision, crash, rollover, or traffic accident occurring"
    ),
    "shooting": (
        "a person firing a gun, gunfire occurring, or a shooting incident"
    ),
    "abuse": (
        "a person being physically or verbally mistreated, harmed, "
        "threatened, or abused by another person"
    ),
    "explosion": (
        "an explosion, blast, or detonation occurring"
    ),
    "assault": (
        "a person physically attacking or intentionally harming another person"
    ),
    "normal activity": (
        "ordinary non-dangerous everyday activity with no emergency, "
        "violence, attack, fire, crash, or explosion"
    ),
}

HYPOTHESIS_TO_EVENT = {
    hypothesis: event_type
    for event_type, hypothesis in EVENT_HYPOTHESES.items()
}

# Per-class alert thresholds. Broad/ambiguous classes such as abuse are held to
# a higher standard than more concrete action classes.
BASE_EVENT_THRESHOLDS = {
    "arson": 0.75,
    "fighting": 0.70,
    "vehicle accident": 0.75,
    "shooting": 0.70,
    "abuse": 0.80,
    "explosion": 0.75,
    "assault": 0.75,
}

# Evidence-strength gate:
#   InternVL only       -> at least 0.85
#   + one specialist    -> at least 0.75
#   + 2+ specialists    -> at least 0.65
#
# The effective alert threshold is the MAX of:
#   per-class threshold,
#   evidence-strength threshold,
#   command-line/global danger floor.
EVIDENCE_STRENGTH_THRESHOLDS = {
    0: 0.85,
    1: 0.75,
    2: 0.65,
}

# Scores that are close to, but below, the effective alert threshold are sent
# to REVIEW rather than silently suppressed.
REVIEW_MARGIN = 0.20

DEFAULT_HYPOTHESIS_TEMPLATE = (
    "This surveillance footage shows {}."
)


def _normalise_match_text(value: Any) -> str:
    text = str(value or "").casefold()
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split())


def _labels_from_items(items: list[dict[str, Any]] | None) -> list[str]:
    labels = []
    for item in items or []:
        label = _normalise_match_text(item.get("label"))
        if label:
            labels.append(label)
    return labels


def _collect_evidence_profile(
    structured: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Summarize which evidence sources actually contributed usable evidence.

    InternVL is treated as the base evidence source. Every non-InternVL source
    with at least one normalized tag counts as one specialist source.
    """
    structured = structured or {}

    visual = structured.get("visual") or {}
    caption = _normalise_match_text(
        visual.get("caption")
    )

    objects_raw = structured.get("objects") or []
    actions_raw = structured.get("actions") or []
    audio_raw = structured.get("audio") or []

    speech = structured.get("speech") or {}
    speech_semantics_raw = (
        speech.get("semantic_tags") or []
    )

    objects = _labels_from_items(objects_raw)
    actions = _labels_from_items(actions_raw)
    audio = _labels_from_items(audio_raw)
    speech_semantics = _labels_from_items(
        speech_semantics_raw
    )

    specialist_sources: set[str] = set()

    for group in (
        objects_raw,
        actions_raw,
        audio_raw,
        speech_semantics_raw,
    ):
        for item in group:
            source = _normalise_match_text(
                item.get("source")
            )
            if source and source != "internvl3":
                specialist_sources.add(source)

    specialist_count = len(specialist_sources)

    if specialist_count <= 0:
        evidence_level = "internvl_only"
        evidence_gate = (
            EVIDENCE_STRENGTH_THRESHOLDS[0]
        )
    elif specialist_count == 1:
        evidence_level = "one_specialist"
        evidence_gate = (
            EVIDENCE_STRENGTH_THRESHOLDS[1]
        )
    else:
        evidence_level = "multiple_specialists"
        evidence_gate = (
            EVIDENCE_STRENGTH_THRESHOLDS[2]
        )

    return {
        "caption": caption,
        "objects": objects,
        "actions": actions,
        "audio": audio,
        "speech_semantics": speech_semantics,
        "specialist_sources": sorted(
            specialist_sources
        ),
        "specialist_count": specialist_count,
        "evidence_level": evidence_level,
        "evidence_gate": evidence_gate,
    }


def _contains_any(
    text: str,
    phrases: tuple[str, ...],
) -> list[str]:
    matches = []

    for phrase in phrases:
        phrase_norm = _normalise_match_text(
            phrase
        )
        if phrase_norm and phrase_norm in text:
            matches.append(phrase_norm)

    return matches


def _matching_labels(
    labels: list[str],
    phrases: tuple[str, ...],
) -> list[str]:
    matches = []

    for label in labels:
        for phrase in phrases:
            phrase_norm = _normalise_match_text(
                phrase
            )
            if (
                label == phrase_norm
                or phrase_norm in label
            ):
                matches.append(label)
                break

    return sorted(set(matches))


def _corroborate_event(
    event_type: str,
    profile: dict[str, Any],
) -> dict[str, Any]:
    """
    Check whether the actual normalized evidence explicitly supports a danger
    class. This is intentionally rule-based and conservative.

    A high DistilBERT score by itself is not enough to ALERT when the evidence
    contains no event-specific support.
    """
    caption = profile["caption"]
    objects = profile["objects"]
    actions = profile["actions"]
    audio = profile["audio"]
    speech = profile["speech_semantics"]

    reasons: list[str] = []

    caption_phrases = {
        "arson": (
            "arson",
            "setting fire",
            "set fire",
            "sets fire",
            "lighting a fire",
            "lighting fire",
            "deliberately burning",
            "intentionally burning",
            "incendiary",
        ),
        "fighting": (
            "fighting",
            "physical fight",
            "physical altercation",
            "punching",
            "kicking each other",
            "attacking each other",
            "brawl",
        ),
        "vehicle accident": (
            "vehicle collision",
            "car collision",
            "car crash",
            "vehicle crash",
            "crashed",
            "traffic accident",
            "vehicle accident",
            "rollover",
            "rolled over",
            "overturned vehicle",
        ),
        "shooting": (
            "firing a gun",
            "fires a gun",
            "shooting",
            "gunfire",
            "gun being fired",
            "discharging a firearm",
        ),
        "abuse": (
            "being abused",
            "physical abuse",
            "verbal abuse",
            "mistreated",
            "beating",
            "hitting another person",
            "threatening another person",
            "harassing",
        ),
        "explosion": (
            "explosion",
            "blast",
            "detonation",
            "detonating",
        ),
        "assault": (
            "assault",
            "attacking another person",
            "physically attacking",
            "hitting another person",
            "striking another person",
            "punching another person",
            "kicking another person",
        ),
    }

    action_support = {
        "arson": (
            "lighting fire",
            "throwing incendiary object",
        ),
        "fighting": (
            "punching",
            "kicking",
            "striking with object",
            "knocking down",
        ),
        "vehicle accident": (
            "vehicle collision",
            "vehicle rollover",
        ),
        "shooting": (
            "firing gun",
        ),
        "abuse": (
            "punching",
            "kicking",
            "striking with object",
            "dragging",
            "restraining",
            "knocking down",
        ),
        "explosion": (
            "explosion occurring",
        ),
        "assault": (
            "punching",
            "kicking",
            "striking with object",
            "knocking down",
            "dragging",
        ),
    }

    audio_support = {
        "shooting": (
            "gunshot",
            "gunfire",
        ),
        "explosion": (
            "explosion",
            "blast",
        ),
    }

    speech_support = {
        "abuse": (
            "threatening speech",
            "abusive speech",
            "aggressive speech",
            "verbal abuse",
            "harassment",
        ),
        "assault": (
            "threatening speech",
        ),
    }

    caption_matches = _contains_any(
        caption,
        caption_phrases.get(
            event_type,
            (),
        ),
    )
    if caption_matches:
        reasons.append(
            "InternVL caption: "
            + ", ".join(caption_matches)
        )

    action_matches = _matching_labels(
        actions,
        action_support.get(
            event_type,
            (),
        ),
    )
    if action_matches:
        reasons.append(
            "action evidence: "
            + ", ".join(action_matches)
        )

    audio_matches = _matching_labels(
        audio,
        audio_support.get(
            event_type,
            (),
        ),
    )
    if audio_matches:
        reasons.append(
            "audio evidence: "
            + ", ".join(audio_matches)
        )

    speech_matches = _matching_labels(
        speech,
        speech_support.get(
            event_type,
            (),
        ),
    )
    if speech_matches:
        reasons.append(
            "speech-semantic evidence: "
            + ", ".join(speech_matches)
        )

    # Deliberate-fire object combination can support arson, but "fire" alone
    # does not prove arson.
    if event_type == "arson":
        object_set = set(objects)
        if (
            "fire" in object_set
            and (
                "lighter" in object_set
                or "gas can" in object_set
            )
        ):
            reasons.append(
                "object combination: fire with ignition/fuel object"
            )

    return {
        "supported": bool(reasons),
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Input / evidence preparation
# ---------------------------------------------------------------------------

def _load_input(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalise_if_needed(
    raw: dict[str, Any],
) -> dict[str, Any]:
    """
    Return normalized structured evidence.

    If the caller already supplied structured_evidence, reuse it directly.
    Otherwise use evidence_normalizer.py.
    """
    structured = raw.get("structured_evidence")

    if isinstance(structured, dict):
        return {
            "structured_evidence": structured,
        }

    normalised = normalize_event(
        raw,
        include_confidence_in_text=True,
    )

    return {
        "structured_evidence": normalised.get(
            "structured_evidence"
        ),
    }


def _format_tag(
    item: dict[str, Any],
    include_confidence: bool,
) -> str | None:
    label = str(item.get("label") or "").strip()
    source = str(item.get("source") or "").strip()
    confidence = item.get("confidence")

    if not label:
        return None

    if source:
        text = f"{source}: {label}"
    else:
        text = label

    if (
        include_confidence
        and confidence is not None
    ):
        try:
            text += f" ({float(confidence):.3f})"
        except (TypeError, ValueError):
            pass

    return text


def _format_group(
    items: list[dict[str, Any]] | None,
    include_confidence: bool,
) -> list[str]:
    """
    Keep source-specific duplicates because agreement between different
    specialists can be useful evidence.

    Exact duplicates from the same source are removed.
    """
    lines: list[str] = []
    seen: set[tuple[str, str]] = set()

    for item in items or []:
        label = str(item.get("label") or "").strip()
        source = str(item.get("source") or "").strip()

        if not label:
            continue

        key = (
            source.casefold(),
            label.casefold(),
        )

        if key in seen:
            continue

        seen.add(key)

        formatted = _format_tag(
            item,
            include_confidence=include_confidence,
        )

        if formatted:
            lines.append(formatted)

    return lines


def build_classifier_evidence(
    structured: dict[str, Any] | None,
    include_confidence: bool = True,
) -> str:
    """
    Convert normalized structured evidence into DistilBERT input text.

    Included:
      - InternVL3 visual caption
      - YOLOE / DINO-YOLO object labels
      - XCLIP / VideoMAE action labels
      - YAMNet audio labels
      - DistilBERT speech semantic tags

    Explicitly excluded:
      - Whisper transcript

    Missing sections are simply omitted.
    """
    if not structured:
        return "[NO EVIDENCE]"

    sections: list[str] = []

    # ------------------------------------------------------------
    # InternVL3 visual evidence
    # ------------------------------------------------------------
    visual = structured.get("visual") or {}
    caption = str(
        visual.get("caption") or ""
    ).strip()

    if caption:
        sections.append(
            "[VISUAL]\n" + caption
        )

    # ------------------------------------------------------------
    # Object evidence: YOLOE / DINO-YOLO Fusion
    # ------------------------------------------------------------
    object_lines = _format_group(
        structured.get("objects") or [],
        include_confidence=include_confidence,
    )

    if object_lines:
        sections.append(
            "[OBJECTS]\n"
            + "\n".join(object_lines)
        )

    # ------------------------------------------------------------
    # Action evidence: XCLIP / VideoMAE
    # ------------------------------------------------------------
    action_lines = _format_group(
        structured.get("actions") or [],
        include_confidence=include_confidence,
    )

    if action_lines:
        sections.append(
            "[ACTIONS]\n"
            + "\n".join(action_lines)
        )

    # ------------------------------------------------------------
    # Audio evidence: YAMNet
    # ------------------------------------------------------------
    audio_lines = _format_group(
        structured.get("audio") or [],
        include_confidence=include_confidence,
    )

    if audio_lines:
        sections.append(
            "[AUDIO]\n"
            + "\n".join(audio_lines)
        )

    # ------------------------------------------------------------
    # Speech semantics ONLY.
    #
    # Deliberately ignore:
    #     speech["transcript"]
    #
    # The final classifier receives the output tags from the transcript-
    # specific DistilBERT speech classifier instead.
    # ------------------------------------------------------------
    speech = structured.get("speech") or {}

    semantic_lines = _format_group(
        speech.get("semantic_tags") or [],
        include_confidence=include_confidence,
    )

    if semantic_lines:
        sections.append(
            "[SPEECH SEMANTICS]\n"
            + "\n".join(semantic_lines)
        )

    if not sections:
        return "[NO EVIDENCE]"

    return "\n\n".join(sections)


def prepare_classifier_input(
    raw_or_normalized_event: dict[str, Any],
    include_confidence: bool = True,
) -> dict[str, Any]:
    """
    Public helper used by the live pipeline.

    Returns:
        {
            "structured_evidence": ...,
            "classifier_evidence_text": ...
        }
    """
    normalised = _normalise_if_needed(
        raw_or_normalized_event
    )

    structured = normalised.get(
        "structured_evidence"
    )

    evidence_text = build_classifier_evidence(
        structured,
        include_confidence=include_confidence,
    )

    return {
        "structured_evidence": structured,
        "classifier_evidence_text": evidence_text,
    }


# ---------------------------------------------------------------------------
# Zero-shot DistilBERT final classifier
# ---------------------------------------------------------------------------

class FinalEventClassifier:
    """
    Evidence-aware zero-shot DistilBERT classifier.

    Improvements over the original version:
      1. Concrete per-event zero-shot hypotheses.
      2. Per-class alert thresholds.
      3. Higher thresholds when only InternVL evidence is available.
      4. Event-specific corroboration before ALERT.
      5. REVIEW band for near-threshold or uncorroborated danger predictions.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        include_confidence: bool = True,
    ):
        self.model_name = model_name
        self.include_confidence = (
            include_confidence
        )

        if device is None:
            device = (
                "cuda:0"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device_name = device

        if device == "cpu":
            pipeline_device = -1

        elif device.startswith("cuda"):
            if ":" in device:
                pipeline_device = int(
                    device.split(":", 1)[1]
                )
            else:
                pipeline_device = 0

        else:
            raise ValueError(
                "Supported devices are cpu or cuda[:N]."
            )

        print(
            f"[event_classifier] loading "
            f"{self.model_name} on "
            f"{self.device_name}..."
        )

        self.classifier = pipeline(
            task="zero-shot-classification",
            model=self.model_name,
            device=pipeline_device,
        )

        print(
            "[event_classifier] model ready"
        )

    def _run_zero_shot(
        self,
        evidence_text: str,
        hypothesis_template: str,
    ) -> dict[str, float]:
        """
        Run the NLI model against concrete event descriptions and map the
        returned description labels back to the canonical event names.
        """
        candidate_hypotheses = [
            EVENT_HYPOTHESES[event_type]
            for event_type in EVENT_TYPES
        ]

        result = self.classifier(
            evidence_text,
            candidate_labels=(
                candidate_hypotheses
            ),
            hypothesis_template=(
                hypothesis_template
            ),
            multi_label=True,
        )

        scores: dict[str, float] = {
            event_type: 0.0
            for event_type in EVENT_TYPES
        }

        for returned_label, score in zip(
            result["labels"],
            result["scores"],
        ):
            returned_label = str(
                returned_label
            )

            event_type = (
                HYPOTHESIS_TO_EVENT.get(
                    returned_label
                )
            )

            # Defensive fallback in case a transformers version normalizes
            # whitespace or punctuation in returned candidate labels.
            if event_type is None:
                returned_norm = (
                    _normalise_match_text(
                        returned_label
                    )
                )

                for candidate_event, hypothesis in (
                    EVENT_HYPOTHESES.items()
                ):
                    if (
                        _normalise_match_text(
                            hypothesis
                        )
                        == returned_norm
                    ):
                        event_type = (
                            candidate_event
                        )
                        break

            if event_type is not None:
                scores[event_type] = float(
                    score
                )

        return scores

    def classify_text(
        self,
        evidence_text: str,
        structured_evidence: dict[str, Any] | None = None,
        danger_threshold: float = 0.50,
        normal_suppress_threshold: float = 0.90,
        suppress_danger_ceiling: float = 0.30,
        hypothesis_template: str = DEFAULT_HYPOTHESIS_TEMPLATE,
    ) -> dict[str, Any]:

        if (
            not evidence_text
            or evidence_text.strip()
            == "[NO EVIDENCE]"
        ):
            return {
                "primary_event": "unknown",
                "decision": "review",
                "reason": (
                    "No usable evidence was supplied."
                ),
                "dangerous_events": [],
                "review_candidates": [],
                "event_scores": {},
                "normal_score": None,
                "max_danger_score": None,
                "evidence_profile": {
                    "specialist_sources": [],
                    "specialist_count": 0,
                    "evidence_level": (
                        "no_evidence"
                    ),
                },
                "event_assessments": {},
                "thresholds": {
                    "global_danger_floor": (
                        danger_threshold
                    ),
                    "base_event_thresholds": (
                        BASE_EVENT_THRESHOLDS
                    ),
                    "normal_suppress": (
                        normal_suppress_threshold
                    ),
                    "suppress_danger_ceiling": (
                        suppress_danger_ceiling
                    ),
                },
                "model": self.model_name,
                "multi_label": True,
            }

        scores = self._run_zero_shot(
            evidence_text=evidence_text,
            hypothesis_template=(
                hypothesis_template
            ),
        )

        profile = _collect_evidence_profile(
            structured_evidence
        )

        evidence_gate = float(
            profile["evidence_gate"]
        )

        event_assessments: dict[
            str,
            dict[str, Any],
        ] = {}

        alert_candidates = []
        review_candidates = []

        for event_type in DANGER_EVENT_TYPES:
            score = float(scores[event_type])

            base_threshold = float(
                BASE_EVENT_THRESHOLDS[
                    event_type
                ]
            )

            effective_threshold = max(
                base_threshold,
                evidence_gate,
                float(danger_threshold),
            )

            review_threshold = max(
                0.0,
                effective_threshold
                - REVIEW_MARGIN,
            )

            corroboration = (
                _corroborate_event(
                    event_type,
                    profile,
                )
            )

            assessment = {
                "event_type": event_type,
                "score": score,
                "base_threshold": (
                    base_threshold
                ),
                "evidence_gate": (
                    evidence_gate
                ),
                "effective_alert_threshold": (
                    effective_threshold
                ),
                "review_threshold": (
                    review_threshold
                ),
                "corroborated": (
                    corroboration[
                        "supported"
                    ]
                ),
                "corroboration_reasons": (
                    corroboration[
                        "reasons"
                    ]
                ),
                "status": "below_review",
            }

            if score >= effective_threshold:
                if corroboration["supported"]:
                    assessment["status"] = (
                        "alert_qualified"
                    )

                    alert_candidates.append(
                        {
                            "event_type": (
                                event_type
                            ),
                            "score": score,
                            "threshold": (
                                effective_threshold
                            ),
                            "corroborated": True,
                            "corroboration_reasons": (
                                corroboration[
                                    "reasons"
                                ]
                            ),
                        }
                    )
                else:
                    assessment["status"] = (
                        "review_uncorroborated"
                    )

                    review_candidates.append(
                        {
                            "event_type": (
                                event_type
                            ),
                            "score": score,
                            "reason": (
                                "Score reached the "
                                "alert threshold but "
                                "the available evidence "
                                "did not explicitly "
                                "corroborate this event."
                            ),
                            "threshold": (
                                effective_threshold
                            ),
                            "corroborated": False,
                        }
                    )

            elif score >= review_threshold:
                assessment["status"] = (
                    "review_near_threshold"
                )

                review_candidates.append(
                    {
                        "event_type": (
                            event_type
                        ),
                        "score": score,
                        "reason": (
                            "Score is close to the "
                            "effective alert threshold."
                        ),
                        "threshold": (
                            effective_threshold
                        ),
                        "corroborated": (
                            corroboration[
                                "supported"
                            ]
                        ),
                    }
                )

            elif corroboration["supported"]:
                # Explicit event evidence should never be silently suppressed
                # just because the NLI score is unexpectedly low.
                assessment["status"] = (
                    "review_corroborated_low_score"
                )

                review_candidates.append(
                    {
                        "event_type": (
                            event_type
                        ),
                        "score": score,
                        "reason": (
                            "The normalized evidence "
                            "explicitly corroborates this "
                            "event even though the "
                            "DistilBERT score is below "
                            "the normal review band."
                        ),
                        "threshold": (
                            effective_threshold
                        ),
                        "corroborated": True,
                    }
                )

            event_assessments[
                event_type
            ] = assessment

        alert_candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        review_candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        danger_scores = {
            label: scores[label]
            for label in DANGER_EVENT_TYPES
        }

        ranked_danger = sorted(
            danger_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        (
            raw_primary_danger,
            max_danger_score,
        ) = ranked_danger[0]

        normal_score = float(
            scores["normal activity"]
        )

        # ------------------------------------------------------------
        # Final operator decision
        # ------------------------------------------------------------
        if alert_candidates:
            decision = "alert"
            primary_event = (
                alert_candidates[0][
                    "event_type"
                ]
            )

            top = alert_candidates[0]

            reason = (
                f"{primary_event!r} passed its "
                f"effective alert threshold "
                f"({top['score']:.3f} >= "
                f"{top['threshold']:.3f}) and "
                f"was corroborated by the "
                f"available evidence."
            )

        elif review_candidates:
            decision = "review"
            primary_event = (
                review_candidates[0][
                    "event_type"
                ]
            )

            reason = (
                "At least one dangerous event "
                "was near its alert threshold "
                "or lacked enough corroborating "
                "evidence for an automatic alert."
            )

        else:
            # Evidence-aware safe suppression:
            #
            # Reaching this branch means:
            #   - no event qualified for ALERT,
            #   - no event entered the REVIEW score band,
            #   - no event had explicit corroborating evidence.
            #
            # Therefore a noisy raw NLI score such as "shooting = 0.51"
            # must NOT force a review just because the separate
            # "normal activity" hypothesis also received a modest score.
            decision = "suppress"
            primary_event = (
                "normal activity"
            )

            reason = (
                "No dangerous event reached its "
                "evidence-aware review threshold "
                "and no dangerous event was "
                "explicitly corroborated by the "
                "available evidence. Raw zero-shot "
                "danger scores below the review "
                "band are treated as classifier "
                "noise rather than operator alerts."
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

            # Only events that actually qualify for automatic ALERT.
            "dangerous_events": (
                alert_candidates
            ),

            # Events that should be operator-reviewed but not auto-alerted.
            "review_candidates": (
                review_candidates
            ),

            "event_scores": {
                label: score
                for label, score
                in ranked_all
            },

            "normal_score": normal_score,
            "max_danger_score": (
                max_danger_score
            ),

            "evidence_profile": {
                "specialist_sources": (
                    profile[
                        "specialist_sources"
                    ]
                ),
                "specialist_count": (
                    profile[
                        "specialist_count"
                    ]
                ),
                "evidence_level": (
                    profile[
                        "evidence_level"
                    ]
                ),
                "evidence_gate": (
                    evidence_gate
                ),
            },

            "event_assessments": (
                event_assessments
            ),

            "thresholds": {
                "global_danger_floor": (
                    danger_threshold
                ),
                "base_event_thresholds": (
                    dict(
                        BASE_EVENT_THRESHOLDS
                    )
                ),
                "evidence_strength": (
                    dict(
                        EVIDENCE_STRENGTH_THRESHOLDS
                    )
                ),
                "normal_suppress": (
                    normal_suppress_threshold
                ),
                "suppress_danger_ceiling": (
                    suppress_danger_ceiling
                ),
                "review_margin": REVIEW_MARGIN,
            },

            "hypotheses": dict(
                EVENT_HYPOTHESES
            ),

            "model": self.model_name,
            "multi_label": True,
        }

    def classify_event(
        self,
        raw_or_normalized_event: dict[str, Any],
        danger_threshold: float = 0.50,
        normal_suppress_threshold: float = 0.90,
        suppress_danger_ceiling: float = 0.30,
        hypothesis_template: str = DEFAULT_HYPOTHESIS_TEMPLATE,
    ) -> dict[str, Any]:
        """
        Preferred live-pipeline entry point.

        Missing model outputs are allowed. The raw Whisper transcript remains
        excluded from the final classifier; speech semantic tags may be used.
        """
        prepared = prepare_classifier_input(
            raw_or_normalized_event,
            include_confidence=(
                self.include_confidence
            ),
        )

        classification = self.classify_text(
            evidence_text=prepared[
                "classifier_evidence_text"
            ],
            structured_evidence=prepared[
                "structured_evidence"
            ],
            danger_threshold=(
                danger_threshold
            ),
            normal_suppress_threshold=(
                normal_suppress_threshold
            ),
            suppress_danger_ceiling=(
                suppress_danger_ceiling
            ),
            hypothesis_template=(
                hypothesis_template
            ),
        )

        return {
            "classifier_evidence_text": (
                prepared[
                    "classifier_evidence_text"
                ]
            ),
            "classification": (
                classification
            ),
        }


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------

def classify_event(
    raw_or_normalized_event: dict[str, Any],
    model_name: str = DEFAULT_MODEL,
    device: str | None = None,
    include_confidence: bool = True,
    danger_threshold: float = 0.50,
    normal_suppress_threshold: float = 0.90,
    suppress_danger_ceiling: float = 0.30,
) -> dict[str, Any]:
    """
    One-shot convenience helper.

    For the actual camera service, instantiate FinalEventClassifier ONCE
    instead of using this function for every event, otherwise the model
    will reload each time.
    """
    classifier = FinalEventClassifier(
        model_name=model_name,
        device=device,
        include_confidence=include_confidence,
    )

    return classifier.classify_event(
        raw_or_normalized_event,
        danger_threshold=danger_threshold,
        normal_suppress_threshold=(
            normal_suppress_threshold
        ),
        suppress_danger_ceiling=(
            suppress_danger_ceiling
        ),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-shot DistilBERT final event "
            "classifier using all available "
            "model evidence except the raw "
            "Whisper transcript."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Raw event JSON or normalized "
            "evidence JSON."
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON file.",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--device",
        default=None,
        help="cpu or cuda[:N]. Default: auto.",
    )

    parser.add_argument(
        "--no-confidence",
        action="store_true",
        help=(
            "Do not include specialist confidence "
            "numbers in the DistilBERT input text."
        ),
    )

    parser.add_argument(
        "--danger-threshold",
        type=float,
        default=0.50,
        help=(
            "Global minimum danger threshold. "
            "Per-event and evidence-strength thresholds may be higher."
        ),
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

    raw = _load_input(
        args.input
    )

    classifier = FinalEventClassifier(
        model_name=args.model,
        device=args.device,
        include_confidence=(
            not args.no_confidence
        ),
    )

    result = classifier.classify_event(
        raw,
        danger_threshold=(
            args.danger_threshold
        ),
        normal_suppress_threshold=(
            args.normal_suppress_threshold
        ),
        suppress_danger_ceiling=(
            args.suppress_danger_ceiling
        ),
    )

    print(
        "\n=== EVIDENCE SENT TO "
        "FINAL CLASSIFIER ==="
    )
    print(
        result[
            "classifier_evidence_text"
        ]
    )

    print(
        "\n=== FINAL EVENT "
        "CLASSIFICATION ==="
    )
    print(
        json.dumps(
            result[
                "classification"
            ],
            indent=2,
            ensure_ascii=False,
        )
    )

    if args.output:
        output_path = Path(
            args.output
        )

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

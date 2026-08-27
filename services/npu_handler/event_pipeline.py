# Single-module version of the event evidence pipeline: parses the raw
# multi-model detection text, normalizes it into structured evidence, and
# renders that evidence back into prompt text for the LLM.
#
# Flow: parse_model_output() -> normalize_event() -> EventEvidence.to_prompt_text()

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class EvidenceItem:
    label: str
    confidence: float | None = None
    source: str | None = None


@dataclass
class EventEvidence:
    scene: list[str] = field(default_factory=list)
    objects: list[EvidenceItem] = field(default_factory=list)
    actions: list[EvidenceItem] = field(default_factory=list)
    audio: list[EvidenceItem] = field(default_factory=list)
    transcript: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)

    def to_prompt_text(self) -> str:
        lines = ["EVENT EVIDENCE"]

        if self.scene:
            lines.append("\nDIRECT VISUAL OBSERVATIONS:")
            for observation in self.scene:
                lines.append(f"- {observation}")

        if self.objects:
            lines.append("\nOBJECT DETECTIONS:")
            for item in self.objects:
                lines.append(self._format_item(item))

        if self.actions:
            lines.append("\nPOSSIBLE EVENTS:")
            for item in self.actions:
                lines.append(self._format_item(item))

        if self.audio:
            lines.append("\nAUDIO OBSERVATIONS:")
            for item in self.audio:
                lines.append(self._format_item(item))

        if self.transcript:
            lines.append("\nSPEECH TRANSCRIPT:")
            for line in self.transcript:
                lines.append(f"- {line}")

        # Note: sources with no output (self.unavailable) are intentionally
        # left out of the prompt text — they're not relevant to the summary.

        return "\n".join(lines)

    @staticmethod
    def _format_item(item: EvidenceItem) -> str:
        if item.confidence is None:
            confidence_text = ""
        else:
            confidence_text = f" ({item.confidence:.0%})"

        source_text = f" [{item.source}]" if item.source else ""

        return f"- {item.label}{confidence_text}{source_text}"


# ---------------------------------------------------------------------------
# Normalization: raw per-model values -> EventEvidence
# ---------------------------------------------------------------------------

def normalize_event(
    internvl=None,
    yoloe=None,
    videomae=None,
    xclip=None,
    yolo_dino=None,
    yamnet=None,
    whisper=None,
    distilbert=None,
):
    evidence = EventEvidence()

    # InternVL3
    if internvl:
        evidence.scene.append(internvl.strip())

    # YOLOE
    if yoloe:
        for label, confidence in yoloe:
            evidence.objects.append(
                EvidenceItem(label=label, confidence=confidence, source="YOLOE")
            )

    # YOLO-DINO
    if yolo_dino:
        for label, confidence in yolo_dino:
            evidence.objects.append(
                EvidenceItem(label=label, confidence=confidence, source="YOLO-DINO")
            )

    # VideoMAE
    if videomae:
        for label, confidence in videomae:
            evidence.actions.append(
                EvidenceItem(label=label, confidence=confidence, source="VideoMAE")
            )

    # X-CLIP
    if xclip:
        for label, confidence in xclip:
            evidence.actions.append(
                EvidenceItem(label=label, confidence=confidence, source="X-CLIP")
            )

    # YAMNet
    if yamnet:
        for label, confidence in yamnet:
            evidence.audio.append(
                EvidenceItem(label=label, confidence=confidence, source="YAMNet")
            )

    # Whisper
    if whisper:
        evidence.transcript.append(whisper.strip())

    # DistilBERT
    if distilbert:
        for label, confidence in distilbert:
            evidence.actions.append(
                EvidenceItem(label=label, confidence=confidence, source="DistilBERT")
            )

    # Sources that don't always produce output
    for source_name, value in (
        ("YOLO-DINO", yolo_dino),
        ("Whisper", whisper),
        ("DistilBERT", distilbert),
    ):
        if not value:
            evidence.unavailable.append(source_name)

    return evidence


# ---------------------------------------------------------------------------
# Parsing: raw "ModelName:content" text -> normalize_event() kwargs
# ---------------------------------------------------------------------------

_LABEL_CONF_RE = re.compile(r"([^,()]+?)\s*\((\d+)%\)")

_MODEL_KEY_MAP = {
    "internvl3": "internvl",
    "yoloe": "yoloe",
    "videomae": "videomae",
    "x-clip": "xclip",
    "yolo-dino": "yolo_dino",
    "yamnet": "yamnet",
    "whisper": "whisper",
    "distilbert": "distilbert",
}

# Keys whose content is free text (like a transcript/caption) rather than
# "label (NN%)" pairs.
_FREE_TEXT_KEYS = {"internvl", "whisper"}


def _parse_label_confidence_list(text: str) -> list[tuple[str, float]]:
    return [
        (label.strip(), int(pct) / 100)
        for label, pct in _LABEL_CONF_RE.findall(text)
    ]


def parse_model_output(raw_text: str) -> dict:
    """Parse raw multi-model detection output into normalize_event() kwargs.

    Expected format, one model per line, e.g.:

        InternVL3:From a high-angle surveillance view, one person is lying...
        YOLOE:person (87%), person (86%)
        VideoMAE:normal (10%), roadaccidents (22%)
        X-CLIP:shoot (44%)
        YOLO-DINO:No output available for this event.
        YAMNet:Alarm (100%)
        Whisper:No output available for this event.
        DistilBERT:No output available for this event.
    """
    fields = {key: None for key in _MODEL_KEY_MAP.values()}

    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        model_name, _, content = line.partition(":")
        key = _MODEL_KEY_MAP.get(model_name.strip().lower())
        if key is None:
            continue

        content = content.strip()
        if content.lower().startswith("no output available"):
            continue

        fields[key] = content if key in _FREE_TEXT_KEYS else _parse_label_confidence_list(content)

    return fields


# ---------------------------------------------------------------------------
# Convenience: raw text straight to prompt text, in one call
# ---------------------------------------------------------------------------


def build_evidence_prompt_text(raw_text: str) -> str:
    parsed = parse_model_output(raw_text)
    evidence = normalize_event(**parsed)
    return evidence.to_prompt_text()

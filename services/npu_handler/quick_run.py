# Copyright (c) 2025 EdgeCortix Inc. All rights reserved.

# -*- coding: utf-8 -*-
"""
Quick, editable text-generation demo.

Just change the variables in the CONFIG section below and run:

    python quick_run.py

This is a thin wrapper around demo_model.py's helper functions, so it
stays in sync with the "real" script but skips typing CLI flags every time.
"""

import re

import torch
from transformers import AutoTokenizer

from demo_model import load_predictor, run_inference
from modules.event_pipeline import build_evidence_prompt_text

# ----------------------------- CONFIG ------------------------------------
# Change these values, then just run `python quick_run.py`
#
# Three prompt modes, checked in this priority order:
#   1. RAW_MODEL_OUTPUT set  -> parsed via modules/, event-evidence prompt
#   2. TEXT_TO_SUMMARIZE set -> plain summarization prompt
#   3. neither set           -> PROMPT used as-is

PROMPT = "What is the capital city of Japan?"

TEXT_TO_SUMMARIZE = None
# Example:
# TEXT_TO_SUMMARIZE = """
# <paste the article / passage you want summarized here>
# """

SUMMARY_INSTRUCTION = "Summarize the following text in 2-3 sentences:"

# Paste raw multi-model detection output here (one "Model:content" line per
# model). It's parsed and normalized by modules/event_pipeline.py into a
# structured EventEvidence, then turned into a prompt automatically.
RAW_MODEL_OUTPUT = """
InternVL3:Two people are standing close together beside a parked vehicle. No obvious physical altercation is visible from the camera angle.

YOLOE:person (91%), person (90%), car (86%)

VideoMAE:normal (38%), fight (29%), run (17%)

X-CLIP:No output available for this event.

YOLO-DINO:No output available for this event.

YAMNet:Speech (95%), Shout (73%)

Whisper:That man has been following me. I don't feel safe.

DistilBERT:security_concern (89%)
"""

EVENT_INSTRUCTION = """
You are an Objective Surveillance Event Observer.

Task:
Summarise event into 2-3 sentences by synthesizing all relevant evidence.

Strict Rules:
- Do not simply repeat the visual description.
- Resolve vague visual references using specific object detections when supported.
- Integrate object detections, possible events, audio, and speech when available.
- Use the combined evidence to describe the overall event.
- Do not mention models, sources, confidence scores, or percentages.
- Do not add unsupported details.

/no_think
"""

MODEL_PATH = "./deploy_Qwen3-1.7B"     # deployment folder from deploy.py
TARGET = "ip"                          # MERA target environment
DEVICE = "sakura2"                     # device string
DEVICE_IDS = None                      # e.g. [0] to pin a specific card

MAX_NEW_TOKENS = 350                   # bump this up further if the summary gets cut off
USE_CHAT_TEMPLATE = True               # True for instruction/chat-tuned models
# ---------------------------------------------------------------------------


def extract_summary(raw_output: str, prompt: str) -> str:
    """Strip the echoed prompt, chat special tokens, and <think> blocks."""
    text = raw_output

    marker = "<|im_start|>assistant"
    if marker in text:
        text = text.split(marker, 1)[1]

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    text = re.sub(r"<\|.*?\|>", "", text)
    text = text.strip()

    # This model doesn't reliably stop itself: past its real answer it tends
    # to drift into repeated/hallucinated filler. The real answer is always
    # the first paragraph, so cut there.
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    text = paragraphs[0] if paragraphs else text

    # Model sometimes ends its turn mid-sentence (e.g. trailing "The" with no
    # follow-up). Drop a trailing sentence fragment that has no punctuation.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1 and not re.search(r"[.!?]$", sentences[-1]):
        sentences = sentences[:-1]
    return " ".join(sentences).strip()


def build_prompt():
    if RAW_MODEL_OUTPUT:
        return f"{EVENT_INSTRUCTION}\n\n{build_evidence_prompt_text(RAW_MODEL_OUTPUT)}"
    if TEXT_TO_SUMMARIZE:
        return f"{SUMMARY_INSTRUCTION}\n\n{TEXT_TO_SUMMARIZE.strip()}"
    return PROMPT


def main():
    seed = 1337
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    model_flags = f"max_new_tokens={MAX_NEW_TOKENS},template={int(USE_CHAT_TEMPLATE)}"
    prompt = build_prompt()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    predictor = load_predictor(MODEL_PATH, TARGET, DEVICE, DEVICE_IDS)

    txt = run_inference(
        prompt=prompt,
        predictor=predictor,
        tokenizer=tokenizer,
        model_flags=model_flags,
    )

    print(extract_summary(txt, prompt))


if __name__ == "__main__":
    main()

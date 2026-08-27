"""LLM-based event evidence aggregator.

Transforms raw multi-model event evidence text into the normalized prompt
format used by `event_pipeline.py`, runs local text generation on the NPU (or
ONNX runtime), and extracts a concise user-facing summary.
"""

from __future__ import annotations

import re
from os.path import isfile, join

import torch
from transformers import AutoTokenizer

from event_pipeline import build_evidence_prompt_text


DEFAULT_EVENT_INSTRUCTION = """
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
""".strip()


def load_predictor(model_path, target_str, device_str, device_ids):
    """Return predictor based on either onnxruntime or MERA runtime."""
    check_file = join(model_path, "model.onnx")
    if isfile(check_file):
        from optimum.onnxruntime import ORTModelForCausalLM

        print("[npu_handler] aggregator using ONNX runtime")
        return ORTModelForCausalLM.from_pretrained(
            model_path,
            use_cache=False,
            use_io_binding=False,
        )

    from mera_models.hf.meraruntime import MERAModelForCausalLM as mf

    print("[npu_handler] aggregator using MERA runtime")
    return mf.from_pretrained(
        model_id=model_path,
        target=target_str,
        device_target=device_str,
        measure_latency=True,
        device_ids=device_ids,
    )


def run_predictor(inputs, predictor, max_new_tokens, tokenizer, do_sample, temperature):
    """Generate model output text."""
    inputs.pop("token_type_ids", None)
    return predictor.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id or 50726,
        do_sample=do_sample,
        temperature=temperature,
    )


def apply_template(prompt, tokenizer):
    """Apply tokenizer chat template if present, else a permissive default."""
    if not tokenizer.chat_template:
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}{{ ' ' }}{% endif %}"
            "{{ message['content'] }}"
            "{% if not loop.last %}{{ '  ' }}{% endif %}"
            "{% endfor %}"
            "{{ eos_token }}"
        )
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_summary(raw_output: str) -> str:
    """Strip prompt echo, chat tokens, and model drift from generated text."""
    text = raw_output

    marker = "<|im_start|>assistant"
    if marker in text:
        text = text.split(marker, 1)[1]

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    text = re.sub(r"<\|.*?\|>", "", text)
    text = text.strip()

    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    text = paragraphs[0] if paragraphs else text

    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1 and not re.search(r"[.!?]$", sentences[-1]):
        sentences = sentences[:-1]
    return " ".join(sentences).strip()


class AggregatorEngine:
    """Runs a local causal LM (MERA or ONNX) to summarize event evidence."""

    def __init__(
        self,
        model_path: str,
        target: str = "ip",
        device: str = "sakura2",
        device_ids: list[int] | None = None,
        model_flags: str = "max_new_tokens=350,temperature=0.2,do_sample=0,template=1",
        event_instruction: str = DEFAULT_EVENT_INSTRUCTION,
    ) -> None:
        self.model_path = model_path
        self.target = target
        self.device = device
        self.device_ids = device_ids
        self.model_flags = model_flags
        self.event_instruction = event_instruction

        self.predictor = None
        self.tokenizer = None
        self.load_error = None

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.predictor = load_predictor(model_path, target, device, device_ids)
            print(f"[npu_handler] loaded aggregator model from {model_path}")
        except Exception as exc:
            self.load_error = str(exc)
            print(
                f"[npu_handler] failed to load aggregator model from {model_path} "
                f"({exc}), running in fallback mode"
            )

    @property
    def is_loaded(self) -> bool:
        return self.predictor is not None and self.tokenizer is not None

    @staticmethod
    def _flags_to_dict(model_flags: str | None) -> dict:
        result = {}
        if not model_flags:
            return result
        for item in str(model_flags).split(","):
            item = item.strip()
            if not item or "=" not in item:
                continue
            key, value = item.split("=", 1)
            result[key.strip()] = value.strip()
        return result

    @staticmethod
    def _fallback_summary(raw_model_output: str, reason: str | None = None) -> dict:
        first_nonempty = next((line.strip() for line in raw_model_output.splitlines() if line.strip()), "")
        return {
            "status": "fallback",
            "summary": "Summary unavailable." if not first_nonempty else f"Summary unavailable. Available evidence begins with: {first_nonempty}",
            "reason": reason or "Aggregator model unavailable or summarization failed.",
        }

    def build_prompt(self, raw_model_output: str, event_instruction: str | None = None) -> str:
        evidence_prompt = build_evidence_prompt_text(raw_model_output)
        instruction = (event_instruction or self.event_instruction).strip()
        return f"{instruction}\n\n{evidence_prompt}" if instruction else evidence_prompt

    def summarize(
        self,
        raw_model_output: str,
        model_flags: str | None = None,
        event_instruction: str | None = None,
    ) -> dict:
        raw_model_output = str(raw_model_output or "").strip()
        if not raw_model_output:
            return {
                "status": "error",
                "summary": "Summary unavailable.",
                "reason": "raw_model_output is empty",
            }

        fallback = self._fallback_summary(
            raw_model_output,
            reason=self.load_error if not self.is_loaded else "Generated text could not be cleaned into a summary.",
        )
        if not self.is_loaded:
            return fallback

        flags = self._flags_to_dict(model_flags or self.model_flags)
        max_new_tokens = int(flags.get("max_new_tokens", 350))
        temperature = float(flags.get("temperature", 0.2))
        do_sample = str(flags.get("do_sample", "0")).lower() in {"1", "true", "yes", "on"}
        use_template = str(flags.get("template", "1")).lower() in {"1", "true", "yes", "on"}
        seed = int(flags.get("seed", 1337))

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        prompt = self.build_prompt(raw_model_output, event_instruction=event_instruction)
        if use_template:
            prompt = apply_template(prompt, self.tokenizer)

        inputs = self.tokenizer(prompt, return_tensors="pt")
        generated = run_predictor(
            inputs=inputs,
            predictor=self.predictor,
            max_new_tokens=max_new_tokens,
            tokenizer=self.tokenizer,
            do_sample=do_sample,
            temperature=temperature,
        )
        decoded = self.tokenizer.batch_decode(generated)[0]
        summary = extract_summary(decoded)
        if not summary:
            return fallback

        return {
            "status": "success",
            "summary": summary,
            "raw_model_output": raw_model_output,
            "prompt_text": build_evidence_prompt_text(raw_model_output),
        }

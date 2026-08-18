"""Standalone InternVL inference engine.
InternVL logic can be imported and reused without starting the whole service.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

import mera
from mera_models.utils import flags_to_dict, get_target, get_device_target, set_seeds


class InternVLEngine:
    """InternVL-style vision-language model: a vision encoder + MLP
    projector feed image embeddings into a causal language model for
    VQA-style generation. Each of the four sub-models is served via MERA
    or ONNX Runtime depending on model_path; falls back to a placeholder
    if any model or the tokenizer is missing.
    """

    IMAGE_SIZE = 448
    STOP_TOKEN_ID = 151645  # from tokenizer_config.json

    def __init__(
        self,
        vision_model_path,
        embed_model_path,
        mlp_model_path,
        language_model_path,
        target="ip",
        device="sakura2",
        device_ids=None,
    ):
        set_seeds(22)  # make deterministic
        self.target = target
        self.device = device
        self.device_ids = device_ids
        self.predictors = None
        self.tokenizer = None

        paths = [vision_model_path, embed_model_path, mlp_model_path, language_model_path]
        if not all(Path(p).exists() for p in paths):
            print("[npu_handler] internvl models not fully present, running in placeholder mode")
            return

        self.predictors = {
            "vision_model": self._load_model(vision_model_path, target=target, device=device, device_ids=device_ids),
            "embed_tokens": self._load_model(embed_model_path, target=target, device=device, device_ids=device_ids),
            "mlp1": self._load_model(mlp_model_path, target=target, device=device, device_ids=device_ids),
            "language_model": self._load_model(
                language_model_path, is_language_model=True, target=target, device=device, device_ids=device_ids
            ),
        }

        if Path(language_model_path).resolve().is_dir():
            config_path = language_model_path
        else:
            config_path, _ = os.path.split(language_model_path)
        self.tokenizer = Tokenizer.from_file(f"{config_path}/tokenizer.json")
        print("[npu_handler] loaded internvl models + tokenizer")

    @property
    def is_loaded(self) -> bool:
        return self.predictors is not None and self.tokenizer is not None

    @staticmethod
    def _load_model(model_path, is_language_model=False, target="ip", device="sakura2", device_ids=None):
        model_path = Path(model_path).resolve()
        check_language_model_path = model_path / "model.onnx"
        if check_language_model_path.is_file():
            model_path = check_language_model_path

        print(f"[npu_handler] model_path is {model_path}")
        if model_path.is_dir():
            print(f"[npu_handler] running inference on MERA {target}")
            if is_language_model:
                print("[npu_handler] loading language model with mera-models")
                from mera_models.hf.meraruntime import MERAModelForCausalLM as mf

                return mf.from_pretrained(
                    model_id=model_path,
                    target=target,
                    device_target=device,
                    device_ids=device_ids,
                )

            print("[npu_handler] loading non-language model")
            ip1 = mera.load_mera_deployment(model_path, target=get_target(target))
            return ip1.get_runner(device_target=get_device_target(device), device_ids=device_ids)

        print("[npu_handler] loading model on ONNX runtime")
        return ort.InferenceSession(str(model_path))

    @staticmethod
    def _preprocess_image(img: "Image.Image") -> np.ndarray:
        img = img.resize((InternVLEngine.IMAGE_SIZE, InternVLEngine.IMAGE_SIZE), Image.BILINEAR)
        arr = np.array(img).astype(np.float32) * (1.0 / 255.0)
        arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        arr = arr.transpose(2, 0, 1)
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def _pixel_shuffle(x: np.ndarray, scale_factor: float = 0.5) -> np.ndarray:
        n, w, h, c = x.shape
        x = x.reshape(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.transpose(0, 2, 1, 3)
        x = x.reshape(
            n,
            int(h * scale_factor),
            int(w * scale_factor),
            int(c / (scale_factor * scale_factor)),
        )
        return x.transpose(0, 2, 1, 3)

    def _extract_features(self, pixel_values: np.ndarray) -> np.ndarray:
        vision_model = self.predictors["vision_model"]
        mlp = self.predictors["mlp1"]

        if vision_model.__class__.__name__ == "InferenceSession":
            vit_embeds = vision_model.run(None, {"pixel_values": pixel_values})[0]
        else:
            vit_embeds = vision_model.set_input({"pixel_values": pixel_values}).run().get_outputs()[0]

        vit_embeds = vit_embeds[:, 1:, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self._pixel_shuffle(vit_embeds)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])

        if mlp.__class__.__name__ == "InferenceSession":
            vit_embeds = mlp.run(None, {"hidden_states": vit_embeds})[0]
        else:
            vit_embeds = mlp.set_input({"hidden_states": vit_embeds}).run().get_outputs()[0]

        return vit_embeds

    @staticmethod
    def _padding(inputs: dict, max_length: int = 448) -> dict:
        for k, v in inputs.items():
            if v.shape[1] < max_length:
                pad_len = max_length - v.shape[1]
                if v.ndim == 2:
                    inputs[k] = np.pad(v, ((0, 0), (0, pad_len)), mode="constant", constant_values=0)
                elif v.ndim == 3:
                    inputs[k] = np.pad(v, ((0, 0), (0, pad_len), (0, 0)), mode="constant", constant_values=0)
            else:
                inputs[k] = v[:, -max_length:]
        return inputs

    @staticmethod
    def _apply_template(input_txt: str) -> str:
        template = (
            "<|im_start|>system\n你是书生·万象,英文名是InternVL,是由上海人工智能实验室,"
            "清华大学及多家合作单位联合开发的多模态大语言模型.<|im_end|>\n"
            f"<|im_start|>user\n<image>\n{input_txt}<|im_end|>\n<|im_start|>assistant\n"
        )
        # int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2))
        num_image_token = int((448 // 14) ** 2 * (0.5 ** 2))
        image_tokens = "<img>" + "<IMG_CONTEXT>" * num_image_token + "</img>"
        return template.replace("<image>", image_tokens, 1)

    @staticmethod
    def _post_process_logits(logits: np.ndarray, temperature: float = 1.0) -> int:
        logits = logits / temperature
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))[0]
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        probs = probs.astype(np.float64)
        probs /= probs.sum()
        return int(np.random.multinomial(1, probs).argmax())

    def _extract_embedding(self, embed_input: dict, predictor, id_length: int) -> np.ndarray:
        if predictor.__class__.__name__ == "InferenceSession":
            return predictor.run(None, embed_input)[0]

        predictor.set_input(self._padding(embed_input))
        output = predictor.run().get_output().copy()
        return output[:, :id_length, :]

    def extract_video_frames(
        video_path: str,
        interval_seconds: float = 1.0,
        max_frames: int | None = None,
    ) -> tuple[list[np.ndarray], list[float]]:
        """
        Extract frames from a video at a fixed time interval.

        Args:
            video_path:
                Path to the input video.

            interval_seconds:
                Time between extracted frames in seconds.
                For example:
                    1.0 -> one frame every second
                    0.5 -> two frames every second
                    2.0 -> one frame every two seconds

            max_frames:
                Optional maximum number of frames to extract.

        Returns:
            frames:
                List of OpenCV BGR images.

            timestamps:
                Timestamp in seconds corresponding to each frame.
        """

        video_path = str(video_path)

        if not os.path.isfile(video_path):
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if interval_seconds <= 0:
            raise ValueError(
                "interval_seconds must be greater than 0"
            )

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            cap.release()
            raise RuntimeError(
                f"Could not determine FPS for video: {video_path}"
            )

        duration_seconds = frame_count / fps

        print(
            f"[video] path={video_path}"
        )
        print(
            f"[video] fps={fps:.3f}, "
            f"frames={frame_count}, "
            f"duration={duration_seconds:.3f}s"
        )
        print(
            f"[video] extracting one frame every "
            f"{interval_seconds}s"
        )

        frames = []
        timestamps = []

        next_timestamp = 0.0

        while next_timestamp < duration_seconds:

            # Convert timestamp -> frame number
            frame_number = int(round(next_timestamp * fps))

            if frame_number >= frame_count:
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

            ret, frame = cap.read()

            if not ret:
                print(
                    f"[video] failed to read frame "
                    f"at {next_timestamp:.3f}s"
                )
                break

            frames.append(frame)
            timestamps.append(next_timestamp)

            print(
                f"[video] extracted frame "
                f"{len(frames)}: "
                f"t={next_timestamp:.3f}s "
                f"(frame {frame_number})"
            )

            if max_frames is not None and len(frames) >= max_frames:
                break

            next_timestamp += interval_seconds

        cap.release()

        print(
            f"[video] extracted {len(frames)} frames"
        )

        return frames, timestamps

    def infer(self, image_bgr: np.ndarray, text: str = "Describe the image.", model_flags=None) -> dict:
        if not self.is_loaded:
            mean_bgr = image_bgr.mean(axis=(0, 1)).tolist()
            h, w = image_bgr.shape[:2]
            return {
                "mode": "placeholder",
                "outputs": {"mean_bgr": mean_bgr, "width": w, "height": h},
            }

        flags = flags_to_dict(model_flags) if model_flags else {}
        max_tokens = int(flags.get("max_tokens", 200))

        embed_tokens = self.predictors["embed_tokens"]
        language_model = self.predictors["language_model"]

        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

        template_str = self._apply_template(text)
        input_encoded = self.tokenizer.encode(template_str)
        input_ids = np.array([input_encoded.ids], dtype=np.int64)
        id_length = input_ids.shape[1]
        position_ids = np.expand_dims(np.arange(id_length), axis=0)

        pixel_values = self._preprocess_image(img)
        vit_embeds = self._extract_features(pixel_values)

        inputs_embeds = self._extract_embedding({"input_ids": input_ids}, embed_tokens, id_length)

        img_context_token_id = self.tokenizer.token_to_id("<IMG_CONTEXT>")
        image_mask = np.array(
            [[1 if id_ == img_context_token_id else 0 for id_ in input_encoded.ids]],
            dtype=np.bool_,
        )
        image_indices = np.where(image_mask[0])[0]
        inputs_embeds[:, image_indices, :] = vit_embeds[0]

        temperature = 1
        generated_tokens = []
        for _ in range(max_tokens):
            lm_inputs = {"inputs_embeds": inputs_embeds, "position_ids": position_ids}
            last_position = position_ids[0, -1]

            if language_model.__class__.__name__ == "InferenceSession":
                logits = language_model.run(None, lm_inputs)[0][:, -1, :]
            else:
                output = language_model.forward(**lm_inputs)
                logits = output.logits[:, -1, :].detach().numpy()

            next_token = self._post_process_logits(logits, temperature)
            generated_tokens.append(next_token)

            if next_token == self.STOP_TOKEN_ID:
                break

            next_embed_input = {"input_ids": np.array([[next_token]], dtype=np.int64)}
            if embed_tokens.__class__.__name__ == "InferenceSession":
                next_embed_output = embed_tokens.run(None, next_embed_input)[0]
            else:
                next_embed_output = self._extract_embedding(
                    self._padding(next_embed_input), embed_tokens, id_length=1
                )
            inputs_embeds = np.concatenate([inputs_embeds, next_embed_output], axis=1)

            new_position_ids = np.full(
                (position_ids.shape[0], 1), last_position + 1, dtype=position_ids.dtype
            )
            position_ids = np.concatenate([position_ids, new_position_ids], axis=1)

        decoded_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return {
            "mode": "internvl",
            "outputs": {
                "text": decoded_text,
                "prompt": text,
                "vit_embeds": vit_embeds,
            },
        }

    def infer_clip(self, frames, text="Describe the image.", model_flags=None):
        """Use only the middle frame of the clip so the same clip can feed
        InternVL without reprocessing every frame.

        Returns the single-frame result and exposes vit_embeds for later
        downstream ML use.
        """
        if not frames:
            raise ValueError("empty clip")

        if not self.is_loaded:
            return {"mode": "placeholder", "outputs": {"text": "", "prompt": text, "vit_embeds": None}}

        middle_idx = len(frames) // 2
        frame = frames[middle_idx]
        result = self.infer(image_bgr=frame, text=text, model_flags=model_flags)

        # To extract vit_embeds for another function, use outputs["vit_embeds"] from the result

        return {
            "mode": "internvl",
            "outputs": {
                "text": result["outputs"]["text"],
                "prompt": result["outputs"]["prompt"],
                "vit_embeds": result["outputs"]["vit_embeds"],
            },
        }

    

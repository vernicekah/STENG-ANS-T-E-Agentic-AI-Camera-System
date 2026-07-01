
import argparse
import os
from pathlib import Path
from functools import partial

import cv2
import tqdm
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
import time
from mera_models.utils import flags_to_dict
from mera_models.utils import get_target, get_device_target
from mera_models.utils import set_seeds


# ---------------------------------------------------------------------------
# Global state (loaded once)
# ---------------------------------------------------------------------------

_predictors = None
_tokenizer = None
_model_flags = None
ttft_stamp = 0

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_model(
    model_path,
    is_language_model=False,
    target="ip",
    device="sakura2",
    device_ids=None,
):
    model_path = Path(model_path).resolve()
    check_language_model_path = model_path / "model.onnx"
    if check_language_model_path.is_file():
        model_path = check_language_model_path
    print(f"model_path is {model_path}")
    if model_path.is_dir():
        print(f"running inference on MERA {target}")
        if is_language_model:
            print("loading language model with mera-models")
            import mera
            from mera_models.hf.meraruntime import MERAModelForCausalLM as mf
            predictor = mf.from_pretrained(
                model_id=Path(model_path).resolve(),
                target=target,
                device_target=device,
                device_ids=device_ids,
            )
        else:
            print("loading non-language model")
            import mera
            ip1 = mera.load_mera_deployment(model_path, target=get_target(target))
            predictor = ip1.get_runner(
                device_target=get_device_target(device), device_ids=device_ids
            )
    else:
        print("loading model on ONNX runtime")
        predictor = ort.InferenceSession(model_path)

    return predictor


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def _preprocess_image_dino(img, height, width):
    print(f"Preprocessing image for DINOv3: {img.shape} resizing to ({height}, {width}), normalizing, and converting to CHW format")
    """Preprocess for DINOv3 encoder"""
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)[None]
    print(f"  [dino] preprocessed image shape: {img.shape}, dtype: {img.dtype}")
    #img = img.transpose(2, 0, 1)[None]
    #return np.ascontiguousarray(img, dtype=np.float32)  # replaces the astype line
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# Vision encoding
# ---------------------------------------------------------------------------

def _pixel_shuffle(x, scale_factor=0.5):
    """Applies pixel shuffle to the input tensor (Required for InternVL3)."""
    n, w, h, c = x.shape
    x = x.reshape(n, w, int(h * scale_factor), int(c / scale_factor))
    x = x.transpose(0, 2, 1, 3)
    x = x.reshape(
        n,
        int(h * scale_factor),
        int(w * scale_factor),
        int(c / (scale_factor * scale_factor)),
    )
    x = x.transpose(0, 2, 1, 3)
    return x

def _extract_dino_features(image, dino_model, model_flags):
    """Run InternViT and return projected patch tokens (1, 256, dim*4)"""
    flags = flags_to_dict(model_flags)
    height = int(flags.get("input_height", 448))
    width = int(flags.get("input_width", 448))

    pixel_values = _preprocess_image_dino(image, height, width)
    
    if dino_model.__class__.__name__ == "InferenceSession":
        outputs = dino_model.run(None, {"pixel_values": pixel_values})[0]
    else:
        pixel_values = np.ascontiguousarray(pixel_values)
        # FIX 3: MERA set_input expects a dictionary for non-language models
        runner = dino_model.set_input({"pixel_values": pixel_values})
        runner = runner.run()
        outputs = runner.get_outputs()[0]

    # FIX 1: InternViT only has 1 CLS token, not 5 register tokens like DINOv2!
    vit_embeds = outputs[:, 1:, :]  # (1, 1024, dim)

    # Reshape to spatial grid (32x32 for 448x448 image)
    h = w = int(vit_embeds.shape[1] ** 0.5)
    vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
    
    # FIX 2: Apply pixel_shuffle instead of cv2.resize to match InternVL3 architecture
    vit_embeds = _pixel_shuffle(vit_embeds)  # (1, 16, 16, dim*4)
    
    # Flatten back to sequence length of 256
    vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1]) # (1, 256, dim*4)

    return vit_embeds


def _project_features(vit_embeds, mlp_model):
    """Project DINOv3 features to InternVL LM embedding dim via MLP"""
    print("Projecting vit_embeds through MLP...")
    if mlp_model.__class__.__name__ == "InferenceSession":
        vit_embeds = mlp_model.run(None, {"hidden_states": vit_embeds})[0]
    else:
        runner = mlp_model.set_input({"hidden_states": vit_embeds})
        vit_embeds = runner.run().get_outputs()[0]
    return vit_embeds


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _apply_template(input_txt, has_image=False, num_video_frames=0):
    num_image_token = int((448 // 14) ** 2 * (0.5 ** 2))  # 256
    image_tokens = "<img>" + "<IMG_CONTEXT>" * num_image_token + "</img>"

    system_prompt = (
        "You are a vision assistant with precise spatial understanding. "
        "Describe object positions, relative relationships, and depth."
    )

    if num_video_frames > 0:
        # Build frame-labeled image placeholders
        frame_str = "\n".join(
            [f"Frame{i+1}: <image>" for i in range(num_video_frames)]
        )
        user_content = f"{frame_str}\n{input_txt}"
        template = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        )
        # Replace each <image> with actual token string
        for _ in range(num_video_frames):
            template = template.replace("<image>", image_tokens, 1)

    elif has_image:
        user_content = f"<image>\n{input_txt}"
        template = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        )
        template = template.replace("<image>", image_tokens, 1)

    else:
        template = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{input_txt}<|im_end|>\n<|im_start|>assistant\n"
        )

    return template


def _post_process_logits(logits, temperature=1.0):
    logits = logits / temperature
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))[0]
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    probs = probs.astype(np.float64)
    probs /= probs.sum()
    return int(np.random.multinomial(1, probs).argmax())


def _padding(inputs, max_length=448):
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


def _extract_embedding(embed_input, predictor, id_length):
    if predictor.__class__.__name__ == "InferenceSession":
        output = predictor.run(None, embed_input)[0]
    else:
        predictor.set_input(_padding(embed_input))
        output = predictor.run().get_output().copy()
        output = output[:, :id_length, :]
    return output


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def initialize(
    language_model="./deploy_internvl3_language_sl16_kv1024",
    embed_model="./deploy_internvl3_embed",
    dino_model="./deploy_dinov3-vits",
    mlp_model="./deploy_internvl3_mlp",
    target="ip",
    device="sakura2",
    device_ids=None,
    model_flags="max_tokens=100,input_height=448,input_width=448",
):
    """Load all models once and store globally.

    Args:
        language_model: Path to the InternVL language model deployment.
        embed_model:     Path to the token embedding model deployment.
        dino_model:      Path to the DINOv3 vision encoder deployment.
        mlp_model:       Path to the MLP projector deployment.
        target:          MERA target environment (default: "ip").
        device:          MERA device target (default: "sakura2").
        device_ids:      List of SAKURA device IDs, or None for auto.
        model_flags:     Comma-separated key=value flags, e.g.
                         "max_tokens=200,input_height=480,input_width=480".
    """
    global _predictors, _tokenizer, _model_flags

    set_seeds(22)

    load = partial(
        _load_model, target=target, device=device, device_ids=device_ids
    )

    print("Loading models...")
    _predictors = {
        "language_model": load(language_model, is_language_model=True),
        "embed_tokens":   load(embed_model),
        "dino_model":     load(dino_model),
        "mlp_model":      load(mlp_model),
    }

    config_path = (
        language_model
        if Path(language_model).resolve().is_dir()
        else os.path.split(language_model)[0]
    )
    _tokenizer = Tokenizer.from_file(f"{config_path}/tokenizer.json")
    _model_flags = model_flags

    print("Models loaded and ready.")


def run_inference(
    image,
    input_txt="Describe the person in the image.",
    max_tokens_override=None,
    return_visual_encoding=False,
    token_callback=None,
):

    """Run multimodal inference on an image with a text prompt.

    Args:
        image:     File path string, numpy array (BGR, from OpenCV),
                   or any object readable by cv2.imdecode.
        input_txt: Text prompt/question about the image.

    Returns:
        Generated response string by default.
        If return_visual_encoding=True, returns (generated_text, visual_encoding).
        If token_callback is provided, it is called after each generated token
        with the current decoded partial text, emitted word by word.
    """
    global _predictors, _tokenizer, _model_flags,ttft_stamp
    flags = flags_to_dict(_model_flags)
    max_tokens = max_tokens_override or int(flags.get("max_tokens", 200))
    print(f"Running inference with input_txt: {input_txt}")
    if _predictors is None:
        raise RuntimeError("Models not loaded. Call initialize() first.")

    # --- normalise image to OpenCV BGR numpy array
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image}")
    elif isinstance(image, np.ndarray):
        img = image
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    flags = flags_to_dict(_model_flags)
    max_tokens = int(flags.get("max_tokens", 200))

    embed_tokens   = _predictors["embed_tokens"]
    language_model = _predictors["language_model"]
    dino_model     = _predictors["dino_model"]
    mlp_model      = _predictors["mlp_model"]

    # --- encode image with DINOv3
    print("extracting...")
    vit_embeds = _extract_dino_features(img, dino_model, _model_flags)  # (1, 256, 384)
    print(f"DINOv3 patch tokens shape: {vit_embeds.shape}")
    time.sleep(.1)  # simulate delay for testing heartbeat monitoring
    # --- project to LM dim via MLP
    vit_embeds = _project_features(vit_embeds, mlp_model)  # (1, 256, 896)
    visual_encoding = np.ascontiguousarray(vit_embeds.copy(), dtype=np.float32)
    print(f"Projected vit_embeds shape: {vit_embeds.shape}")
    time.sleep(.1)  # simulate delay for testing heartbeat monitoring
    # --- build prompt with image tokens
    template_str  = _apply_template(input_txt, has_image=True)
    input_encoded = _tokenizer.encode(template_str)
    input_ids     = np.array([input_encoded.ids], dtype=np.int64)
    id_length     = input_ids.shape[1]
    position_ids  = np.expand_dims(np.arange(id_length), axis=0)

    # --- get text embeddings
    embed_input    = {"input_ids": input_ids}
    inputs_embeds  = _extract_embedding(embed_input, embed_tokens, id_length)
    time.sleep(.1) 
    # --- merge vit_embeds into <IMG_CONTEXT> positions
    img_context_token_id = _tokenizer.token_to_id("<IMG_CONTEXT>")
    image_mask = np.array(
        [[1 if id_ == img_context_token_id else 0 for id_ in input_encoded.ids]],
        dtype=np.bool_,
    )
    image_indices = np.where(image_mask[0])[0]
    if len(image_indices) != vit_embeds.shape[1]:
        raise ValueError(
            f"vit_embeds sequence length ({vit_embeds.shape[1]}) does not match "
            f"number of <IMG_CONTEXT> tokens ({len(image_indices)})"
        )
    inputs_embeds[:, image_indices, :] = vit_embeds[0]
    print(f"Merged vit_embeds into {len(image_indices)} image token positions")

    # --- generation loop
    temperature = 1
    stop_id = 151645  # from tokenizer_config.json

    generated_tokens = []
    ttft = None  # time to first token

    # For ChatGPT-style streaming, only emit when the visible text changes
    # at the word level. This avoids showing tokenizer fragments like
    # "stand" -> "standing" as separate ugly partial updates.
    last_emitted_text = ""

    prefill_start = time.time()  # start just before first forward pass


    for _ in tqdm.tqdm(range(max_tokens)):
        lm_inputs     = {"inputs_embeds": inputs_embeds, "position_ids": position_ids}
        last_position = position_ids[0, -1]

        if language_model.__class__.__name__ == "InferenceSession":
            logits = language_model.run(None, lm_inputs)[0]
            logits = logits[:, -1, :]
        else:
            output = language_model.forward(**lm_inputs)
            logits = output.logits[:, -1, :].detach().numpy()

        next_token = _post_process_logits(logits, temperature)
        # ---- capture TTFT on first iteration
        if _ == 0:
            ttft = time.time() - prefill_start
            print(f"Time to first token (TTFT): {ttft:.3f}s")
            ttft_stamp = ttft

        generated_tokens.append(next_token)

        # Decode the full partial answer, then emit only clean word-level updates.
        # Example UI stream:
        #   "A"
        #   "A man"
        #   "A man standing"
        # instead of tokenizer fragments like "stand" then "standing".
        partial_text = _tokenizer.decode(generated_tokens, skip_special_tokens=True)
        words = partial_text.split()
        display_text = " ".join(words)

        if token_callback is not None and display_text and display_text != last_emitted_text:
            last_emitted_text = display_text
            try:
                token_callback(display_text)
            except Exception as e:
                print(f"Token callback failed: {e}")

        if next_token == stop_id:
            break

        next_embed_input = {"input_ids": np.array([[next_token]], dtype=np.int64)}
        if embed_tokens.__class__.__name__ == "InferenceSession":
            next_embed_output = embed_tokens.run(None, next_embed_input)[0]
            inputs_embeds = np.concatenate([inputs_embeds, next_embed_output], axis=1)
        else:
            next_embed_output = _extract_embedding(
                _padding(next_embed_input), embed_tokens, id_length=1
            )
            inputs_embeds = np.concatenate([inputs_embeds, next_embed_output], axis=1)

        new_position_ids = np.full(
            (position_ids.shape[0], 1), last_position + 1, dtype=position_ids.dtype
        )
        position_ids = np.concatenate([position_ids, new_position_ids], axis=1)

    final_text = _tokenizer.decode(generated_tokens, skip_special_tokens=True)
    if return_visual_encoding:
        return final_text, visual_encoding
    return final_text


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_img",       default="./data/cat.jpg",                              type=str)
    parser.add_argument("--input_txt",       default="Describe this image",                         type=str)
    parser.add_argument("--dino_model",      default="./source_model_files/OpenGVLab_InternVL3_5-1B_onnx/vision_model.onnx",                        type=str)
    parser.add_argument("--mlp_model",       default="./deploy_internvl3_mlp",                      type=str,
                        help="Trained MLP projector (DINOv3 dim -> InternVL LM dim)")
    parser.add_argument("--language_model",  default="./deploy_internvl3_language_sl16_kv1024",     type=str)
    parser.add_argument("--embed_model",     default="./deploy_internvl3_embed",                    type=str)
    parser.add_argument("--model_flags",     default="max_tokens=200,input_height=448,input_width=448", type=str,
                        help="Comma-separated flags: max_tokens, input_height, input_width")
    parser.add_argument("--target",          default="ip",                                          type=str)
    parser.add_argument("--device",          default="sakura2",                                     type=str)
    parser.add_argument("--device_ids",      default=None, nargs="*",                               type=int,
                        help="SAKURA device IDs. If unset, MERA picks automatically.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _get_args()

    initialize(
        language_model=args.language_model,
        embed_model=args.embed_model,
        dino_model=args.dino_model,
        mlp_model=args.mlp_model,
        target=args.target,
        device=args.device,
        device_ids=args.device_ids,
        model_flags=args.model_flags,
    )

    result_txt = run_inference(args.input_img, args.input_txt)

    print("-- input_img")
    print(args.input_img)
    print("-- input_txt")
    print(args.input_txt)
    print("-- result_txt")
    print(result_txt)

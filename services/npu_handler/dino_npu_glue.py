"""CPU-side glue between the two NPU-compiled DINOv3 pieces
(mera_out/dinov3_vits16_224_ip/ and mera_out/injector_only_ip/).

Both halves of DINOv3+Injector compile cleanly for MERA's IP target on their
own (see mera_out/dinov3_vits16_224_ip and mera_out/injector_only_ip) -- but
combined into one graph, with normalization baked in, they fragment into 103
regions and crash the same way the original fused export did. Splitting them
here mirrors the stem/neck/C2PSA split: keep each MERA-compiled graph a
single clean recognized pattern, and do the cheap glue between them (image
normalization, prefix-token slicing, grid reshape -- none of it has learned
weights) on the host.

Full accelerator path:

    image --[normalize+resize, here]--> DINOv3 (NPU) --[slice+reshape, here]--> Injector (NPU) --> delta_p3/p4/p5

Verified numerically equivalent (max abs diff ~1e-6, float32 rounding only)
to the original fused DinoYoloFusion model's deltas -- see the conversation
this was built in for the comparison script.
"""

import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess_for_dino_npu(img, teacher_imgsz):
    """img: (B, 3, H, W) in [0, 1], the same YOLO-scale input DinoYoloFusion
    took. Returns pixel_values ready for the NPU-compiled DINOv3 graph's
    'pixel_values' input -- resized to teacher_imgsz and ImageNet-normalized,
    since the compiled graph (unlike our original DinoTeacher wrapper) does
    not normalize internally.
    """
    if img.shape[-2:] != (teacher_imgsz, teacher_imgsz):
        img = F.interpolate(img, size=(teacher_imgsz, teacher_imgsz), mode="bilinear", align_corners=False)
    mean = IMAGENET_MEAN.to(img.device, img.dtype)
    std = IMAGENET_STD.to(img.device, img.dtype)
    return (img - mean) / std


def postprocess_dino_tokens(last_hidden_state, num_prefix_tokens, hidden_size, grid_h, grid_w):
    """last_hidden_state: the NPU-compiled DINOv3 graph's raw output
    (B, num_prefix_tokens + grid_h*grid_w, hidden_size). Returns the
    (B, hidden_size, grid_h, grid_w) teacher_grid tensor the NPU-compiled
    Injector graph's 'teacher_grid' input expects.
    """
    tokens = last_hidden_state[:, num_prefix_tokens:]
    b = tokens.shape[0]
    return tokens.transpose(1, 2).reshape(b, hidden_size, grid_h, grid_w)

"""DINOv3-YOLO11 fusion detector: DINOv3 (NPU) injects semantic features
into a YOLO11 backbone/neck (also NPU) at three pyramid levels; C2PSA
(attention) and Detect's DFL box decode stay on host CPU -- MERA's Sakura2
compiler can't currently place either on the accelerator.

Ported from Dino_fusion_pipeline/{arm_deployment,deployment}/demo.py -- see
either package's README for the split-graph rationale and real-hardware
accuracy/latency numbers (1.78x faster than an unsplit CPU forward pass,
~2px box agreement). config.cfg's [fusion] defaults point at the x86
(--host_arch x86, *_ip-suffixed) deployment, matching npu_handler's own
image; point FUSION_*_DIR at the *_arm-suffixed ones instead (also staged
under models/fusion/mera_out/) if this ever runs on an ARM host.

One compatibility requirement this repo's vendored MERA build does NOT
currently satisfy, so this will very likely load in placeholder mode until
it's addressed: needs `mera==2.6.0+pkg.4876` or later (DINOv3-specific RoPE
canonicalization pass) -- the plain `2.6.0` this project vendors crashes
compiling/loading DINOv3 for the IP target.
"""

import base64
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

import mera
from mera_models.utils import get_device_target, get_target

# Match the thread cap main.py sets for the other frameworks it loads
# alongside torch in this process -- see NPU_HANDLER_THREADS in main.py.
torch.set_num_threads(int(os.environ.get("NPU_HANDLER_THREADS", "4")))

from c2psa_detect_cpu import C2PSAandDetectCPU
from dino_npu_glue import postprocess_dino_tokens, preprocess_for_dino_npu

# Defaults below match the stage1_s_vits_td640_personfix deployment (YOLO11-S
# student + DINOv3 ViT-S/16 teacher run at 640 -> 40x40 grid). Every value is
# overridden per-deployment by config.cfg's [fusion] section
# (dino_hidden_size / teacher_imgsz / dino_grid -> FusionEngine(...) kwargs):
#   stage1_s_vits_td640_personfix : hidden 384, teacher_imgsz 640, grid 40
#   stage1_l_vitb_personfix       : hidden 768, teacher_imgsz 224, grid 14
#   stage1_v8_personfix           : hidden 384, teacher_imgsz 224, grid 14
DINO_HIDDEN_SIZE = 384
DINO_NUM_PREFIX_TOKENS = 5  # 1 CLS + 4 register tokens, facebook/dinov3-vit{s,b}16
DINO_GRID = 40  # teacher_imgsz / patch16 (640/16); 14 for the 224 builds
TEACHER_IMGSZ = 640
YOLO_IMGSZ = 640


class _NpuRunner:
    """One MERA-compiled subgraph, loaded once and reused across calls."""

    def __init__(self, deploy_dir, device, target):
        self.deployment = mera.load_mera_deployment(deploy_dir, target=get_target(target))
        self.runner = self.deployment.get_runner(device_target=get_device_target(device))

    def run(self, **inputs):
        data = next(iter(inputs.values())) if len(inputs) == 1 else inputs
        self.runner.set_input(data)
        self.runner.run()
        return self.runner.get_outputs()


class FusionEngine:
    def __init__(
        self,
        dino_dir, injector_dir, stem_dir, neck_dir,
        yolo_checkpoint, yolo_weights,
        device: str = "sakura2", target: str = "ip",
        conf: float = 0.25, iou: float = 0.45, classes: list = None,
        dino_hidden_size: int = DINO_HIDDEN_SIZE,
        teacher_imgsz: int = TEACHER_IMGSZ,
        dino_grid: int = DINO_GRID,
    ):
        self.conf = conf
        self.iou = iou
        self.classes = classes
        self.dino_hidden_size = dino_hidden_size
        self.teacher_imgsz = teacher_imgsz
        self.dino_grid = dino_grid

        self.glue = None
        self.dino_runner = self.injector_runner = self.stem_runner = self.neck_runner = None

        dirs = {"dino": dino_dir, "injector": injector_dir, "stem": stem_dir, "neck": neck_dir}
        missing = [name for name, d in dirs.items() if not Path(d).is_dir()]
        if missing:
            print(f"[npu_handler] fusion model incomplete (missing dirs: {', '.join(missing)}), running in placeholder mode")
            return
        if not Path(yolo_checkpoint).exists():
            print(f"[npu_handler] no fusion yolo checkpoint at {yolo_checkpoint}, running in placeholder mode")
            return

        # everything present -- an exception past this point (wrong MERA
        # build, wrong host_arch, ...) is a real error, not "not mounted",
        # and is left to propagate to main.py's _build_engine so it's
        # reported instead of silently swallowed.
        self.glue = C2PSAandDetectCPU(yolo_checkpoint, yolo_weights, YOLO_IMGSZ)
        self.dino_runner = _NpuRunner(dino_dir, device, target)
        self.injector_runner = _NpuRunner(injector_dir, device, target)
        self.stem_runner = _NpuRunner(stem_dir, device, target)
        self.neck_runner = _NpuRunner(neck_dir, device, target)
        print(f"[npu_handler] loaded fusion model (dino={dino_dir}, target={target}, device={device})")

    @property
    def is_loaded(self) -> bool:
        return self.glue is not None

    def infer(self, image_bgr: np.ndarray, conf: float = None, iou: float = None) -> dict:
        if not self.is_loaded:
            mean_bgr = image_bgr.mean(axis=(0, 1)).tolist()
            h, w = image_bgr.shape[:2]
            return {
                "mode": "placeholder",
                "outputs": {"mean_bgr": mean_bgr, "width": w, "height": h},
            }

        h0, w0 = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (YOLO_IMGSZ, YOLO_IMGSZ))
        img = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

        preds = self._run_pipeline(img)
        detections = self._postprocess(
            preds, conf if conf is not None else self.conf, iou if iou is not None else self.iou,
            w0 / YOLO_IMGSZ, h0 / YOLO_IMGSZ,
        )

        overlay = image_bgr.copy()
        for (x1, y1, x2, y2), score, cls in detections:
            label = self.classes[cls] if self.classes and cls < len(self.classes) else f"class_{cls}"
            cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(overlay, f"{label} {score:.2f}", (int(x1), max(0, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", overlay)
        overlay_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

        return {
            "mode": "fusion",
            "outputs": {
                "detections": [
                    {
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "class_id": cls,
                        "class_name": self.classes[cls] if self.classes and cls < len(self.classes) else str(cls),
                        "confidence": score,
                    }
                    for (x1, y1, x2, y2), score, cls in detections
                ],
            },
            "overlay_b64": overlay_b64,
        }

    def infer_clip(self, frames_bgr: list, **kwargs) -> dict:
        if not frames_bgr:
            raise ValueError("empty clip")
        return {
            "mode": "fusion_clip",
            "frames": [self.infer(frame, **kwargs) for frame in frames_bgr],
        }

    def _run_pipeline(self, img):
        pixel_values = preprocess_for_dino_npu(img, self.teacher_imgsz)
        (last_hidden_state,) = self.dino_runner.run(pixel_values=pixel_values.numpy())
        teacher_grid = postprocess_dino_tokens(
            torch.from_numpy(np.asarray(last_hidden_state).copy()),
            DINO_NUM_PREFIX_TOKENS, self.dino_hidden_size, self.dino_grid, self.dino_grid,
        )
        delta_p3, delta_p4, delta_p5 = self.injector_runner.run(teacher_grid=teacher_grid.numpy())

        x4, x6, x9 = self.stem_runner.run(images=img.numpy())
        with torch.no_grad():
            x10 = self.glue.run_c2psa(torch.from_numpy(np.asarray(x9).copy()))
        p3, p4, p5 = self.neck_runner.run(
            x10=x10.numpy(), x6=np.asarray(x6), x4=np.asarray(x4),
            delta_p3=np.asarray(delta_p3), delta_p4=np.asarray(delta_p4), delta_p5=np.asarray(delta_p5),
        )
        with torch.no_grad():
            preds = self.glue.run_detect(
                torch.from_numpy(np.asarray(p3).copy()),
                torch.from_numpy(np.asarray(p4).copy()),
                torch.from_numpy(np.asarray(p5).copy()),
            )
            if isinstance(preds, tuple):
                preds = preds[0]
        return preds  # (1, nc+4, num_anchors), xywh + per-class confidence

    @staticmethod
    def _postprocess(preds, conf_thresh, iou_thresh, scale_x, scale_y):
        """xywh + per-class confidence -> NMS'd (xyxy, conf, class_id) list,
        in original-image pixel coordinates (scale_x/scale_y undo the
        YOLO_IMGSZ resize).
        """
        preds = preds[0].T  # (num_anchors, nc+4)
        boxes_xywh, scores = preds[:, :4], preds[:, 4:]
        class_conf, class_id = scores.max(dim=1)

        keep = class_conf > conf_thresh
        if keep.sum() == 0:
            return []
        boxes_xywh, class_conf, class_id = boxes_xywh[keep], class_conf[keep], class_id[keep]

        cx, cy, w, h = boxes_xywh.unbind(-1)
        boxes_xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

        nms_keep = torchvision.ops.batched_nms(boxes_xyxy, class_conf, class_id, iou_thresh)
        return [
            (
                (
                    boxes_xyxy[i, 0].item() * scale_x, boxes_xyxy[i, 1].item() * scale_y,
                    boxes_xyxy[i, 2].item() * scale_x, boxes_xyxy[i, 3].item() * scale_y,
                ),
                class_conf[i].item(), int(class_id[i].item()),
            )
            for i in nms_keep
        ]

"""The two pieces of the DinoYoloFusion pipeline that stay on the host CPU
because they use MatMul-based attention (C2PSA) or aren't worth compiling
(Detect's small decode step): YOLO11's C2PSA backbone block (layer 10) and
its Detect head (layer 23).

Companion to export_yolo_stem_onnx.py and export_yolo_neck_onnx.py, which
export everything else -- the plain conv stem and PAN-FPN neck -- for MERA.
Full path at inference time:

    stem (accelerator) -> x9 -> C2PSA (here, CPU) -> x10 -+
                                                            v
    neck (accelerator, takes x10, x6, x4, deltas) -> p3, p4, p5 -> Detect (here, CPU) -> boxes

Example:
    python -c "
    from c2psa_detect_cpu import C2PSAandDetectCPU
    m = C2PSAandDetectCPU('runs/new_dino_yolo_fusion/stage1_epoch29_yolo.pt')
    x10 = m.run_c2psa(x9)
    preds = m.run_detect(p3, p4, p5)
    "
"""

import torch

from kd.common import build_student


class C2PSAandDetectCPU:
    def __init__(self, yolo_checkpoint, yolo_weights="yolo11n.pt", imgsz=640, device=torch.device("cpu")):
        ckpt = torch.load(yolo_checkpoint, map_location=device, weights_only=False)
        student = build_student(yolo_weights, imgsz, device, nc=ckpt.get("nc"))
        student.load_state_dict(ckpt["model"])
        student.eval()
        self.c2psa = student.model[10]
        self.detect = student.model[-1]

    @torch.no_grad()
    def run_c2psa(self, x9):
        """x9: SPPF's output (export_yolo_stem_onnx.py's 3rd output). Returns
        x10, the tensor export_yolo_neck_onnx.py takes as its first input."""
        return self.c2psa(x9)

    @torch.no_grad()
    def run_detect(self, p3, p4, p5):
        """p3/p4/p5: export_yolo_neck_onnx.py's three outputs. Returns the same
        raw (1, nc+4, num_anchors) prediction tensor the fused model produced."""
        return self.detect([p3, p4, p5])

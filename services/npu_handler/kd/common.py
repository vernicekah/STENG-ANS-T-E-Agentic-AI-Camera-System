"""Shared YOLO student setup and dataloading, reused across all distillation stages."""

from copy import deepcopy

import torch
from ultralytics import YOLO
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.modules.head import Detect
from ultralytics.utils import DEFAULT_CFG, IterableSimpleNamespace


def resize_detect_head(student, nc):
    """Rebuild the Detect head for a different class count, transferring the
    (class-agnostic) box regression branch and reinitializing only the
    classification branch -- the standard YOLO transfer-learning move for
    training on a dataset with a different number of classes than the
    checkpoint's original head.
    """
    old_detect = student.model[-1]
    if old_detect.nc == nc:
        return
    ch = [seq[0].conv.in_channels for seq in old_detect.cv2]
    new_detect = Detect(nc=nc, reg_max=old_detect.reg_max, end2end=old_detect.end2end, ch=ch).to(next(student.parameters()).device)
    new_detect.cv2.load_state_dict(old_detect.cv2.state_dict())
    new_detect.dfl.load_state_dict(old_detect.dfl.state_dict())
    new_detect.stride = old_detect.stride.clone()
    new_detect.f, new_detect.i, new_detect.type = old_detect.f, old_detect.i, old_detect.type
    new_detect.bias_init()
    student.model[-1] = new_detect


def build_student(weights, imgsz, device, nc=None):
    student = YOLO(weights).model.to(device)
    for p in student.parameters():  # loaded checkpoints come with requires_grad disabled
        p.requires_grad_(True)
    if nc is not None:
        resize_detect_head(student, nc)
    student.args = IterableSimpleNamespace(**{**vars(DEFAULT_CFG), **student.args, "imgsz": imgsz})
    student.train()
    student.criterion = student.init_criterion()
    return student


def set_trainable(module, trainable):
    for p in module.parameters():
        p.requires_grad_(trainable)


def build_train_loader(data_yaml, imgsz, batch, workers):
    data = check_det_dataset(data_yaml)
    cfg = deepcopy(DEFAULT_CFG)
    cfg.imgsz = imgsz
    dataset = build_yolo_dataset(cfg, data["train"], batch, data, mode="train", rect=False, stride=32)
    return build_dataloader(dataset, batch=batch, workers=workers, shuffle=True), data


def build_val_loader(data_yaml, imgsz, batch, workers, split="val"):
    """Non-augmented dataloader (no mosaic/etc.) for evaluation-style consumption."""
    data = check_det_dataset(data_yaml)
    cfg = deepcopy(DEFAULT_CFG)
    cfg.imgsz = imgsz
    dataset = build_yolo_dataset(cfg, data[split], batch, data, mode="val", rect=False, stride=32)
    return build_dataloader(dataset, batch=batch, workers=workers, shuffle=False), data


def prepare_batch(batch, device):
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device, non_blocking=device.type == "cuda")
    batch["img"] = batch["img"].float() / 255
    return batch


def resize_for_teacher(img, teacher_imgsz):
    if img.shape[-1] == teacher_imgsz and img.shape[-2] == teacher_imgsz:
        return img
    return torch.nn.functional.interpolate(img, size=(teacher_imgsz, teacher_imgsz), mode="bilinear", align_corners=False)

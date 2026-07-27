"""
confusion_utils.py
==================
Shared utilities for the 4-round confusion-aware optimisation experiments.
All rounds share the same data loading, evaluation, and baseline training logic.
"""

import os
import json
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ── Project-level imports (resolved at runtime via sys.path) ──────────────
from pipeline_utils import (
    SEG_DATA_PATH, COCO_WEIGHTS, PIPELINE_DIR,
    NUM_SEG_CLASSES, SEG_LABEL_NAMES,
    ConfusionMatrix, probe_batch_size, build_poly_scheduler,
    evaluate_segmentation, save_checkpoint, print_stage_header,
)
from src.deeplabv3_model import deeplabv3_resnet50
from my_dataset import VOCSegmentation
import transforms as Tseg

# ─────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────
ROUND_OUTPUT_ROOT = os.path.join(PIPELINE_DIR, "rounds")


# ─────────────────────────────────────────────────────────────────────────
# Transforms (identical to stage3)
# ─────────────────────────────────────────────────────────────────────────
class SegTrainTransform:
    def __init__(self, base_size=520, crop_size=480):
        mn, mx = int(0.5 * base_size), int(2.0 * base_size)
        self.transforms = Tseg.Compose([
            Tseg.RandomResize(mn, mx),
            Tseg.RandomHorizontalFlip(0.5),
            Tseg.RandomCrop(crop_size),
            Tseg.ToTensor(),
            Tseg.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __call__(self, img, mask):
        return self.transforms(img, mask)


class SegEvalTransform:
    def __init__(self, base_size=520):
        self.transforms = Tseg.Compose([
            Tseg.RandomResize(base_size, base_size),
            Tseg.ToTensor(),
            Tseg.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __call__(self, img, mask):
        return self.transforms(img, mask)


# ─────────────────────────────────────────────────────────────────────────
# Model builder
# ─────────────────────────────────────────────────────────────────────────
def build_model(num_classes=NUM_SEG_CLASSES, aux=True):
    """Build DeepLabV3-ResNet50 and load the best available Stage2/Stage1 weights.

    This mirrors Stage 3 initialisation:
      1. Prefer the better of Stage2 student / teacher when stage2_summary exists
      2. Otherwise fall back to any existing Stage2 checkpoint
      3. Otherwise use COCO weights, plus Stage1 backbone if available
    """
    model = deeplabv3_resnet50(num_classes=num_classes, aux=aux,
                               pretrain_backbone=False)
    stage2_summary_path = os.path.join(PIPELINE_DIR, "stage2_summary.json")
    student_path = os.path.join(PIPELINE_DIR, "stage2_student", "best_student.pth")
    teacher_path = os.path.join(PIPELINE_DIR, "stage2_teacher", "best_teacher.pth")

    selected_path = None
    loaded_from = None

    if os.path.isfile(stage2_summary_path):
        with open(stage2_summary_path, "r", encoding="utf-8") as handle:
            stage2_summary = json.load(handle)
        student_metric = stage2_summary.get("student_best_val_mIoU")
        teacher_metric = stage2_summary.get("teacher_best_mIoU")
        student_value = float(student_metric) if isinstance(student_metric, (int, float)) else float("-inf")
        teacher_value = float(teacher_metric) if isinstance(teacher_metric, (int, float)) else float("-inf")

        if os.path.isfile(student_path) and student_value >= teacher_value:
            selected_path = student_path
            loaded_from = f"Student({student_value:.4f})"
        elif os.path.isfile(teacher_path):
            selected_path = teacher_path
            if isinstance(teacher_metric, (int, float)):
                loaded_from = f"Teacher({teacher_metric:.4f})"
            else:
                loaded_from = "Teacher"

    if selected_path is None:
        for name, path in [("Student", student_path), ("Teacher", teacher_path)]:
            if os.path.isfile(path):
                selected_path = path
                loaded_from = name
                break

    if selected_path is not None:
        ckpt = torch.load(selected_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        own = model.state_dict()
        n = 0
        for k, v in state.items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
                n += 1
        model.load_state_dict(own)
        loaded_from = f"{loaded_from}({n}/{len(own)})"
    else:
        # Fallback: COCO weights + Stage1 backbone if available
        coco = torch.load(COCO_WEIGHTS, map_location="cpu", weights_only=False)
        if isinstance(coco, dict) and "model" in coco:
            coco = coco["model"]
        own = model.state_dict()
        for k, v in coco.items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
        model.load_state_dict(own, strict=False)

        stage1_backbone_path = os.path.join(PIPELINE_DIR, "stage1_cls", "best_backbone.pth")
        if os.path.isfile(stage1_backbone_path):
            backbone_state = torch.load(stage1_backbone_path, map_location="cpu", weights_only=False)
            backbone_own = model.backbone.state_dict()
            loaded_backbone = 0
            for k, v in backbone_state.items():
                if k in backbone_own and v.shape == backbone_own[k].shape:
                    backbone_own[k] = v
                    loaded_backbone += 1
            model.backbone.load_state_dict(backbone_own, strict=False)
            loaded_from = f"COCO+Stage1({loaded_backbone}/{len(backbone_own)})"
        else:
            loaded_from = "COCO"

    print(f"[build_model] Loaded weights from: {loaded_from}")
    return model


# ─────────────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────────────
def get_loaders(batch_size, model, device, crop_size=480, grad_accum=1):
    """Return (train_loader, val_loader, test_loader, safe_bs, accum)."""
    train_set = VOCSegmentation(SEG_DATA_PATH, transforms=SegTrainTransform(crop_size=crop_size),
                                txt_name="train.txt")
    val_set = VOCSegmentation(SEG_DATA_PATH, transforms=SegEvalTransform(),
                               txt_name="val.txt")
    test_set = VOCSegmentation(SEG_DATA_PATH, transforms=SegEvalTransform(),
                                txt_name="test.txt")

    def dummy(m, bs, d):
        return m(torch.randn(bs, 3, crop_size, crop_size, device=d))["out"].sum()

    safe_bs, accum = probe_batch_size(model, dummy, batch_size, grad_accum, device)
    nw = min(8, os.cpu_count())

    train_loader = DataLoader(train_set, batch_size=safe_bs, shuffle=True,
                              num_workers=nw, pin_memory=True, drop_last=True,
                              collate_fn=train_set.collate_fn)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=nw, pin_memory=True,
                            collate_fn=val_set.collate_fn)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False,
                             num_workers=nw, pin_memory=True,
                             collate_fn=test_set.collate_fn)
    print(f"[BATCH-PLAN] requested_bs={batch_size} requested_accum={grad_accum} "
          f"-> bs={safe_bs} accum={accum} eff_bs={safe_bs * accum}")
    return train_loader, val_loader, test_loader, safe_bs, accum


def optimizer_steps_per_epoch(loader_len, accum):
    """Number of optimiser steps taken in one epoch."""
    return max((loader_len + accum - 1) // accum, 1)


def batch_plan_info(requested_bs, requested_accum, safe_bs, accum):
    """Structured batch/accum metadata for logs and summaries."""
    return {
        "requested_batch_size": int(requested_bs),
        "requested_grad_accum": int(requested_accum),
        "resolved_batch_size": int(safe_bs),
        "resolved_grad_accum": int(accum),
        "effective_batch_size": int(safe_bs * accum),
    }


# ─────────────────────────────────────────────────────────────────────────
# Online confusion matrix tracker (for dynamic reweighting)
# ─────────────────────────────────────────────────────────────────────────
class OnlineConfusionTracker:
    """Maintains an EMA-smoothed confusion matrix updated per epoch."""

    def __init__(self, num_classes, ema_decay=0.9):
        self.n = num_classes
        self.ema_decay = ema_decay
        self.cm = torch.zeros(num_classes, num_classes, dtype=torch.float64)
        self.initialised = False

    @torch.no_grad()
    def update_epoch(self, model, loader, device):
        """Run one pass over *loader* and update the EMA confusion matrix."""
        model.eval()
        epoch_cm = torch.zeros(self.n, self.n, dtype=torch.int64, device=device)
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            pred = model(imgs)["out"].argmax(1)
            valid = (masks >= 0) & (masks < self.n)
            inds = self.n * masks[valid].long() + pred[valid].long()
            epoch_cm += torch.bincount(inds, minlength=self.n ** 2).reshape(self.n, self.n)

        epoch_cm_f = epoch_cm.float().cpu()
        if not self.initialised:
            self.cm = epoch_cm_f.double()
            self.initialised = True
        else:
            self.cm = self.ema_decay * self.cm + (1 - self.ema_decay) * epoch_cm_f.double()

    def per_class_recall(self):
        """Return per-class recall as a 1-D tensor of shape (num_classes,)."""
        row_sums = self.cm.sum(dim=1).clamp(min=1)
        return (torch.diag(self.cm) / row_sums).float()

    def confusion_weights(self):
        """Return (num_classes,) weight: 1 - recall, clamped."""
        recall = self.per_class_recall()
        w = (1.0 - recall).clamp(min=0.05, max=5.0)
        return w

    def pair_penalty_matrix(self):
        """Return (N, N) matrix where entry [i,j] = proportion of class-i pixels
        misclassified as class-j.  Diagonal is zero."""
        row_sums = self.cm.sum(dim=1, keepdim=True).clamp(min=1)
        mat = (self.cm / row_sums).float()
        mat.fill_diagonal_(0)
        return mat


# ─────────────────────────────────────────────────────────────────────────
# Boundary-band extraction
# ─────────────────────────────────────────────────────────────────────────
def extract_boundary_mask(seg_mask: torch.Tensor, width: int = 3) -> torch.Tensor:
    """Given a (H, W) integer mask, return a boolean mask of the boundary band.

    Uses dilation / erosion via max-pool on one-hot encoding.
    """
    if seg_mask.dim() == 2:
        seg_mask = seg_mask.unsqueeze(0)  # (1, H, W)
    B, H, W = seg_mask.shape
    # Shift-based boundary: a pixel is boundary if any neighbour differs
    padded = F.pad(seg_mask.unsqueeze(1).float(), (width, width, width, width),
                   mode="replicate")  # (B,1,H+2w,W+2w)
    kernel_size = 2 * width + 1
    # Max and min pool over the neighbourhood
    mx = F.max_pool2d(padded, kernel_size, stride=1, padding=0).squeeze(1).long()
    mn = -F.max_pool2d(-padded, kernel_size, stride=1, padding=0).squeeze(1).long()
    boundary = (mx != mn)  # True where at least two different classes in the window
    return boundary  # (B, H, W)


# ─────────────────────────────────────────────────────────────────────────
# Standard training loop (shared skeleton)
# ─────────────────────────────────────────────────────────────────────────
def run_training(
    model, device, train_loader, val_loader, test_loader,
    optimizer, scheduler, loss_fn, save_dir, epochs, accum,
    *,
    aux_weight=0.5,
    log_interval=10,
    extra_info=None,
):
    """Generic training loop.

    Parameters
    ----------
    loss_fn : callable(logits, masks, model, epoch) -> scalar tensor
        Custom loss function that receives the main logits, ground-truth masks,
        the model reference (for accessing features if needed), and the epoch
        index.
    """
    os.makedirs(save_dir, exist_ok=True)
    scaler = torch.amp.GradScaler("cuda")
    best_miou = 0.0
    history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for i, (imgs, masks) in enumerate(train_loader):
            imgs, masks = imgs.to(device), masks.to(device)

            with torch.amp.autocast("cuda"):
                out = model(imgs)
                loss = loss_fn(out["out"], masks, model, epoch)
                if "aux" in out and out["aux"] is not None:
                    loss = loss + aux_weight * nn.CrossEntropyLoss(ignore_index=255)(
                        out["aux"], masks
                    )
                loss = loss / accum

            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            running_loss += loss.item() * accum

        # ── Validation ──
        cm = evaluate_segmentation(model, val_loader, device)
        m = cm.compute()
        miou = m["mean_iou"]
        history.append({"epoch": epoch,
                        "loss": running_loss / max(len(train_loader), 1),
                        "val_mIoU": miou})

        if (epoch + 1) % log_interval == 0 or epoch == 0:
            print(f"  Epoch {epoch:3d}/{epochs}  loss={running_loss / len(train_loader):.4f}"
                  f"  val_mIoU={miou:.4f}")

        if miou > best_miou:
            best_miou = miou
            save_checkpoint(os.path.join(save_dir, "best_model.pth"),
                            model, None, optimizer, scheduler, epoch, miou,
                            metric_name="mIoU")

    # ── Final test ──
    print("\n" + "=" * 60 + "\n  FINAL TEST\n" + "=" * 60)
    ckpt = torch.load(os.path.join(save_dir, "best_model.pth"),
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    cm_val = evaluate_segmentation(model, val_loader, device)
    vm = cm_val.compute()
    print(f"  Val:\n  {cm_val}")

    cm_test = evaluate_segmentation(model, test_loader, device)
    tm = cm_test.compute()
    print(f"  Test:\n  {cm_test}")

    summary = {
        "best_epoch": int(ckpt["epoch"]),
        "val_mIoU": vm["mean_iou"], "val_mDice": vm["mean_dice"],
        "test_mIoU": tm["mean_iou"], "test_mDice": tm["mean_dice"],
        "test_global_acc": tm["global_acc"],
        "test_per_class_iou": {SEG_LABEL_NAMES[i]: float(v)
                                for i, v in enumerate(tm["per_class_iou"])},
        "test_per_class_dice": {SEG_LABEL_NAMES[i]: float(v)
                                 for i, v in enumerate(tm["per_class_dice"])},
        "history": history,
    }
    if extra_info:
        summary.update(extra_info)

    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n  Test mIoU={tm['mean_iou']:.4f}  mDice={tm['mean_dice']:.4f}")
    return summary


# ─────────────────────────────────────────────────────────────────────────
# Smoke-test helper
# ─────────────────────────────────────────────────────────────────────────
def smoke_test_check(epochs, smoke):
    """If --smoke flag is set, override epochs to 2."""
    if smoke:
        print("[SMOKE TEST] Overriding epochs to 2")
        return 2
    return epochs

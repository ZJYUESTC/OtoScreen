"""
pipeline_utils.py
=================
Shared utilities for the 3-stage otoscope segmentation pipeline.
"""

import os
import copy
import time
import json
import math
import numpy as np
import xml.etree.ElementTree as ET

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as tv_transforms
from PIL import Image

from path_config import (
    CLS_ANNO_DIR,
    CLS_IMG_DIR,
    CLS_MAIN_SPLIT_DIR,
    CLS_MAIN_TRAIN_SPLIT,
    CLS_MAIN_VAL_SPLIT,
    CLS_SPLIT_DIR,
    COCO_WEIGHTS,
    PIPELINE_DIR,
    SEG_DATA_PATH,
)

# Segmentation label names (8 classes incl. background)
SEG_LABEL_NAMES = [
    "background", "Pars tensa", "Pars flaccida",
    "Short process of malleus", "Handle of malleus",
    "Umbo", "Cone of light", "Cerumen",
]
NUM_SEG_CLASSES = len(SEG_LABEL_NAMES)  # 8

# Classification class names (15 classes)
CLS_CLASS_NAMES = [
    'normal', 'secretory_otitis_media', 'acute_otitis_media',
    'chronic_otitis_media', 'poor_ventilation', 'bullous_myringitis',
    'tympanic_perforation', 'tympanic_tube', 'tympanosclerosis',
    'ear_canal_cerumen', 'adhesive_otitis_media', 'cholesteatoma',
    'fungal_otitis_externa', 'tympanic_hemotympanum', 'ear_canal_foreign_body',
]
NUM_CLS_CLASSES = len(CLS_CLASS_NAMES)  # 15

# Runtime paths are centralized in path_config.py so the project can be moved
# across servers without editing every training script again.

# Default starting point for OOM probing across training scripts.
OOM_PROBE_INITIAL_BS = 4
OOM_PROBE_INITIAL_GRAD_ACCUM = 1


def ensure_cls_split_file(split_file, anno_dir=CLS_ANNO_DIR, img_dir=CLS_IMG_DIR):
    """Ensure a classification split file exists.

    If the requested file is missing and it is named `all.txt`, generate it from
    the available XML annotations; if annotations are missing, fall back to image
    filenames. This keeps Stage 1 / Stage 2 runnable on servers where the split
    file was not copied over.
    """
    if os.path.isfile(split_file):
        return split_file

    if os.path.basename(split_file) != "all.txt":
        raise FileNotFoundError(f"Split file not found: {split_file}")

    ids = []
    if os.path.isdir(anno_dir):
        ids = sorted(
            os.path.splitext(name)[0]
            for name in os.listdir(anno_dir)
            if name.lower().endswith(".xml")
        )
    elif os.path.isdir(img_dir):
        ids = sorted(
            os.path.splitext(name)[0]
            for name in os.listdir(img_dir)
            if os.path.splitext(name)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

    if not ids:
        raise FileNotFoundError(
            f"Split file missing and no source data found to generate it: {split_file}\n"
            f"anno_dir={anno_dir}\nimg_dir={img_dir}"
        )

    os.makedirs(os.path.dirname(split_file), exist_ok=True)
    with open(split_file, "w", encoding="utf-8") as handle:
        for img_id in ids:
            handle.write(f"{img_id}\n")

    print(f"[CLS-SPLIT] Auto-generated {split_file} with {len(ids)} ids")
    return split_file


def resolve_cls_split_path(
    split_path,
    *,
    preferred_dir=None,
    allow_generate_all=True,
    anno_dir=CLS_ANNO_DIR,
    img_dir=CLS_IMG_DIR,
):
    """Resolve a classification split path from absolute or known split dirs."""
    if not split_path:
        return None

    candidates = []
    if os.path.isabs(split_path):
        candidates.append(os.path.normpath(split_path))
    else:
        for base_dir in (preferred_dir, CLS_MAIN_SPLIT_DIR, CLS_SPLIT_DIR):
            if base_dir:
                candidates.append(os.path.join(base_dir, split_path))

    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.normpath(candidate)

    target = candidates[0] if candidates else os.path.normpath(split_path)
    if allow_generate_all and os.path.basename(target) == "all.txt":
        return ensure_cls_split_file(target, anno_dir=anno_dir, img_dir=img_dir)

    raise FileNotFoundError(
        "Classification split file not found. Checked:\n  - "
        + "\n  - ".join(candidates or [os.path.normpath(split_path)])
    )


# =============================================================================
# EMA (Exponential Moving Average)
# =============================================================================
class ModelEMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            for ep, mp in zip(self.ema.parameters(), model.parameters()):
                ep.data.mul_(self.decay).add_(mp.data, alpha=1.0 - self.decay)

    def apply_shadow(self, model):
        """Copy EMA weights into model (for saving/eval)."""
        model.load_state_dict(self.ema.state_dict(), strict=False)

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, sd):
        self.ema.load_state_dict(sd)

    def to(self, device):
        self.ema.to(device)
        return self


# =============================================================================
# OOM-safe training wrapper
# =============================================================================
def probe_batch_size(model, dummy_forward_fn, initial_bs, grad_accum, device):
    """
    Try a forward+backward pass with the given batch size.
    If OOM, halve batch_size and double grad_accum.
    dummy_forward_fn(model, batch_size, device) -> loss (scalar tensor)
    Returns (safe_bs, grad_accum).
    """
    bs = initial_bs
    accum = grad_accum

    while bs >= 1:
        print(f"[OOM-PROBE] Trying bs={bs}, accum={accum} (eff={bs*accum})...")
        try:
            model.train()
            loss = dummy_forward_fn(model, bs, device)
            loss.backward()
            model.zero_grad(set_to_none=True)
            del loss
            torch.cuda.empty_cache()
            print(f"[OOM-PROBE] OK: bs={bs}, accum={accum}")
            return bs, accum
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                old = bs
                bs = max(bs // 2, 1)
                if old == 1:
                    raise RuntimeError("OOM with bs=1. Reduce image size.")
                accum = max(accum * 2, 1)
                print(f"[OOM-PROBE] OOM! bs {old}->{bs}, accum->{accum}")
            else:
                raise
    raise RuntimeError("Cannot find working batch size.")


# =============================================================================
# Classification Dataset
# =============================================================================
class OtoscopeClsDataset(Dataset):
    """Classification dataset reading from original VOC structure."""

    def __init__(self, img_dir, anno_dir, split_file, transform=None,
                 class_names=CLS_CLASS_NAMES):
        self.img_dir = img_dir
        self.anno_dir = anno_dir
        self.transform = transform
        self.class_names = class_names
        self.class_to_idx = {n: i for i, n in enumerate(class_names)}

        split_file = ensure_cls_split_file(split_file, anno_dir=anno_dir, img_dir=img_dir)
        with open(split_file, 'r') as f:
            raw_ids = [l.strip().split()[0] for l in f if l.strip()]

        self.samples = []
        for img_id in raw_ids:
            xml_path = os.path.join(anno_dir, f"{img_id}.xml")
            if not os.path.isfile(xml_path):
                continue
            tree = ET.parse(xml_path)
            obj = tree.find('object')
            if obj is None:
                continue
            cls_name = obj.find('name').text
            if cls_name not in self.class_to_idx:
                continue
            self.samples.append((img_id, self.class_to_idx[cls_name]))

        print(f"[ClsDataset] {len(self.samples)} samples from "
              f"{os.path.basename(split_file)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_id, label = self.samples[idx]
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            p = os.path.join(self.img_dir, f"{img_id}{ext}")
            if os.path.isfile(p):
                img = Image.open(p).convert('RGB')
                break
        else:
            img = Image.open(os.path.join(self.img_dir, f"{img_id}.jpg")).convert('RGB')

        if self.transform:
            img = self.transform(img)
        return img, label

    def get_class_counts(self):
        c = np.zeros(len(self.class_names), dtype=np.int64)
        for _, lbl in self.samples:
            c[lbl] += 1
        return c


# =============================================================================
# Pseudo-label Segmentation Dataset
# =============================================================================
class PseudoLabelDataset(Dataset):
    """
    Reads images from the original cls directory and pseudo-label masks
    from a generated directory. Compatible with DeepLabV3 training.
    """

    def __init__(self, img_dir, mask_dir, split_file, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform

        split_file = ensure_cls_split_file(split_file, img_dir=img_dir)
        with open(split_file, 'r') as f:
            all_ids = [l.strip().split()[0] for l in f if l.strip()]

        # Only keep IDs that have both image and mask
        self.ids = []
        for img_id in all_ids:
            mask_path = os.path.join(mask_dir, f"{img_id}.png")
            if os.path.isfile(mask_path):
                self.ids.append(img_id)
        print(f"[PseudoDataset] {len(self.ids)} samples with masks "
              f"(from {len(all_ids)} IDs)")

    def __len__(self):
        return len(self.ids)

    def _find_image(self, img_id):
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            p = os.path.join(self.img_dir, f"{img_id}{ext}")
            if os.path.isfile(p):
                return p
        return os.path.join(self.img_dir, f"{img_id}.jpg")

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img = Image.open(self._find_image(img_id)).convert('RGB')
        mask = Image.open(os.path.join(self.mask_dir, f"{img_id}.png"))

        if self.transform:
            img, mask = self.transform(img, mask)
        return img, mask

    @staticmethod
    def collate_fn(batch):
        images, targets = zip(*batch)
        return torch.stack(images), torch.stack(targets)


# =============================================================================
# Metrics
# =============================================================================
def compute_mAP(logits, targets, num_classes):
    """Compute mean Average Precision for classification."""
    from sklearn.metrics import average_precision_score
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    tgt = targets.cpu().numpy()
    # One-hot encode targets
    one_hot = np.zeros((len(tgt), num_classes))
    one_hot[np.arange(len(tgt)), tgt] = 1
    # Per-class AP
    aps = []
    for c in range(num_classes):
        if one_hot[:, c].sum() > 0:
            aps.append(average_precision_score(one_hot[:, c], probs[:, c]))
    return np.mean(aps) if aps else 0.0


class ConfusionMatrix:
    """Streaming confusion matrix for segmentation."""
    def __init__(self, num_classes):
        self.n = num_classes
        self.mat = None

    def update(self, pred, target):
        if self.mat is None:
            self.mat = torch.zeros((self.n, self.n), dtype=torch.int64,
                                   device=pred.device)
        with torch.inference_mode():
            valid = (target >= 0) & (target < self.n)
            inds = self.n * target[valid].long() + pred[valid].long()
            self.mat += torch.bincount(inds, minlength=self.n**2).reshape(self.n, self.n)

    def compute(self):
        h = self.mat.float()
        diag = torch.diag(h)
        union = h.sum(1) + h.sum(0) - diag
        iou = diag / (union + 1e-10)
        dice = 2 * diag / (h.sum(1) + h.sum(0) + 1e-10)
        acc = diag.sum() / (h.sum() + 1e-10)
        return {
            "mean_iou": iou.mean().item(),
            "mean_dice": dice.mean().item(),
            "global_acc": acc.item(),
            "per_class_iou": iou.cpu().numpy(),
            "per_class_dice": dice.cpu().numpy(),
        }

    def __str__(self):
        m = self.compute()
        lines = [f"mIoU={m['mean_iou']:.4f}  mDice={m['mean_dice']:.4f}  "
                 f"Acc={m['global_acc']:.4f}"]
        for i, name in enumerate(SEG_LABEL_NAMES):
            if i < len(m['per_class_iou']):
                lines.append(f"  {name:30s} IoU={m['per_class_iou'][i]:.4f}")
        return "\n".join(lines)


# =============================================================================
# LR Scheduler helpers
# =============================================================================
def build_cosine_scheduler(optimizer, total_epochs, warmup_epochs=5):
    """Cosine annealing with linear warmup."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_poly_scheduler(optimizer, num_iters, warmup_iters=500):
    """Polynomial decay with linear warmup (per-iteration)."""
    num_iters = max(int(num_iters), 1)
    warmup_iters = max(min(int(warmup_iters), num_iters), 0)

    def lr_lambda(cur):
        if cur < warmup_iters:
            return (cur + 1) / max(warmup_iters, 1)
        progress = (cur - warmup_iters) / max(num_iters - warmup_iters, 1)
        progress = min(max(progress, 0.0), 1.0)
        return max((1.0 - progress) ** 0.9, 1e-3)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def optimizer_steps_per_epoch(num_batches, grad_accum):
    """Return the actual number of optimizer updates per epoch."""
    return max(math.ceil(max(int(num_batches), 0) / max(int(grad_accum), 1)), 1)


# =============================================================================
# Common training utilities
# =============================================================================
@torch.inference_mode()
def evaluate_segmentation(model, loader, device, num_classes=NUM_SEG_CLASSES):
    """Evaluate segmentation model, return ConfusionMatrix."""
    model.eval()
    cm = ConfusionMatrix(num_classes)
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        out = model(images)
        pred = out["out"].argmax(1)
        cm.update(pred.flatten(), targets.flatten())
    return cm


def save_checkpoint(path, model, ema, optimizer, scheduler, epoch, metric,
                    metric_name="metric"):
    """Save a training checkpoint."""
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        metric_name: metric,
    }
    if ema is not None:
        ckpt["ema"] = ema.state_dict()
    torch.save(ckpt, path)


def print_stage_header(stage_name, cfg_dict=None):
    """Print a formatted stage header."""
    print("\n" + "=" * 70)
    print(f"  {stage_name}")
    print("=" * 70)
    if cfg_dict:
        for k, v in cfg_dict.items():
            print(f"  {k}: {v}")
    print("=" * 70 + "\n")

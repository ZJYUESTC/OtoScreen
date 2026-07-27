from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from my_dataset import VOCSegmentation
from pipeline_utils import NUM_SEG_CLASSES, SEG_LABEL_NAMES, evaluate_segmentation, print_stage_header

from configs import all_experiment_ids, default_paths, resolve_experiment
from data import build_eval_transform
from modeling import DualBranchWeakGateDeepLabV3


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "ema"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def parse_args():
    paths = default_paths()
    parser = argparse.ArgumentParser(description="Evaluate one dual-branch weak-gated DeepLabV3 checkpoint.")
    parser.add_argument("--experiment", required=True, choices=all_experiment_ids())
    parser.add_argument("--best-source", default="highres", choices=["mid", "highres", "multistage"])
    parser.add_argument("--data-path", default=paths["data_path"])
    parser.add_argument("--output-root", default=paths["output_root"])
    parser.add_argument("--weights", default="", help="Optional explicit checkpoint path.")
    parser.add_argument("--output-json", default="", help="Optional explicit JSON output path.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1, help="Set <0 to auto-pick.")
    return parser.parse_args()


def _num_workers(requested: int) -> int:
    if requested >= 0:
        return requested
    cpu_count = os.cpu_count() or 4
    return min(8, cpu_count)


@torch.inference_mode()
def collect_gate_statistics(model, loader, device) -> Optional[Dict[str, float]]:
    values = []
    model.eval()
    for images, _ in loader:
        images = images.to(device)
        out = model(images)
        gate = out.get("gate", None)
        if gate is not None:
            values.append(float(gate.mean().item()))
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


@torch.inference_mode()
def collect_boundary_statistics(model, loader, device) -> Optional[Dict[str, float]]:
    values = []
    model.eval()
    for images, _ in loader:
        images = images.to(device)
        out = model(images)
        boundary = out.get("boundary", None)
        if boundary is not None:
            values.append(float(torch.sigmoid(boundary).mean().item()))
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def build_boundary_targets(
    masks: torch.Tensor,
    *,
    ignore_index: int = 255,
    dilation_kernel: int = 3,
) -> torch.Tensor:
    valid = masks.ne(ignore_index)
    boundary = torch.zeros_like(masks, dtype=torch.bool)
    right = torch.nn.functional.pad(masks[:, :, 1:], (0, 1), value=ignore_index)
    left = torch.nn.functional.pad(masks[:, :, :-1], (1, 0), value=ignore_index)
    down = torch.nn.functional.pad(masks[:, 1:, :], (0, 0, 0, 1), value=ignore_index)
    up = torch.nn.functional.pad(masks[:, :-1, :], (0, 0, 1, 0), value=ignore_index)
    for shifted in (right, left, down, up):
        both_valid = valid & shifted.ne(ignore_index)
        boundary |= both_valid & masks.ne(shifted)
    boundary = boundary.float().unsqueeze(1)
    if dilation_kernel > 1:
        kernel = int(dilation_kernel)
        if kernel % 2 == 0:
            kernel += 1
        boundary = torch.nn.functional.max_pool2d(
            boundary,
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )
    return boundary * valid.unsqueeze(1).float()


@torch.inference_mode()
def collect_boundary_metrics(
    model,
    loader,
    device,
    *,
    dilation_kernel: int,
    threshold: float = 0.5,
    ignore_index: int = 255,
) -> Optional[Dict[str, float]]:
    tp = 0.0
    fp = 0.0
    fn = 0.0
    count = 0
    model.eval()
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        out = model(images)
        boundary_logits = out.get("boundary", None)
        if boundary_logits is None:
            continue
        target = build_boundary_targets(
            masks,
            ignore_index=ignore_index,
            dilation_kernel=dilation_kernel,
        ) > 0.5
        pred = torch.sigmoid(boundary_logits) > threshold
        valid = masks.ne(ignore_index).unsqueeze(1)
        tp += float((pred & target & valid).sum().item())
        fp += float((pred & (~target) & valid).sum().item())
        fn += float(((~pred) & target & valid).sum().item())
        count += 1
    if count == 0:
        return None
    precision = tp / max(tp + fp, 1e-6)
    recall = tp / max(tp + fn, 1e-6)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-6)
    iou = tp / max(tp + fp + fn, 1e-6)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }


def _named_per_class(values) -> Dict[str, float]:
    return {
        name: float(values[idx])
        for idx, name in enumerate(SEG_LABEL_NAMES)
        if idx < len(values)
    }


def evaluate(args) -> Dict[str, object]:
    experiment = resolve_experiment(args.experiment, best_source=args.best_source)
    experiment_dir = os.path.join(args.output_root, args.experiment)
    weights = args.weights or os.path.join(experiment_dir, "best_model.pth")
    output_json = args.output_json or os.path.join(experiment_dir, "test_summary.json")

    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Checkpoint not found: {weights}")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_stage_header(
        "DUAL-BRANCH WEAK-GATE TEST",
        {
            "experiment": args.experiment,
            "description": experiment.description,
            "weights": weights,
            "data_path": args.data_path,
            "output_json": output_json,
            "backbone": experiment.backbone,
            "freeze_backbone": experiment.freeze_backbone,
            "eval_base_size": experiment.eval_base_size,
        },
    )

    model = DualBranchWeakGateDeepLabV3(experiment, num_classes=NUM_SEG_CLASSES, aux=False)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    model.to(device)

    workers = _num_workers(args.workers)
    val_set = VOCSegmentation(args.data_path, transforms=build_eval_transform(experiment), txt_name="val.txt")
    test_set = VOCSegmentation(args.data_path, transforms=build_eval_transform(experiment), txt_name="test.txt")
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=val_set.collate_fn,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=test_set.collate_fn,
    )

    val_metrics = evaluate_segmentation(model, val_loader, device).compute()
    test_metrics = evaluate_segmentation(model, test_loader, device).compute()
    gate_stats = collect_gate_statistics(model, val_loader, device)
    boundary_stats = collect_boundary_statistics(model, val_loader, device)
    val_boundary_metrics = collect_boundary_metrics(
        model,
        val_loader,
        device,
        dilation_kernel=experiment.boundary_dilation_kernel,
    )
    test_boundary_metrics = collect_boundary_metrics(
        model,
        test_loader,
        device,
        dilation_kernel=experiment.boundary_dilation_kernel,
    )

    summary = {
        "experiment": args.experiment,
        "resolved_experiment": experiment.to_dict(),
        "weights": weights,
        "output_json": output_json,
        "val_mIoU": float(val_metrics["mean_iou"]),
        "val_mDice": float(val_metrics["mean_dice"]),
        "val_per_class_iou": _named_per_class(val_metrics["per_class_iou"]),
        "val_per_class_dice": _named_per_class(val_metrics["per_class_dice"]),
        "test_mIoU": float(test_metrics["mean_iou"]),
        "test_mDice": float(test_metrics["mean_dice"]),
        "test_per_class_iou": _named_per_class(test_metrics["per_class_iou"]),
        "test_per_class_dice": _named_per_class(test_metrics["per_class_dice"]),
        "test_global_acc": float(test_metrics["global_acc"]),
        "val_gate_stats": gate_stats,
        "val_boundary_stats": boundary_stats,
        "val_boundary_metrics": val_boundary_metrics,
        "test_boundary_metrics": test_boundary_metrics,
    }
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()

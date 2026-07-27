from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from confusion_utils import OnlineConfusionTracker
from my_dataset import VOCSegmentation
from pipeline_utils import (
    NUM_SEG_CLASSES,
    OOM_PROBE_INITIAL_GRAD_ACCUM,
    SEG_LABEL_NAMES,
    build_poly_scheduler,
    evaluate_segmentation,
    optimizer_steps_per_epoch,
    print_stage_header,
    probe_batch_size,
)

from configs import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
    all_experiment_ids,
    default_paths,
    resolve_experiment,
)
from bcc import BoundaryConfusionLoss, BoundaryContrastiveLoss
from data import build_eval_transform, build_train_transform
from modeling import DualBranchWeakGateDeepLabV3, load_coco_weights


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "ema"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def parse_args():
    paths = default_paths()
    parser = argparse.ArgumentParser(description="Train one dual-branch weak-gated DeepLabV3 experiment.")
    parser.add_argument("--experiment", required=True, choices=all_experiment_ids())
    parser.add_argument("--best-source", default="highres", choices=["mid", "highres", "multistage"])

    parser.add_argument("--data-path", default=paths["data_path"])
    parser.add_argument("--coco-weights", default=paths["coco_weights"])
    parser.add_argument("--output-root", default=paths["output_root"])

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1, help="Set <0 to auto-pick.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def _num_workers(requested: int, safe_bs: int) -> int:
    if requested >= 0:
        return requested
    cpu_count = os.cpu_count() or 4
    return min(8, cpu_count, safe_bs if safe_bs > 1 else 0)


def build_boundary_targets(
    masks: torch.Tensor,
    *,
    ignore_index: int = 255,
    dilation_kernel: int = 3,
) -> torch.Tensor:
    valid = masks.ne(ignore_index)
    boundary = torch.zeros_like(masks, dtype=torch.bool)

    right = F.pad(masks[:, :, 1:], (0, 1), value=ignore_index)
    left = F.pad(masks[:, :, :-1], (1, 0), value=ignore_index)
    down = F.pad(masks[:, 1:, :], (0, 0, 0, 1), value=ignore_index)
    up = F.pad(masks[:, :-1, :], (0, 0, 1, 0), value=ignore_index)

    for shifted in (right, left, down, up):
        both_valid = valid & shifted.ne(ignore_index)
        boundary |= both_valid & masks.ne(shifted)

    boundary = boundary.float().unsqueeze(1)
    if dilation_kernel > 1:
        kernel = int(dilation_kernel)
        if kernel % 2 == 0:
            kernel += 1
        boundary = F.max_pool2d(boundary, kernel_size=kernel, stride=1, padding=kernel // 2)
    return boundary * valid.unsqueeze(1).float()


def boundary_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    valid = valid_mask.unsqueeze(1).float()
    pos = (targets * valid).sum()
    neg = ((1.0 - targets) * valid).sum()
    pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 20.0)
    loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=pos_weight,
    )
    return (loss * valid).sum() / valid.sum().clamp_min(1.0)


def boundary_aware_ce_loss(
    seg_logits: torch.Tensor,
    masks: torch.Tensor,
    boundary_logits: torch.Tensor,
    boundary_targets: torch.Tensor,
    *,
    threshold: float,
    ignore_index: int = 255,
) -> torch.Tensor:
    pixel_ce = F.cross_entropy(seg_logits, masks, ignore_index=ignore_index, reduction="none")
    valid = masks.ne(ignore_index).float()
    focus = (torch.sigmoid(boundary_logits).detach().squeeze(1) > threshold).float() * valid
    if float(focus.sum().item()) < 1.0:
        focus = boundary_targets.squeeze(1) * valid
    return (pixel_ce * focus).sum() / focus.sum().clamp_min(1.0)


@torch.inference_mode()
def collect_boundary_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    dilation_kernel: int,
    threshold: float = 0.5,
    ignore_index: int = 255,
) -> Dict[str, float] | None:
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


def _prototype_class_weights(experiment, device: torch.device) -> torch.Tensor | None:
    if not experiment.use_confuse_class_focus or experiment.confuse_class_weight <= 1.0:
        return None
    weights = torch.ones(NUM_SEG_CLASSES, device=device)
    for class_id in (3, 4, 5):
        if class_id < NUM_SEG_CLASSES:
            weights[class_id] = float(experiment.confuse_class_weight)
    return weights


def _prototype_loss_weight(experiment, epoch: int) -> float:
    start_epoch = max(int(experiment.proto_start_epoch), 0)
    warmup_epochs = max(int(experiment.proto_warmup_epochs), 0)
    if epoch < start_epoch:
        return 0.0
    if warmup_epochs <= 0:
        return float(experiment.lambda_proto)
    progress = min((epoch - start_epoch + 1) / max(warmup_epochs, 1), 1.0)
    return float(experiment.lambda_proto) * progress


def _prototype_focus_class_mask(
    masks: torch.Tensor,
    focus_class_ids,
) -> torch.Tensor:
    focus_mask = torch.zeros_like(masks, dtype=torch.bool)
    for class_id in focus_class_ids:
        focus_mask |= masks.eq(int(class_id))
    return focus_mask


def compute_prototype_loss(
    proto_logits: torch.Tensor,
    masks: torch.Tensor,
    *,
    experiment,
    class_weights: torch.Tensor | None,
    main_logits: torch.Tensor | None = None,
    boundary_targets: torch.Tensor | None = None,
    ignore_index: int = 255,
) -> torch.Tensor:
    valid = masks.ne(ignore_index)
    pixel_loss = F.cross_entropy(
        proto_logits,
        masks,
        ignore_index=ignore_index,
        weight=class_weights,
        reduction="none",
    )

    scope = str(experiment.proto_loss_scope)
    if scope == "all":
        focus = valid
    elif scope == "focus_classes":
        focus = valid & _prototype_focus_class_mask(masks, experiment.proto_focus_class_ids)
    else:
        raise ValueError(f"Unsupported proto_loss_scope: {scope}")

    if experiment.proto_boundary_focus or experiment.proto_low_confidence_focus:
        hard_focus = torch.zeros_like(valid)
        if experiment.proto_boundary_focus:
            if boundary_targets is None:
                raise ValueError("boundary_targets are required when proto_boundary_focus=True")
            hard_focus |= boundary_targets.squeeze(1) > 0.5
        if experiment.proto_low_confidence_focus:
            if main_logits is None:
                raise ValueError("main_logits are required when proto_low_confidence_focus=True")
            confidence = torch.softmax(main_logits.detach(), dim=1).amax(dim=1)
            hard_focus |= confidence < float(experiment.proto_confidence_threshold)
        focus = focus & hard_focus

    if float(focus.sum().item()) < 1.0:
        focus = valid

    focus_float = focus.float()
    return (pixel_loss * focus_float).sum() / focus_float.sum().clamp_min(1.0)


def _trainable_parameter_count(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def train_one_experiment(args) -> Dict[str, object]:
    experiment = resolve_experiment(args.experiment, best_source=args.best_source)
    output_dir = os.path.join(args.output_root, args.experiment)
    os.makedirs(output_dir, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    seed_everything(args.seed)

    print_stage_header(
        "DUAL-BRANCH WEAK-GATE TRAINING",
        {
            "experiment": args.experiment,
            "description": experiment.description,
            "data_path": args.data_path,
            "coco_weights": args.coco_weights,
            "output_dir": output_dir,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "best_source": args.best_source,
            "use_affinity_refine": experiment.use_affinity_refine,
            "refine_target": experiment.refine_target,
            "affinity_resolution": experiment.affinity_resolution,
            "sinkhorn_iters": experiment.sinkhorn_iters,
            "sinkhorn_temp": experiment.sinkhorn_temp,
            "use_prototype_head": experiment.use_prototype_head,
            "num_prototypes": experiment.num_prototypes,
            "proto_feature_layer": experiment.proto_feature_layer,
            "proto_momentum": experiment.proto_momentum,
            "proto_temp": experiment.proto_temp,
            "use_ot": experiment.use_ot,
            "proto_ot_iters": experiment.proto_ot_iters,
            "proto_ot_eps": experiment.proto_ot_eps,
            "use_confuse_class_focus": experiment.use_confuse_class_focus,
            "confuse_class_weight": experiment.confuse_class_weight,
            "lambda_proto": experiment.lambda_proto,
            "proto_loss_scope": experiment.proto_loss_scope,
            "proto_focus_class_ids": experiment.proto_focus_class_ids,
            "proto_boundary_focus": experiment.proto_boundary_focus,
            "proto_low_confidence_focus": experiment.proto_low_confidence_focus,
            "proto_confidence_threshold": experiment.proto_confidence_threshold,
            "proto_start_epoch": experiment.proto_start_epoch,
            "proto_warmup_epochs": experiment.proto_warmup_epochs,
            "backbone": experiment.backbone,
            "freeze_backbone": experiment.freeze_backbone,
            "train_base_size": experiment.train_base_size,
            "train_crop_size": experiment.train_crop_size,
            "eval_base_size": experiment.eval_base_size,
            "use_curriculum_copypaste": experiment.use_curriculum_copypaste,
            "rare_class_ids": experiment.rare_class_ids,
            "rare_freq_threshold": experiment.rare_freq_threshold,
            "max_paste_per_image": experiment.max_paste_per_image,
            "paste_prob": experiment.paste_prob,
            "curriculum_schedule": experiment.curriculum_schedule,
        },
    )

    model = DualBranchWeakGateDeepLabV3(experiment, num_classes=NUM_SEG_CLASSES, aux=True)
    if experiment.backbone == "resnet50_coco":
        loaded, total = load_coco_weights(model, args.coco_weights)
        print(f"[INIT] Loaded COCO-compatible weights: {loaded}/{total}")
    else:
        print(f"[INIT] Using external pretrained backbone: {experiment.backbone}")
    model.to(device)
    print(f"[INIT] Trainable parameters: {_trainable_parameter_count(model):,}")

    train_set = VOCSegmentation(args.data_path, transforms=None, txt_name="train.txt")
    train_transform = build_train_transform(
        experiment,
        image_paths=train_set.images,
        mask_paths=train_set.masks,
        total_epochs=args.epochs,
    )
    train_set.transforms = train_transform
    val_set = VOCSegmentation(args.data_path, transforms=build_eval_transform(experiment), txt_name="val.txt")
    test_set = VOCSegmentation(args.data_path, transforms=build_eval_transform(experiment), txt_name="test.txt")
    train_eval_set = VOCSegmentation(
        args.data_path,
        transforms=build_eval_transform(experiment),
        txt_name="train.txt",
    )
    if experiment.use_curriculum_copypaste and getattr(train_transform, "augmentor", None) is not None:
        preview_dir = os.path.join(output_dir, "aug_preview")
        train_transform.augmentor.save_preview(preview_dir, count=experiment.aug_preview_count)
        print(f"[AUG] Saved curriculum copy-paste previews to: {preview_dir}")

    def dummy_forward(m, bs, dev):
        size = int(experiment.train_crop_size)
        return m(torch.randn(bs, 3, size, size, device=dev))["out"].sum()

    safe_bs, accum = probe_batch_size(
        model,
        dummy_forward,
        args.batch_size,
        OOM_PROBE_INITIAL_GRAD_ACCUM,
        device,
    )
    workers = _num_workers(args.workers, safe_bs)
    if experiment.use_curriculum_copypaste:
        workers = 0
        print("[AUG] For curriculum copy-paste, forcing DataLoader workers=0 so epoch scheduling stays deterministic.")

    train_loader = DataLoader(
        train_set,
        batch_size=safe_bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=train_set.collate_fn,
    )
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
    train_eval_loader = DataLoader(
        train_eval_set,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=train_eval_set.collate_fn,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=255)
    seg_criterion: nn.Module = criterion
    confusion_tracker = None
    contrastive_criterion = None
    proto_class_weights = None
    if experiment.use_bcc_loss:
        confusion_tracker = OnlineConfusionTracker(
            NUM_SEG_CLASSES,
            ema_decay=experiment.bcc_tracker_ema_decay,
        )
        seg_criterion = BoundaryConfusionLoss(
            confusion_tracker,
            num_classes=NUM_SEG_CLASSES,
            pair_lambda=experiment.bcc_pair_lambda,
            boundary_width=experiment.bcc_boundary_width,
            boundary_boost=experiment.bcc_boundary_boost,
        ).to(device)
        if experiment.use_bcc_contrast:
            contrastive_criterion = BoundaryContrastiveLoss(
                confusion_tracker,
                num_classes=NUM_SEG_CLASSES,
                temperature=experiment.bcc_temperature,
                n_queries=experiment.bcc_n_queries,
                n_keys=experiment.bcc_n_keys,
                confidence_threshold=experiment.bcc_conf_threshold,
                boundary_width=experiment.bcc_boundary_width,
            ).to(device)
    if experiment.use_prototype_head:
        proto_class_weights = _prototype_class_weights(experiment, device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    ipe = optimizer_steps_per_epoch(len(train_loader), accum)
    total_iters = args.epochs * ipe
    scheduler = build_poly_scheduler(
        optimizer,
        total_iters,
        warmup_iters=min(3 * ipe, max(total_iters // 10, 1)),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    history: List[Dict[str, object]] = []
    best_miou = -1.0
    best_path = os.path.join(output_dir, "best_model.pth")
    use_boundary_losses = (
        experiment.boundary_loss_weight > 0.0 or experiment.boundary_aware_loss_weight > 0.0
    )

    for epoch in range(args.epochs):
        if hasattr(train_transform, "set_epoch"):
            train_transform.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        gate_sum = 0.0
        gate_count = 0
        boundary_loss_sum = 0.0
        boundary_loss_count = 0
        bas_loss_sum = 0.0
        bas_loss_count = 0
        bcc_loss_sum = 0.0
        bcc_loss_count = 0
        contrast_loss_sum = 0.0
        contrast_loss_count = 0
        proto_loss_sum = 0.0
        proto_loss_count = 0
        optimizer.zero_grad()
        proto_weight = _prototype_loss_weight(experiment, epoch)

        if confusion_tracker is not None and epoch > 0:
            model.eval()
            confusion_tracker.update_epoch(model, train_loader, device)
            if isinstance(seg_criterion, BoundaryConfusionLoss):
                seg_criterion.update()
            model.train()

        for i, (images, masks) in enumerate(train_loader):
            images, masks = images.to(device), masks.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                out = model(
                    images,
                    prototype_labels=masks,
                    update_prototypes=experiment.use_prototype_head,
                )
                main_loss = seg_criterion(out["out"], masks)
                loss = main_loss
                if experiment.use_bcc_loss:
                    bcc_loss_sum += float(main_loss.detach().item())
                    bcc_loss_count += 1
                if "aux" in out and out["aux"] is not None:
                    loss = loss + 0.5 * criterion(out["aux"], masks)
                if contrastive_criterion is not None and "proj" in out:
                    loss_contrast = contrastive_criterion(out["proj"], out["out"].detach(), masks)
                    loss = loss + experiment.bcc_contrast_weight * loss_contrast
                    contrast_loss_sum += float(loss_contrast.detach().item())
                    contrast_loss_count += 1
                boundary_targets = None
                if (use_boundary_losses or experiment.proto_boundary_focus) and "boundary" in out:
                    boundary_targets = build_boundary_targets(
                        masks,
                        ignore_index=255,
                        dilation_kernel=experiment.boundary_dilation_kernel,
                    )
                if proto_class_weights is not None or experiment.use_prototype_head:
                    if "proto_logits" in out and proto_weight > 0.0:
                        proto_loss = compute_prototype_loss(
                            out["proto_logits"],
                            masks,
                            experiment=experiment,
                            class_weights=proto_class_weights,
                            main_logits=out.get("out"),
                            boundary_targets=boundary_targets,
                            ignore_index=255,
                        )
                        loss = loss + proto_weight * proto_loss
                        proto_loss_sum += float(proto_loss.detach().item())
                        proto_loss_count += 1
                if use_boundary_losses and "boundary" in out:
                    valid_mask = masks.ne(255)
                    if experiment.boundary_loss_weight > 0.0:
                        loss_boundary = boundary_bce_loss(
                            out["boundary"],
                            boundary_targets,
                            valid_mask=valid_mask,
                        )
                        loss = loss + experiment.boundary_loss_weight * loss_boundary
                        boundary_loss_sum += float(loss_boundary.detach().item())
                        boundary_loss_count += 1
                    if experiment.boundary_aware_loss_weight > 0.0:
                        loss_bas = boundary_aware_ce_loss(
                            out["out"],
                            masks,
                            out["boundary"],
                            boundary_targets,
                            threshold=experiment.boundary_threshold,
                            ignore_index=255,
                        )
                        loss = loss + experiment.boundary_aware_loss_weight * loss_bas
                        bas_loss_sum += float(loss_bas.detach().item())
                        bas_loss_count += 1
                loss = loss / accum

            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            running_loss += loss.item() * accum
            if "gate" in out:
                gate_sum += float(out["gate"].detach().mean().item())
                gate_count += 1

        val_metrics = evaluate_segmentation(model, val_loader, device).compute()
        val_miou = float(val_metrics["mean_iou"])
        gate_mean = (gate_sum / gate_count) if gate_count > 0 else None
        boundary_loss_mean = (boundary_loss_sum / boundary_loss_count) if boundary_loss_count > 0 else None
        bas_loss_mean = (bas_loss_sum / bas_loss_count) if bas_loss_count > 0 else None
        bcc_loss_mean = (bcc_loss_sum / bcc_loss_count) if bcc_loss_count > 0 else None
        contrast_loss_mean = (contrast_loss_sum / contrast_loss_count) if contrast_loss_count > 0 else None
        proto_loss_mean = (proto_loss_sum / proto_loss_count) if proto_loss_count > 0 else None

        epoch_record = {
            "epoch": epoch,
            "loss": running_loss / max(len(train_loader), 1),
            "val_mIoU": val_miou,
            "gate_mean": gate_mean,
            "boundary_loss": boundary_loss_mean,
            "boundary_aware_loss": bas_loss_mean,
            "bcc_loss": bcc_loss_mean,
            "contrastive_loss": contrast_loss_mean,
            "proto_loss": proto_loss_mean,
            "proto_weight": proto_weight,
        }
        history.append(epoch_record)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            gate_text = f"{gate_mean:.4f}" if gate_mean is not None else "N/A"
            boundary_text = f"{boundary_loss_mean:.4f}" if boundary_loss_mean is not None else "N/A"
            bas_text = f"{bas_loss_mean:.4f}" if bas_loss_mean is not None else "N/A"
            bcc_text = f"{bcc_loss_mean:.4f}" if bcc_loss_mean is not None else "N/A"
            contrast_text = f"{contrast_loss_mean:.4f}" if contrast_loss_mean is not None else "N/A"
            proto_text = f"{proto_loss_mean:.4f}" if proto_loss_mean is not None else "N/A"
            print(
                f"  Epoch {epoch:3d}/{args.epochs} "
                f"loss={epoch_record['loss']:.4f} "
                f"val_mIoU={val_miou:.4f} gate_mean={gate_text} "
                f"boundary_loss={boundary_text} boundary_aware={bas_text} "
                f"bcc_loss={bcc_text} contrast={contrast_text} "
                f"proto={proto_text} proto_w={proto_weight:.4f}"
            )

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "mIoU": val_miou,
                    "experiment_id": args.experiment,
                    "resolved_experiment": experiment.to_dict(),
                    "train_args": vars(args),
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    model.to(device)
    val_metrics = evaluate_segmentation(model, val_loader, device).compute()
    test_metrics = evaluate_segmentation(model, test_loader, device).compute()
    train_eval_metrics = evaluate_segmentation(model, train_eval_loader, device).compute()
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
        "weights": best_path,
        "best_epoch": int(ckpt["epoch"]) if isinstance(ckpt, dict) and "epoch" in ckpt else None,
        "train_mIoU": float(train_eval_metrics["mean_iou"]),
        "train_mDice": float(train_eval_metrics["mean_dice"]),
        "val_mIoU": float(val_metrics["mean_iou"]),
        "val_mDice": float(val_metrics["mean_dice"]),
        "val_per_class_iou": _named_per_class(val_metrics["per_class_iou"]),
        "val_per_class_dice": _named_per_class(val_metrics["per_class_dice"]),
        "test_mIoU": float(test_metrics["mean_iou"]),
        "test_mDice": float(test_metrics["mean_dice"]),
        "test_per_class_iou": _named_per_class(test_metrics["per_class_iou"]),
        "test_per_class_dice": _named_per_class(test_metrics["per_class_dice"]),
        "test_global_acc": float(test_metrics["global_acc"]),
        "train_val_gap_mIoU": float(train_eval_metrics["mean_iou"] - val_metrics["mean_iou"]),
        "val_boundary_metrics": val_boundary_metrics,
        "test_boundary_metrics": test_boundary_metrics,
        "resolved_batch_size": int(safe_bs),
        "resolved_grad_accum": int(accum),
        "trainable_parameters": int(_trainable_parameter_count(model)),
        "loss_config": {
            "boundary_loss_weight": experiment.boundary_loss_weight,
            "boundary_aware_loss_weight": experiment.boundary_aware_loss_weight,
            "boundary_threshold": experiment.boundary_threshold,
            "boundary_dilation_kernel": experiment.boundary_dilation_kernel,
            "use_bcc_loss": experiment.use_bcc_loss,
            "use_bcc_contrast": experiment.use_bcc_contrast,
            "bcc_pair_lambda": experiment.bcc_pair_lambda,
            "bcc_boundary_width": experiment.bcc_boundary_width,
            "bcc_boundary_boost": experiment.bcc_boundary_boost,
            "bcc_contrast_weight": experiment.bcc_contrast_weight,
            "bcc_temperature": experiment.bcc_temperature,
            "bcc_n_queries": experiment.bcc_n_queries,
            "bcc_n_keys": experiment.bcc_n_keys,
            "bcc_conf_threshold": experiment.bcc_conf_threshold,
            "bcc_tracker_ema_decay": experiment.bcc_tracker_ema_decay,
            "use_affinity_refine": experiment.use_affinity_refine,
            "refine_target": experiment.refine_target,
            "affinity_resolution": experiment.affinity_resolution,
            "sinkhorn_iters": experiment.sinkhorn_iters,
            "sinkhorn_temp": experiment.sinkhorn_temp,
            "affinity_box_threshold": experiment.affinity_box_threshold,
            "use_prototype_head": experiment.use_prototype_head,
            "num_prototypes": experiment.num_prototypes,
            "proto_feature_layer": experiment.proto_feature_layer,
            "proto_momentum": experiment.proto_momentum,
            "proto_temp": experiment.proto_temp,
            "use_ot": experiment.use_ot,
            "proto_ot_iters": experiment.proto_ot_iters,
            "proto_ot_eps": experiment.proto_ot_eps,
            "use_confuse_class_focus": experiment.use_confuse_class_focus,
            "confuse_class_weight": experiment.confuse_class_weight,
            "lambda_proto": experiment.lambda_proto,
            "proto_loss_scope": experiment.proto_loss_scope,
            "proto_focus_class_ids": experiment.proto_focus_class_ids,
            "proto_boundary_focus": experiment.proto_boundary_focus,
            "proto_low_confidence_focus": experiment.proto_low_confidence_focus,
            "proto_confidence_threshold": experiment.proto_confidence_threshold,
            "proto_start_epoch": experiment.proto_start_epoch,
            "proto_warmup_epochs": experiment.proto_warmup_epochs,
            "backbone": experiment.backbone,
            "freeze_backbone": experiment.freeze_backbone,
            "train_base_size": experiment.train_base_size,
            "train_crop_size": experiment.train_crop_size,
            "eval_base_size": experiment.eval_base_size,
            "use_curriculum_copypaste": experiment.use_curriculum_copypaste,
            "rare_class_ids": experiment.rare_class_ids,
            "rare_freq_threshold": experiment.rare_freq_threshold,
            "max_paste_per_image": experiment.max_paste_per_image,
            "paste_prob": experiment.paste_prob,
            "curriculum_schedule": experiment.curriculum_schedule,
        },
        "history": history,
    }

    with open(os.path.join(output_dir, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": args.experiment,
                "resolved_experiment": experiment.to_dict(),
                "train_args": vars(args),
            },
            f,
            indent=2,
        )
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


def main():
    args = parse_args()
    train_one_experiment(args)


if __name__ == "__main__":
    main()

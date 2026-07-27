#!/usr/bin/env python3
"""Evaluate one explicitly selected checkpoint on the predefined test split."""

from __future__ import annotations

import argparse
import csv
import copy
import json
from pathlib import Path

import numpy as np
import torch

import calibration_utils
import train_v13_4 as runner


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "weights" / "final_weak_gated_best.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test one weak-gated classifier checkpoint.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "test")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tta-crops", type=int, choices=(0, 5, 10), default=5)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def dataset_names(raw_dataset) -> list[str]:
    values = getattr(raw_dataset, "ids", None)
    if values is None:
        values = getattr(raw_dataset, "image_ids", None)
    if values is None:
        return [str(index) for index in range(len(raw_dataset))]
    return [str(value) for value in values]


def to_jsonable(value):
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def save_predictions(
    path: Path,
    sample_ids: list[str],
    class_names: list[str],
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    probability_columns = [f"prob_{index:02d}_{name}" for index, name in enumerate(class_names)]
    fieldnames = [
        "sample_id",
        "ground_truth_index",
        "ground_truth_class",
        "prediction_index",
        "prediction_class",
        "confidence",
        "correct",
        *probability_columns,
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, sample_id in enumerate(sample_ids):
            target = int(targets[index])
            prediction = int(predictions[index])
            row = {
                "sample_id": sample_id,
                "ground_truth_index": target,
                "ground_truth_class": class_names[target],
                "prediction_index": prediction,
                "prediction_class": class_names[prediction],
                "confidence": float(probabilities[index].max()),
                "correct": int(target == prediction),
            }
            row.update(
                {
                    column: float(probabilities[index, class_index])
                    for class_index, column in enumerate(probability_columns)
                }
            )
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    runner.install_v13_4_overrides()
    device = resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = copy.deepcopy(runner.DEFAULT_CFG)
    config.update(checkpoint.get("config", {}))
    config.update(
        {
            "data_root": str(args.data_root.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "split_mode": "predefined",
            "_effective_eval_split": "test",
            "batch_size": int(args.batch_size),
            "workers": int(args.workers),
            "tta_crops": int(args.tta_crops),
            "max_eval_samples": int(args.max_eval_samples),
            "calibration_method": "none",
            "warmup_epochs": 5,
        }
    )
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if device.type == "cuda":
        config["gpu"] = int(device.index or 0)

    runner.base.seed_everything(int(config["seed"]))
    raw_test, _, _, preprocessor = runner.build_test_artifacts(config, device_str=str(device))
    class_counts = np.asarray(checkpoint["class_counts"], dtype=np.int64)
    class_names = [str(name) for name in checkpoint["class_names"]]
    model = runner.V13Model(config, class_counts.tolist(), pretrained=False).to(device)
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=False)
    trainable_names = set(dict(model.named_parameters()))
    missing_trainable = [name for name in incompatible.missing_keys if name in trainable_names]
    if missing_trainable:
        raise RuntimeError(f"Checkpoint is missing trainable parameters: {missing_trainable}")
    model.eval()

    inference = calibration_utils.collect_split_logits_with_oom_retry(
        model=model,
        raw_dataset=raw_test,
        preprocessor=preprocessor,
        cfg=config,
        device=device,
        adjust_logits_fn=runner.adjust_logits_for_eval,
        split_label="test",
        use_tta=int(args.tta_crops) > 0,
    )
    metrics = calibration_utils.extend_metrics(
        inference.preds,
        inference.probs,
        inference.targets,
        num_classes=len(class_names),
        n_bins=15,
    )
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_selection": checkpoint.get("checkpoint_selection"),
        "inference_mode": inference.mode_name,
        "batch_size_used": inference.batch_size_used,
        "sample_count": int(len(inference.targets)),
        "class_names": class_names,
        "metrics": to_jsonable(metrics),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_predictions(
        args.output_dir / "predictions.csv",
        dataset_names(raw_test),
        class_names,
        inference.targets,
        inference.preds,
        inference.probs,
    )
    np.savez_compressed(
        args.output_dir / "inference_outputs.npz",
        logits=inference.logits,
        probabilities=inference.probs,
        predictions=inference.preds,
        targets=inference.targets,
        sample_ids=np.asarray(dataset_names(raw_test), dtype=object),
    )

    print(f"Samples: {len(inference.targets)}")
    print(f"mAP: {float(metrics['mAP']):.6f}")
    print(f"Accuracy: {float(metrics['Acc']):.6f}")
    print(f"Macro F1: {float(metrics['CF1']):.6f}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Shared calibration utilities for the otoscope classification experiments.

This module keeps the post-hoc calibration logic separate from the training
runner so both standard temperature scaling (TS) and noisy temperature scaling
and evaluation code can reuse the same implementation.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import train_v13_2_cv as base


DEFAULT_ECE_BINS = 15
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 10.0


def is_oom_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "out of memory" in text
        or "cuda error: out of memory" in text
        or "cuda out of memory" in text
    )


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.clip(exp_logits.sum(axis=1, keepdims=True), 1e-12, None)


def apply_temperature_to_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    temp = float(np.clip(temperature, MIN_TEMPERATURE, MAX_TEMPERATURE))
    return logits / temp


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)

    ece = 0.0
    for index in range(int(n_bins)):
        lo, hi = float(edges[index]), float(edges[index + 1])
        if index == int(n_bins) - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count <= 0:
            continue
        acc_bin = float(correctness[mask].mean())
        conf_bin = float(confidences[mask].mean())
        ece += float(count) / float(len(targets)) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_adaptive_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == targets).astype(np.float64)
    sorted_indices = np.argsort(confidences)
    bins = np.array_split(sorted_indices, int(n_bins))

    gaps = []
    for bin_indices in bins:
        if len(bin_indices) == 0:
            continue
        acc_bin = float(correctness[bin_indices].mean())
        conf_bin = float(confidences[bin_indices].mean())
        gaps.append(abs(acc_bin - conf_bin))
    if not gaps:
        return 0.0
    return float(np.mean(gaps))


def compute_brier_score(
    probs: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
) -> float:
    target_onehot = np.eye(int(num_classes), dtype=np.float64)[targets]
    return float(np.mean(np.sum((probs - target_onehot) ** 2, axis=1)))


def compute_nll(
    probs: np.ndarray,
    targets: np.ndarray,
) -> float:
    probs = np.clip(probs, 1e-12, 1.0)
    return float(-np.log(probs[np.arange(len(targets)), targets]).mean())


def extend_metrics(
    preds: np.ndarray,
    probs: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    n_bins: int = DEFAULT_ECE_BINS,
) -> Dict[str, object]:
    metrics = base.compute_metrics(preds, probs, targets, num_classes=num_classes)
    metrics["ECE"] = compute_ece(probs, targets, n_bins=n_bins)
    metrics["adaECE"] = compute_adaptive_ece(probs, targets, n_bins=n_bins)
    metrics["Brier"] = compute_brier_score(probs, targets, num_classes=num_classes)
    metrics["NLL"] = compute_nll(probs, targets)
    return metrics


def _metrics_to_jsonable(metrics: Dict[str, object]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            out[key] = float(value)
        else:
            out[key] = value
    return out


@dataclass
class SplitInference:
    logits: np.ndarray
    targets: np.ndarray
    preds: np.ndarray
    probs: np.ndarray
    mode_name: str
    batch_size_used: int
    use_tta: bool


@dataclass
class CalibrationFit:
    method: str
    temperature: float
    objective_name: str
    objective_before: float
    objective_after: float
    n_bins: int
    extra: Dict[str, object]


def _build_eval_dataset(raw_dataset, preprocessor, cfg: Dict[str, object], use_tta: bool):
    if use_tta:
        return base.TTADataset(
            raw_dataset,
            int(cfg["scale_size"]),
            int(cfg["crop_size"]),
            int(cfg["tta_crops"]),
            preprocessor,
        )
    _, val_album, _, val_tv = base.build_transforms(cfg)
    return base.WrappedDataset(
        raw_dataset,
        preprocessor=preprocessor,
        album_transform=val_album,
        tv_transform=val_tv,
    )


def _initial_eval_batch_size(cfg: Dict[str, object], use_tta: bool) -> int:
    if use_tta:
        tta_crops = max(1, int(cfg.get("tta_crops", 0)))
        return max(1, int(cfg["batch_size"]) // max(tta_crops // 5 * 2, 1))
    return max(1, int(cfg["batch_size"]) // 2)


@torch.no_grad()
def collect_split_logits_with_oom_retry(
    model: torch.nn.Module,
    raw_dataset,
    preprocessor,
    cfg: Dict[str, object],
    device: torch.device,
    adjust_logits_fn: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor],
    split_label: str,
    use_tta: bool,
) -> SplitInference:
    dataset = _build_eval_dataset(raw_dataset, preprocessor, cfg, use_tta=use_tta)
    batch_size = _initial_eval_batch_size(cfg, use_tta=use_tta)
    mode_name = "ema_tta" if use_tta else "ema"

    while True:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(cfg["workers"]),
            pin_memory=True,
            drop_last=False,
        )
        try:
            model.eval()
            all_logits: List[torch.Tensor] = []
            all_targets: List[torch.Tensor] = []
            for batch in base.tqdm(loader, desc=f"{split_label} ({mode_name})"):
                images = batch["image"].to(device, non_blocking=True)
                if use_tta:
                    batch_size_curr, num_crops = images.shape[0], images.shape[1]
                    flat = images.view(batch_size_curr * num_crops, *images.shape[2:])
                    logits, _, _ = model(flat)
                    logits = logits.view(batch_size_curr, num_crops, -1).mean(dim=1)
                else:
                    logits, _, _ = model(images)
                logits = adjust_logits_fn(model, logits)
                all_logits.append(logits.detach().cpu())
                all_targets.append(batch["label"].detach().cpu())

            logits_np = torch.cat(all_logits, dim=0).numpy()
            targets_np = torch.cat(all_targets, dim=0).numpy().astype(np.int64)
            probs_np = softmax_numpy(logits_np)
            preds_np = logits_np.argmax(axis=1).astype(np.int64)
            return SplitInference(
                logits=logits_np,
                targets=targets_np,
                preds=preds_np,
                probs=probs_np,
                mode_name=mode_name,
                batch_size_used=batch_size,
                use_tta=use_tta,
            )
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            if not torch.cuda.is_available() or batch_size <= 1:
                raise RuntimeError(
                    f"Evaluation OOM on {split_label} persisted with batch_size={batch_size}."
                ) from exc
            new_batch_size = max(1, batch_size // 2)
            print(
                f"[Eval OOM] {split_label} {mode_name}: batch_size "
                f"{batch_size} -> {new_batch_size}"
            )
            batch_size = new_batch_size
            torch.cuda.empty_cache()


def _log_temperature_bounds_tensor(log_temperature: torch.Tensor) -> torch.Tensor:
    return torch.clamp(
        log_temperature,
        math.log(MIN_TEMPERATURE),
        math.log(MAX_TEMPERATURE),
    )


def _grid_temperatures() -> np.ndarray:
    return np.exp(np.linspace(math.log(0.25), math.log(8.0), 49))


def fit_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    max_steps: int = 250,
    lr: float = 0.05,
) -> CalibrationFit:
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    targets_tensor = torch.tensor(targets, dtype=torch.long)

    def objective_from_temperature(temp_tensor: torch.Tensor) -> torch.Tensor:
        scaled_logits = logits_tensor / temp_tensor
        return F.cross_entropy(scaled_logits, targets_tensor)

    temps = _grid_temperatures()
    scores = []
    for temp in temps:
        temp_tensor = torch.tensor(float(temp), dtype=torch.float32)
        scores.append(float(objective_from_temperature(temp_tensor).item()))
    best_grid_index = int(np.argmin(scores))
    best_grid_temp = float(temps[best_grid_index])

    log_temperature = torch.nn.Parameter(
        torch.tensor(math.log(best_grid_temp), dtype=torch.float32)
    )
    optimizer = torch.optim.Adam([log_temperature], lr=float(lr))

    best_score = float(scores[best_grid_index])
    best_temperature = best_grid_temp
    for _ in range(int(max_steps)):
        optimizer.zero_grad(set_to_none=True)
        bounded_log_temperature = _log_temperature_bounds_tensor(log_temperature)
        temperature = torch.exp(bounded_log_temperature)
        loss = objective_from_temperature(temperature)
        loss.backward()
        optimizer.step()

        score = float(loss.detach().item())
        if score < best_score:
            best_score = score
            best_temperature = float(temperature.detach().item())

    before = float(objective_from_temperature(torch.tensor(1.0)).item())
    after = float(objective_from_temperature(torch.tensor(best_temperature)).item())
    return CalibrationFit(
        method="ts",
        temperature=best_temperature,
        objective_name="val_nll",
        objective_before=before,
        objective_after=after,
        n_bins=DEFAULT_ECE_BINS,
        extra={
            "grid_temperature": best_grid_temp,
            "grid_objective": float(scores[best_grid_index]),
        },
    )


def _build_noisy_adaece_state(
    logits: np.ndarray,
    targets: np.ndarray,
    noise_transition_matrix: np.ndarray,
    n_bins: int,
) -> Dict[str, object]:
    probs = softmax_numpy(logits)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    sorted_indices = np.argsort(confidences)
    bins = [np.asarray(indices, dtype=np.int64) for indices in np.array_split(sorted_indices, int(n_bins))]

    try:
        matrix_inverse = np.linalg.inv(noise_transition_matrix)
    except np.linalg.LinAlgError:
        matrix_inverse = np.linalg.pinv(noise_transition_matrix)

    bin_clean_accs = []
    for indices in bins:
        if len(indices) == 0:
            bin_clean_accs.append(0.0)
            continue
        confusion = np.zeros(
            (noise_transition_matrix.shape[0], noise_transition_matrix.shape[1]),
            dtype=np.float64,
        )
        for index in indices:
            confusion[int(predictions[index]), int(targets[index])] += 1.0
        confusion /= float(len(indices))
        estimated_clean_acc = float(np.trace(confusion @ matrix_inverse))
        bin_clean_accs.append(float(np.clip(estimated_clean_acc, 0.0, 1.0)))

    return {
        "bins": bins,
        "bin_clean_accs": np.asarray(bin_clean_accs, dtype=np.float32),
        "noise_transition_matrix": np.asarray(noise_transition_matrix, dtype=np.float64),
        "predictions": predictions.astype(np.int64),
        "targets": targets.astype(np.int64),
    }


def fit_noisy_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    noise_transition_matrix: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
    max_steps: int = 350,
    lr: float = 0.03,
) -> CalibrationFit:
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    state = _build_noisy_adaece_state(
        logits=logits,
        targets=targets,
        noise_transition_matrix=noise_transition_matrix,
        n_bins=int(n_bins),
    )
    bins_tensors = [torch.tensor(indices, dtype=torch.long) for indices in state["bins"]]
    clean_accs_tensor = torch.tensor(state["bin_clean_accs"], dtype=torch.float32)

    def objective_from_temperature(temp_tensor: torch.Tensor) -> torch.Tensor:
        scaled_probs = torch.softmax(logits_tensor / temp_tensor, dim=1)
        confidences = scaled_probs.max(dim=1).values
        gaps = []
        for bin_index, indices in enumerate(bins_tensors):
            if indices.numel() == 0:
                continue
            bin_confidence = confidences.index_select(0, indices).mean()
            gaps.append(torch.abs(bin_confidence - clean_accs_tensor[bin_index]))
        if not gaps:
            return confidences.new_tensor(0.0)
        return torch.stack(gaps).mean()

    temps = _grid_temperatures()
    scores = []
    for temp in temps:
        temp_tensor = torch.tensor(float(temp), dtype=torch.float32)
        scores.append(float(objective_from_temperature(temp_tensor).item()))
    best_grid_index = int(np.argmin(scores))
    best_grid_temp = float(temps[best_grid_index])

    log_temperature = torch.nn.Parameter(
        torch.tensor(math.log(best_grid_temp), dtype=torch.float32)
    )
    optimizer = torch.optim.Adam([log_temperature], lr=float(lr))

    best_score = float(scores[best_grid_index])
    best_temperature = best_grid_temp
    for _ in range(int(max_steps)):
        optimizer.zero_grad(set_to_none=True)
        bounded_log_temperature = _log_temperature_bounds_tensor(log_temperature)
        temperature = torch.exp(bounded_log_temperature)
        loss = objective_from_temperature(temperature)
        loss.backward()
        optimizer.step()

        score = float(loss.detach().item())
        if score < best_score:
            best_score = score
            best_temperature = float(temperature.detach().item())

    before = float(objective_from_temperature(torch.tensor(1.0)).item())
    after = float(objective_from_temperature(torch.tensor(best_temperature)).item())

    matrix = np.asarray(noise_transition_matrix, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(matrix + np.eye(matrix.shape[0]) * 1e-6)
    return CalibrationFit(
        method="nts",
        temperature=best_temperature,
        objective_name="val_noisy_adaece",
        objective_before=before,
        objective_after=after,
        n_bins=int(n_bins),
        extra={
            "grid_temperature": best_grid_temp,
            "grid_objective": float(scores[best_grid_index]),
            "noise_transition_det_sign": float(sign),
            "noise_transition_logabsdet": float(logdet),
        },
    )


def summarize_noise_transition_matrix(
    noise_transition_matrix: Optional[np.ndarray],
) -> Optional[Dict[str, object]]:
    if noise_transition_matrix is None:
        return None
    matrix = np.asarray(noise_transition_matrix, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(matrix + np.eye(matrix.shape[0]) * 1e-6)
    return {
        "matrix": matrix.tolist(),
        "diag_mean": float(np.mean(np.diag(matrix))),
        "offdiag_mean": float(
            matrix[~np.eye(matrix.shape[0], dtype=bool)].mean()
            if matrix.size > matrix.shape[0]
            else 0.0
        ),
        "row_sums": matrix.sum(axis=1).tolist(),
        "det_sign": float(sign),
        "logabsdet": float(logdet),
        "condition_number": float(np.linalg.cond(matrix + np.eye(matrix.shape[0]) * 1e-6)),
    }


def evaluate_with_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    temperature: float,
    num_classes: int,
    n_bins: int,
) -> Dict[str, object]:
    scaled_logits = apply_temperature_to_logits(logits, temperature)
    probs = softmax_numpy(scaled_logits)
    preds = scaled_logits.argmax(axis=1).astype(np.int64)
    return extend_metrics(
        preds=preds,
        probs=probs,
        targets=targets,
        num_classes=num_classes,
        n_bins=n_bins,
    )


def build_calibrated_eval_payload(
    cfg: Dict[str, object],
    split_metadata: Dict[str, object],
    val_inference: SplitInference,
    test_inference: SplitInference,
    calibration_fit: CalibrationFit,
    noise_summary: Optional[Dict[str, object]],
) -> Dict[str, object]:
    num_classes = int(cfg["num_classes"])
    n_bins = int(calibration_fit.n_bins)
    calibrated_val = evaluate_with_temperature(
        logits=val_inference.logits,
        targets=val_inference.targets,
        temperature=calibration_fit.temperature,
        num_classes=num_classes,
        n_bins=n_bins,
    )
    calibrated_test = evaluate_with_temperature(
        logits=test_inference.logits,
        targets=test_inference.targets,
        temperature=calibration_fit.temperature,
        num_classes=num_classes,
        n_bins=n_bins,
    )
    uncalibrated_val = extend_metrics(
        preds=val_inference.preds,
        probs=val_inference.probs,
        targets=val_inference.targets,
        num_classes=num_classes,
        n_bins=n_bins,
    )
    uncalibrated_test = extend_metrics(
        preds=test_inference.preds,
        probs=test_inference.probs,
        targets=test_inference.targets,
        num_classes=num_classes,
        n_bins=n_bins,
    )

    primary_key = test_inference.mode_name
    uncalibrated_primary_key = f"uncalibrated_{primary_key}"
    calibrated_val_key = f"calibrated_val_{val_inference.mode_name}"
    uncalibrated_val_key = f"uncalibrated_val_{val_inference.mode_name}"

    payload = {
        "method": cfg["experiment"],
        primary_key: _metrics_to_jsonable(calibrated_test),
        uncalibrated_primary_key: _metrics_to_jsonable(uncalibrated_test),
        calibrated_val_key: _metrics_to_jsonable(calibrated_val),
        uncalibrated_val_key: _metrics_to_jsonable(uncalibrated_val),
        "class_names": base.CLASS_NAMES,
        "coarse_names": base.parse_coarse_map(
            cfg["coarse_map"],
            cfg["coarse_names"],
            cfg["num_classes"],
        )[1],
        "confusion_pairs": [
            list(pair) for pair in base.parse_confusion_pairs(cfg.get("confusion_pairs", ""))
        ],
        "oom_retry_final_batch_size": cfg["batch_size"],
        "oom_retry_final_grad_accum_steps": cfg["grad_accum_steps"],
        "split_mode": cfg.get("split_mode", "predefined"),
        "effective_eval_split": split_metadata.get("effective_eval_split"),
        "eval_split_name": split_metadata["eval_split_name"],
        "eval_split_role": split_metadata["eval_split_role"],
        "eval_split_label": split_metadata["eval_split_label"],
        "checkpoint_epoch": split_metadata["checkpoint_epoch"],
        "checkpoint_selection": split_metadata["checkpoint_selection"],
        "loss_name": cfg.get("loss_name"),
        "sampler_mode": cfg.get("sampler_mode"),
        "use_class_weights": bool(cfg.get("use_class_weights", True)),
        "use_shape_distortions": bool(cfg.get("use_shape_distortions", True)),
        "train_logit_adjust_tau": float(cfg.get("train_logit_adjust_tau", 1.0)),
        "eval_logit_adjust_tau": float(cfg.get("eval_logit_adjust_tau", 0.0)),
        "max_train_samples": int(cfg.get("max_train_samples", 0)),
        "max_eval_samples": int(cfg.get("max_eval_samples", 0)),
        "calibration_method": calibration_fit.method,
        "calibration_fit": {
            "temperature": float(calibration_fit.temperature),
            "objective_name": calibration_fit.objective_name,
            "objective_before": float(calibration_fit.objective_before),
            "objective_after": float(calibration_fit.objective_after),
            "n_bins": int(calibration_fit.n_bins),
            "extra": calibration_fit.extra,
            "val_batch_size_used": int(val_inference.batch_size_used),
            "test_batch_size_used": int(test_inference.batch_size_used),
        },
        "noise_transition": noise_summary,
    }
    return payload


def save_payload(payload: Dict[str, object], output_dir: str) -> str:
    out_path = f"{output_dir}/eval_results.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    legacy_out_path = f"{output_dir}/test_results.json"
    if legacy_out_path != out_path:
        with open(legacy_out_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    return out_path

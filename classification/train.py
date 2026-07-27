#!/usr/bin/env python3
"""Train the weak-gated otoscope classifier using predefined train/val splits."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import train_v13_4 as runner


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "final_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the final weak-gated classifier.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "training")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        release_config = json.load(handle)

    experiment = str(release_config["experiment"])
    config = copy.deepcopy(runner.DEFAULT_CFG)
    config.update(runner.EXPERIMENT_PRESETS.get(experiment, {}))
    config.update(release_config)
    config.update(
        {
            "experiment": experiment,
            "data_root": str(args.data_root.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "split_mode": "predefined",
            "calibration_method": "none",
            "max_train_samples": int(args.max_train_samples),
            "max_eval_samples": int(args.max_eval_samples),
        }
    )
    for argument_name, config_name in (
        ("epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("workers", "workers"),
        ("gpu", "gpu"),
        ("seed", "seed"),
        ("warmup_epochs", "warmup_epochs"),
    ):
        value = getattr(args, argument_name)
        if value is not None:
            config[config_name] = value

    if int(config["warmup_epochs"]) < 0:
        raise ValueError("warmup_epochs must be non-negative.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runner.install_v13_4_overrides()

    print("Training uses train.txt and val.txt only.")
    print("Validation-best checkpoints are saved independently for mAP, Acc, and CF1.")
    runner.run_with_oom_retry(config)


if __name__ == "__main__":
    main()

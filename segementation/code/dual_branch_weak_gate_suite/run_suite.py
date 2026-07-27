from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from configs import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
    all_experiment_ids,
    default_paths,
)


def parse_args():
    paths = default_paths()
    parser = argparse.ArgumentParser(description="Run the full dual-branch weak-gate experiment suite.")
    parser.add_argument("--experiments", default="", help="Comma-separated experiment IDs. Empty means run all.")

    parser.add_argument("--data-path", default=paths["data_path"])
    parser.add_argument("--coco-weights", default=paths["coco_weights"])
    parser.add_argument("--output-root", default=paths["output_root"])
    parser.add_argument("--best-source", default="highres", choices=["mid", "highres", "multistage"])

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument("--skip-ready", action="store_true", help="Skip training/testing if output summaries already exist.")
    parser.add_argument("--train-only", action="store_true", help="Run training only and skip test.py.")
    return parser.parse_args()


def resolve_experiments(raw: str) -> List[str]:
    valid = set(all_experiment_ids())
    if not raw.strip():
        return all_experiment_ids()
    selected = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [item for item in selected if item not in valid]
    if unknown:
        raise ValueError(f"Unknown experiment IDs: {unknown}")
    return selected


def run(cmd: List[str], log_path: str, desc: str) -> None:
    print(f"[RUN] {desc}")
    print(f"[CMD] {' '.join(cmd)}")
    with open(log_path, "w", encoding="utf-8", buffering=1) as handle:
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"{desc} failed with code {result.returncode}. See {log_path}")


def main():
    args = parse_args()
    experiments = resolve_experiments(args.experiments)
    os.makedirs(args.output_root, exist_ok=True)
    logs_dir = os.path.join(args.output_root, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    py = sys.executable
    completed = []
    skipped = []
    failed = []

    for experiment in experiments:
        exp_dir = os.path.join(args.output_root, experiment)
        train_summary = os.path.join(exp_dir, "summary.json")
        test_summary = os.path.join(exp_dir, "test_summary.json")

        if args.skip_ready and os.path.isfile(train_summary) and (args.train_only or os.path.isfile(test_summary)):
            print(f"[SKIP] {experiment} is already complete.")
            skipped.append(experiment)
            continue

        train_cmd = [
            py,
            str(SUITE_DIR / "train.py"),
            "--experiment",
            experiment,
            "--best-source",
            args.best_source,
            "--data-path",
            args.data_path,
            "--coco-weights",
            args.coco_weights,
            "--output-root",
            args.output_root,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--weight-decay",
            str(args.weight_decay),
            "--gpu",
            str(args.gpu),
            "--workers",
            str(args.workers),
            "--seed",
            str(args.seed),
        ]

        try:
            run(train_cmd, os.path.join(logs_dir, f"{experiment}_train.log"), f"{experiment} train")
            if not args.train_only:
                test_cmd = [
                    py,
                    str(SUITE_DIR / "test.py"),
                    "--experiment",
                    experiment,
                    "--best-source",
                    args.best_source,
                    "--data-path",
                    args.data_path,
                    "--output-root",
                    args.output_root,
                    "--gpu",
                    str(args.gpu),
                    "--workers",
                    str(args.workers),
                ]
                run(test_cmd, os.path.join(logs_dir, f"{experiment}_test.log"), f"{experiment} test")
            completed.append(experiment)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {experiment}: {exc}")
            failed.append({"experiment": experiment, "error": str(exc)})
            # Continue with the next experiment to avoid losing all progress.

    master_summary = {
        "timestamp": datetime.now().isoformat(),
        "output_root": args.output_root,
        "experiments_requested": experiments,
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "args": vars(args),
    }
    master_path = os.path.join(args.output_root, "suite_master_summary.json")
    with open(master_path, "w", encoding="utf-8") as handle:
        json.dump(master_summary, handle, indent=2)

    print("\n=== SUITE FINISHED ===")
    print(json.dumps(master_summary, indent=2))
    print(f"[DONE] Master summary saved to: {master_path}")


if __name__ == "__main__":
    main()


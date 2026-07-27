"""
Standalone single-image inference script for the final EAR-DeepLab model
(experiment E23_highres_postaspp_boundary_guided_proto_focuscls).

Usage:
    python infer.py --image path/to/image.jpg --output-mask mask.png \
        [--output-color-mask mask_color.png] [--weights ../weights/E23_best_model.pth] \
        [--device cuda]

This reuses the project's own model definition (dual_branch_weak_gate_suite/modeling.py)
and evaluation-time preprocessing (dual_branch_weak_gate_suite/data.py ->
SegEvalTransform), which resizes the shorter side of the image to 520px
(aspect-ratio preserving) and normalizes with ImageNet mean/std, exactly as
used for the officially reported test-set metrics.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
SUITE_DIR = THIS_DIR / "dual_branch_weak_gate_suite"
for p in (str(THIS_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from configs import resolve_experiment  # noqa: E402
from data import build_eval_transform  # noqa: E402
from modeling import DualBranchWeakGateDeepLabV3  # noqa: E402
from pipeline_utils import NUM_SEG_CLASSES, SEG_LABEL_NAMES  # noqa: E402

EXPERIMENT_ID = "E23_highres_postaspp_boundary_guided_proto_focuscls"

# Fixed 8-class color palette, consistent with the project's other deployment
# artifacts (deploy_onnx_paper_final/predict.py).
PALETTE = np.array([
    [0, 0, 0],         # background
    [205, 173, 0],     # Pars tensa
    [0, 176, 240],     # Pars flaccida
    [255, 0, 0],       # Short process of malleus
    [255, 128, 0],     # Handle of malleus
    [128, 0, 255],     # Umbo
    [0, 255, 0],       # Cone of light
    [255, 255, 255],   # Cerumen
], dtype=np.uint8)


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "ema"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def parse_args():
    parser = argparse.ArgumentParser(description="EAR-DeepLab (E23) single-image inference")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--output-mask", required=True, help="Output class-index mask PNG path")
    parser.add_argument("--output-color-mask", default="", help="Optional colorized mask PNG path")
    parser.add_argument(
        "--weights",
        default=str((THIS_DIR / ".." / "weights" / "E23_best_model.pth").resolve()),
        help="Path to the E23 checkpoint (best_model.pth)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    experiment = resolve_experiment(EXPERIMENT_ID, best_source="highres")
    model = DualBranchWeakGateDeepLabV3(experiment, num_classes=NUM_SEG_CLASSES, aux=False)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    if missing or unexpected:
        print(f"[WARN] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    model.to(device).eval()

    eval_transform = build_eval_transform(experiment)  # aspect-preserving resize, shorter side -> 520px

    image = Image.open(args.image).convert("RGB")
    orig_size = image.size  # (W, H)
    # SegEvalTransform expects a paired (image, mask) call; we only need the image
    # branch, so a same-size dummy mask is supplied and discarded afterward.
    dummy_mask = Image.new("L", orig_size, 0)
    image_tensor, _ = eval_transform(image, dummy_mask)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(image_tensor)
        logits = output["out"]  # already upsampled to image_tensor's H,W (resized-520 shorter side)
        pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    pred_img = Image.fromarray(pred, mode="L").resize(orig_size, resample=Image.NEAREST)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_mask)), exist_ok=True)
    pred_img.save(args.output_mask)

    unique, counts = np.unique(pred, return_counts=True)
    class_counts = {SEG_LABEL_NAMES[c]: int(n) for c, n in zip(unique.tolist(), counts.tolist())}
    print("[INFO] Predicted class pixel counts (at model resolution):", class_counts)
    print(f"[OK] Saved class-index mask to: {args.output_mask}")

    if args.output_color_mask:
        color = PALETTE[pred]
        color_img = Image.fromarray(color, mode="RGB").resize(orig_size, resample=Image.NEAREST)
        color_img.save(args.output_color_mask)
        print(f"[OK] Saved colorized mask to: {args.output_color_mask}")


if __name__ == "__main__":
    main()

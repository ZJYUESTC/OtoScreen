"""
Centralized runtime path configuration for the DeepLabV3 + MedSAM project.

The goal is to keep scripts portable across servers:
  - prefer explicit environment variables when provided
  - otherwise infer sensible defaults from the current repo location
  - prefer the current /mnt server layout when available
  - keep older server layouts as legacy fallbacks
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional


SERVER_PROJECT_ROOT = "/mnt/deeplab_v3"
SERVER_SEG_DATA_PATH = "/mnt/label_test"
SERVER_CLS_DATA_ROOT = "/mnt/MobileNet_v3/data_merged"
LEGACY_CLS_DATA_ROOT = "/home/tmp02/zhangjingyang/data_merged"
SERVER_MEDSAM_DIR = os.path.join(SERVER_PROJECT_ROOT, "MedSAM-main")


def _normalize(path: str | os.PathLike[str]) -> str:
    return os.path.normpath(os.path.expanduser(str(path)))


def _first_existing(paths: Iterable[Optional[str]]) -> Optional[str]:
    for path in paths:
        if path and os.path.exists(path):
            return _normalize(path)
    return None


def _env_path(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(name)
        if value:
            return _normalize(value)
    return None


def _resolve_path(default_path: str, *fallbacks: str, env_names: tuple[str, ...] = ()) -> str:
    env_value = _env_path(*env_names)
    if env_value:
        return env_value
    existing = _first_existing([default_path, *fallbacks])
    return existing or _normalize(default_path)


def _expand_voc2007_candidates(base_path: str | os.PathLike[str]) -> list[str]:
    base = _normalize(base_path)
    return [
        os.path.join(base, "VOC2007"),
        os.path.join(base, "VOCdevkit", "VOC2007"),
        os.path.join(base, "data_merged", "VOC2007"),
        os.path.join(base, "data_merged", "VOCdevkit", "VOC2007"),
        os.path.join(base, "MobileNet_v3", "data_merged", "VOCdevkit", "VOC2007"),
        base,
    ]


def _looks_like_cls_root(path: str | os.PathLike[str]) -> bool:
    path = _normalize(path)
    return (
        os.path.isdir(path)
        and os.path.isdir(os.path.join(path, "JPEGImages"))
        and os.path.isdir(os.path.join(path, "Annotations"))
    )


def _resolve_cls_root() -> str:
    env_value = _env_path("CLS_ROOT", "CLS_DATA_ROOT")
    candidates = []
    if env_value:
        candidates.extend(_expand_voc2007_candidates(env_value))

    for base in (
        os.path.join(PROJECT_PARENT, "MobileNet_v3", "data_merged"),
        os.path.join(PROJECT_ROOT, "MobileNet_v3", "data_merged"),
        SERVER_CLS_DATA_ROOT,
        os.path.join(PROJECT_PARENT, "data_merged"),
        os.path.join(PROJECT_ROOT, "data_merged"),
        LEGACY_CLS_DATA_ROOT,
    ):
        candidates.extend(_expand_voc2007_candidates(base))

    existing = next((path for path in candidates if _looks_like_cls_root(path)), None)
    if existing:
        return _normalize(existing)

    existing = _first_existing(candidates)
    return existing or _normalize(os.path.join(PROJECT_PARENT, "data_merged", "VOCdevkit", "VOC2007"))


_THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _normalize(
    _env_path("PROJECT_ROOT", "REPO_ROOT") or _THIS_FILE.parent
)
PROJECT_PARENT = _normalize(Path(PROJECT_ROOT).parent)

CLS_ROOT = _resolve_cls_root()

CLS_IMG_DIR = _resolve_path(
    os.path.join(CLS_ROOT, "JPEGImages"),
    os.path.join(SERVER_CLS_DATA_ROOT, "VOCdevkit", "VOC2007", "JPEGImages"),
    env_names=("CLS_IMG_DIR",),
)

CLS_ANNO_DIR = _resolve_path(
    os.path.join(CLS_ROOT, "Annotations"),
    os.path.join(SERVER_CLS_DATA_ROOT, "VOCdevkit", "VOC2007", "Annotations"),
    env_names=("CLS_ANNO_DIR",),
)

CLS_MAIN_SPLIT_DIR = _resolve_path(
    os.path.join(CLS_ROOT, "ImageSets", "Main"),
    os.path.join(SERVER_CLS_DATA_ROOT, "VOCdevkit", "VOC2007", "ImageSets", "Main"),
    env_names=("CLS_MAIN_SPLIT_DIR",),
)

CLS_MAIN_TRAIN_SPLIT = _resolve_path(
    os.path.join(CLS_MAIN_SPLIT_DIR, "train.txt"),
    os.path.join(SERVER_CLS_DATA_ROOT, "VOCdevkit", "VOC2007", "ImageSets", "Main", "train.txt"),
    env_names=("CLS_MAIN_TRAIN_SPLIT",),
)

CLS_MAIN_VAL_SPLIT = _resolve_path(
    os.path.join(CLS_MAIN_SPLIT_DIR, "val.txt"),
    os.path.join(SERVER_CLS_DATA_ROOT, "VOCdevkit", "VOC2007", "ImageSets", "Main", "val.txt"),
    os.path.join(CLS_MAIN_SPLIT_DIR, "test.txt"),
    env_names=("CLS_MAIN_VAL_SPLIT",),
)

CLS_MAIN_TEST_SPLIT = _resolve_path(
    os.path.join(CLS_MAIN_SPLIT_DIR, "test.txt"),
    os.path.join(SERVER_CLS_DATA_ROOT, "VOCdevkit", "VOC2007", "ImageSets", "Main", "test.txt"),
    env_names=("CLS_MAIN_TEST_SPLIT",),
)

CLS_SPLIT_DIR = _resolve_path(
    os.path.join(PROJECT_ROOT, "cls_data_for_pipeline", "ImageSets"),
    os.path.join(SERVER_PROJECT_ROOT, "cls_data_for_pipeline", "ImageSets"),
    env_names=("CLS_SPLIT_DIR",),
)

SEG_DATA_PATH = _resolve_path(
    os.path.join(PROJECT_PARENT, "label_test"),
    os.path.join(PROJECT_ROOT, "label_test"),
    SERVER_SEG_DATA_PATH,
    env_names=("SEG_DATA_PATH", "SEG_DATA"),
)

COCO_WEIGHTS = _resolve_path(
    os.path.join(PROJECT_PARENT, "weights", "deeplabv3_resnet50_coco.pth"),
    os.path.join(PROJECT_ROOT, "deeplabv3_resnet50_coco.pth"),
    os.path.join(SERVER_PROJECT_ROOT, "deeplabv3_resnet50_coco.pth"),
    env_names=("COCO_WEIGHTS",),
)

BASELINE_WEIGHTS = _resolve_path(
    os.path.join(PROJECT_PARENT, "weights", "E23_best_model.pth"),
    os.path.join(PROJECT_PARENT, "weights", "best_model.pth"),
    os.path.join(PROJECT_ROOT, "best_model.pth"),
    os.path.join(SERVER_PROJECT_ROOT, "best_model.pth"),
    env_names=("BASELINE_WEIGHTS",),
)

PIPELINE_DIR = _resolve_path(
    os.path.join(PROJECT_PARENT, "pipeline_outputs"),
    os.path.join(PROJECT_ROOT, "pipeline_outputs"),
    os.path.join(SERVER_PROJECT_ROOT, "pipeline_outputs"),
    env_names=("PIPELINE_DIR",),
)

ABLATION_ROOT = _resolve_path(
    os.path.join(PROJECT_PARENT, "ablation_runs"),
    os.path.join(PROJECT_ROOT, "ablation_runs"),
    os.path.join(SERVER_PROJECT_ROOT, "ablation_runs"),
    env_names=("ABLATION_ROOT",),
)

MEDSAM_DIR = _resolve_path(
    os.path.join(PROJECT_PARENT, "MedSAM-main"),
    os.path.join(PROJECT_ROOT, "MedSAM-main"),
    SERVER_MEDSAM_DIR,
    env_names=("MEDSAM_DIR",),
)

MEDSAM_WEIGHTS = _resolve_path(
    os.path.join(MEDSAM_DIR, "work_dir", "MedSAM", "medsam_vit_b.pth"),
    os.path.join(SERVER_MEDSAM_DIR, "work_dir", "MedSAM", "medsam_vit_b.pth"),
    env_names=("MEDSAM_WEIGHTS",),
)

SAM_VIT_B_WEIGHTS = _resolve_path(
    os.path.join(PROJECT_PARENT, "weights", "sam_vit_b_01ec64.pth"),
    os.path.join(PROJECT_ROOT, "backbone_weights", "sam_vit_b_01ec64.pth"),
    os.path.join(SERVER_PROJECT_ROOT, "backbone_weights", "sam_vit_b_01ec64.pth"),
    env_names=("SAM_VIT_B_WEIGHTS", "SAM_WEIGHTS"),
)


def as_dict() -> dict[str, str]:
    return {
        "PROJECT_ROOT": PROJECT_ROOT,
        "PROJECT_PARENT": PROJECT_PARENT,
        "CLS_ROOT": CLS_ROOT,
        "CLS_IMG_DIR": CLS_IMG_DIR,
        "CLS_ANNO_DIR": CLS_ANNO_DIR,
        "CLS_MAIN_SPLIT_DIR": CLS_MAIN_SPLIT_DIR,
        "CLS_MAIN_TRAIN_SPLIT": CLS_MAIN_TRAIN_SPLIT,
        "CLS_MAIN_VAL_SPLIT": CLS_MAIN_VAL_SPLIT,
        "CLS_MAIN_TEST_SPLIT": CLS_MAIN_TEST_SPLIT,
        "CLS_SPLIT_DIR": CLS_SPLIT_DIR,
        "SEG_DATA_PATH": SEG_DATA_PATH,
        "COCO_WEIGHTS": COCO_WEIGHTS,
        "BASELINE_WEIGHTS": BASELINE_WEIGHTS,
        "PIPELINE_DIR": PIPELINE_DIR,
        "ABLATION_ROOT": ABLATION_ROOT,
        "MEDSAM_DIR": MEDSAM_DIR,
        "MEDSAM_WEIGHTS": MEDSAM_WEIGHTS,
        "SAM_VIT_B_WEIGHTS": SAM_VIT_B_WEIGHTS,
    }

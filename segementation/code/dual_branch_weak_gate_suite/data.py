from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import transforms as Tseg
try:
    from .curriculum_copypaste import CurriculumCopyPaste
except ImportError:
    from curriculum_copypaste import CurriculumCopyPaste


class SegTrainTransform:
    def __init__(
        self,
        base_size: int = 520,
        crop_size: int = 480,
        augmentor: Optional[CurriculumCopyPaste] = None,
    ):
        min_size = int(0.5 * base_size)
        max_size = int(2.0 * base_size)
        self.augmentor = augmentor
        self.transforms = Tseg.Compose(
            [
                Tseg.RandomResize(min_size, max_size),
                Tseg.RandomHorizontalFlip(0.5),
                Tseg.RandomCrop(crop_size),
                Tseg.ToTensor(),
                Tseg.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def set_epoch(self, epoch: int) -> None:
        if self.augmentor is not None:
            self.augmentor.set_epoch(epoch)

    def __call__(self, image, mask):
        if self.augmentor is not None:
            image, mask = self.augmentor(image, mask)
        return self.transforms(image, mask)


class SegEvalTransform:
    def __init__(self, base_size: int = 520):
        self.transforms = Tseg.Compose(
            [
                Tseg.RandomResize(base_size, base_size),
                Tseg.ToTensor(),
                Tseg.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __call__(self, image, mask):
        return self.transforms(image, mask)


def build_train_transform(
    experiment,
    *,
    image_paths: Optional[Sequence[str]] = None,
    mask_paths: Optional[Sequence[str]] = None,
    total_epochs: int = 150,
) -> SegTrainTransform:
    augmentor = None
    if experiment.use_curriculum_copypaste:
        if not image_paths or not mask_paths:
            raise ValueError("Curriculum copy-paste requires training image/mask paths.")
        augmentor = CurriculumCopyPaste(
            image_paths=image_paths,
            mask_paths=mask_paths,
            rare_class_ids=experiment.rare_class_ids,
            rare_freq_threshold=experiment.rare_freq_threshold,
            max_paste_per_image=experiment.max_paste_per_image,
            paste_prob=experiment.paste_prob,
            total_epochs=total_epochs,
            schedule=experiment.curriculum_schedule,
            overlap_thresh=experiment.copy_paste_overlap_thresh,
        )
    return SegTrainTransform(
        base_size=experiment.train_base_size,
        crop_size=experiment.train_crop_size,
        augmentor=augmentor,
    )


def build_eval_transform(experiment) -> SegEvalTransform:
    return SegEvalTransform(base_size=experiment.eval_base_size)

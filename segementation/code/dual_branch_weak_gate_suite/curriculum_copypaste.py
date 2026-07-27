from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter


CLASS_COLORS = np.asarray(
    [
        [0, 0, 0],
        [205, 173, 0],
        [255, 128, 0],
        [255, 0, 0],
        [0, 128, 255],
        [128, 0, 255],
        [0, 255, 0],
        [255, 255, 255],
    ],
    dtype=np.uint8,
)


@dataclass
class PatchRecord:
    class_id: int
    image: Image.Image
    alpha: Image.Image
    area: int


def _mask_to_color(mask: np.ndarray) -> np.ndarray:
    color = np.zeros(mask.shape + (3,), dtype=np.uint8)
    valid = (mask >= 0) & (mask < len(CLASS_COLORS))
    color[valid] = CLASS_COLORS[mask[valid]]
    color[mask == 255] = np.array([127, 127, 127], dtype=np.uint8)
    return color


class CurriculumCopyPaste:
    def __init__(
        self,
        image_paths: Sequence[str],
        mask_paths: Sequence[str],
        *,
        rare_class_ids: Sequence[int] = (),
        rare_freq_threshold: float = 0.25,
        max_paste_per_image: int = 2,
        paste_prob: float = 0.35,
        total_epochs: int = 150,
        schedule: str = "linear",
        overlap_thresh: float = 0.10,
    ) -> None:
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.max_paste_per_image = int(max_paste_per_image)
        self.base_paste_prob = float(paste_prob)
        self.total_epochs = max(int(total_epochs), 1)
        self.schedule = schedule
        self.base_overlap_thresh = float(overlap_thresh)
        self.current_epoch = 0

        self.class_image_counts: Dict[int, int] = {}
        self.class_pixel_counts: Dict[int, int] = {}
        self.patch_bank: Dict[int, List[PatchRecord]] = {}
        self.rare_class_ids = tuple(
            int(x) for x in rare_class_ids if int(x) > 0
        ) or self._infer_rare_classes(float(rare_freq_threshold))
        self._build_patch_bank()

    def _infer_rare_classes(self, threshold: float) -> Tuple[int, ...]:
        num_images = max(len(self.mask_paths), 1)
        per_class_count = {class_id: 0 for class_id in range(1, 8)}
        for mask_path in self.mask_paths:
            mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
            for class_id in range(1, 8):
                if np.any(mask == class_id):
                    per_class_count[class_id] += 1

        self.class_image_counts = per_class_count.copy()
        rare = [
            class_id
            for class_id, count in per_class_count.items()
            if count / num_images <= threshold
        ]
        return tuple(sorted(rare or [3, 5, 6]))

    def _build_patch_bank(self) -> None:
        for class_id in self.rare_class_ids:
            self.patch_bank[class_id] = []

        for image_path, mask_path in zip(self.image_paths, self.mask_paths):
            image = Image.open(image_path).convert("RGB")
            mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
            for class_id in self.rare_class_ids:
                coords = np.argwhere(mask == class_id)
                pixel_count = int(coords.shape[0])
                self.class_pixel_counts[class_id] = self.class_pixel_counts.get(class_id, 0) + pixel_count
                if pixel_count < 16:
                    continue
                y0, x0 = coords.min(axis=0)
                y1, x1 = coords.max(axis=0) + 1
                crop_box = (int(x0), int(y0), int(x1), int(y1))
                patch_image = image.crop(crop_box)
                alpha_np = (mask[y0:y1, x0:x1] == class_id).astype(np.uint8) * 255
                alpha = Image.fromarray(alpha_np, mode="L")
                self.patch_bank[class_id].append(
                    PatchRecord(
                        class_id=class_id,
                        image=patch_image.copy(),
                        alpha=alpha.copy(),
                        area=pixel_count,
                    )
                )

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _progress(self) -> float:
        raw = self.current_epoch / max(self.total_epochs - 1, 1)
        if self.schedule == "sqrt":
            return math.sqrt(max(raw, 0.0))
        return min(max(raw, 0.0), 1.0)

    def _sample_patch(self) -> PatchRecord | None:
        available_classes = [class_id for class_id in self.rare_class_ids if self.patch_bank.get(class_id)]
        if not available_classes:
            return None
        class_weights = []
        for class_id in available_classes:
            image_count = max(self.class_image_counts.get(class_id, len(self.patch_bank[class_id])), 1)
            class_weights.append(1.0 / image_count)
        class_id = random.choices(available_classes, weights=class_weights, k=1)[0]
        return random.choice(self.patch_bank[class_id])

    def _transform_patch(self, patch: PatchRecord, progress: float) -> Tuple[Image.Image, Image.Image]:
        scale = random.uniform(0.85 - 0.20 * progress, 1.10 + 0.55 * progress)
        angle = random.uniform(-10.0 - 25.0 * progress, 10.0 + 25.0 * progress)

        new_w = max(8, int(round(patch.image.size[0] * scale)))
        new_h = max(8, int(round(patch.image.size[1] * scale)))
        image = patch.image.resize((new_w, new_h), resample=Image.BILINEAR)
        alpha = patch.alpha.resize((new_w, new_h), resample=Image.NEAREST)

        image = image.rotate(angle, resample=Image.BILINEAR, expand=True)
        alpha = alpha.rotate(angle, resample=Image.NEAREST, expand=True)
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.5 + progress))
        return image, alpha

    def _find_position(self, target_np: np.ndarray, alpha_np: np.ndarray, progress: float) -> Tuple[int, int] | None:
        height, width = target_np.shape
        patch_h, patch_w = alpha_np.shape
        if patch_h >= height or patch_w >= width:
            return None

        allowed_overlap = self.base_overlap_thresh + 0.12 * progress
        fg_mask = target_np != 0
        alpha_mask = alpha_np > 127
        alpha_area = max(int(alpha_mask.sum()), 1)

        for _ in range(12):
            top = random.randint(0, height - patch_h)
            left = random.randint(0, width - patch_w)
            crop_fg = fg_mask[top : top + patch_h, left : left + patch_w]
            overlap = float((crop_fg & alpha_mask).sum()) / alpha_area
            if overlap <= allowed_overlap:
                return top, left
        return None

    def __call__(self, image: Image.Image, target: Image.Image) -> Tuple[Image.Image, Image.Image]:
        progress = self._progress()
        current_prob = self.base_paste_prob * (0.35 + 0.65 * progress)
        if random.random() > current_prob:
            return image, target

        image_np = np.asarray(image).copy()
        target_np = np.asarray(target, dtype=np.uint8).copy()
        current_max = max(1, int(round(1 + progress * (self.max_paste_per_image - 1))))
        num_paste = random.randint(1, current_max)

        for _ in range(num_paste):
            patch = self._sample_patch()
            if patch is None:
                break
            patch_image, patch_alpha = self._transform_patch(patch, progress)
            patch_img_np = np.asarray(patch_image, dtype=np.uint8)
            patch_alpha_np = np.asarray(patch_alpha, dtype=np.uint8)
            alpha_mask = patch_alpha_np > 127
            if int(alpha_mask.sum()) < 16:
                continue

            pos = self._find_position(target_np, patch_alpha_np, progress)
            if pos is None:
                continue
            top, left = pos
            patch_h, patch_w = alpha_mask.shape
            region_img = image_np[top : top + patch_h, left : left + patch_w]
            region_mask = target_np[top : top + patch_h, left : left + patch_w]

            alpha_float = (patch_alpha_np.astype(np.float32) / 255.0)[..., None]
            region_img[:] = (
                patch_img_np.astype(np.float32) * alpha_float
                + region_img.astype(np.float32) * (1.0 - alpha_float)
            ).astype(np.uint8)
            region_mask[alpha_mask] = patch.class_id

        return Image.fromarray(image_np), Image.fromarray(target_np, mode="L")

    def save_preview(self, output_dir: str, count: int = 6) -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        original_epoch = self.current_epoch
        original_prob = self.base_paste_prob
        self.set_epoch(int(self.total_epochs * 0.75))
        self.base_paste_prob = 1.0

        sample_indices = list(range(min(count, len(self.image_paths))))
        for idx in sample_indices:
            image = Image.open(self.image_paths[idx]).convert("RGB")
            mask = Image.open(self.mask_paths[idx])
            aug_image, aug_mask = self(image.copy(), mask.copy())

            orig_mask_np = np.asarray(mask, dtype=np.uint8)
            aug_mask_np = np.asarray(aug_mask, dtype=np.uint8)
            orig_mask_img = Image.fromarray(_mask_to_color(orig_mask_np), mode="RGB")
            aug_mask_img = Image.fromarray(_mask_to_color(aug_mask_np), mode="RGB")

            canvas = Image.new("RGB", (image.width * 2, image.height * 2))
            canvas.paste(image, (0, 0))
            canvas.paste(aug_image, (image.width, 0))
            canvas.paste(orig_mask_img.resize(image.size, resample=Image.NEAREST), (0, image.height))
            canvas.paste(aug_mask_img.resize(image.size, resample=Image.NEAREST), (image.width, image.height))
            canvas.save(output / f"preview_{idx:02d}.png")

        self.base_paste_prob = original_prob
        self.set_epoch(original_epoch)

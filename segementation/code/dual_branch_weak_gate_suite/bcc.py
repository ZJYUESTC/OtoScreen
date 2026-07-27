from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from confusion_utils import NUM_SEG_CLASSES, OnlineConfusionTracker, extract_boundary_mask


class BoundaryConfusionLoss(nn.Module):
    def __init__(
        self,
        tracker: OnlineConfusionTracker,
        num_classes: int = NUM_SEG_CLASSES,
        pair_lambda: float = 0.5,
        boundary_width: int = 3,
        boundary_boost: float = 2.0,
    ):
        super().__init__()
        self.tracker = tracker
        self.num_classes = int(num_classes)
        self.pair_lambda = float(pair_lambda)
        self.boundary_width = int(boundary_width)
        self.boundary_boost = float(boundary_boost)
        self.register_buffer("weights", torch.ones(self.num_classes))
        self.register_buffer("pair_mat", torch.zeros(self.num_classes, self.num_classes))

    @torch.no_grad()
    def update(self) -> None:
        weights = self.tracker.confusion_weights()
        weights = weights * self.num_classes / weights.sum().clamp(min=1e-6)
        self.weights.copy_(weights)
        self.pair_mat.copy_(self.tracker.pair_penalty_matrix())

    def forward(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        device = logits.device
        _, num_classes, _, _ = logits.shape

        ce_base = F.cross_entropy(logits, masks, ignore_index=255)

        boundary = extract_boundary_mask(masks, width=self.boundary_width)
        valid_boundary = boundary & (masks >= 0) & (masks < self.num_classes)
        if int(valid_boundary.sum().item()) == 0:
            return ce_base

        gt_boundary = masks[valid_boundary]
        logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, num_classes)
        logits_boundary = logits_flat[valid_boundary.reshape(-1)]

        ce_boundary = F.cross_entropy(
            logits_boundary,
            gt_boundary,
            weight=self.weights.to(device=device, dtype=logits.dtype),
        )

        probs_boundary = F.softmax(logits_boundary.float(), dim=1)
        pair = self.pair_mat.to(device=device, dtype=probs_boundary.dtype)
        top_confused = pair.argmax(dim=1)
        target_k = top_confused[gt_boundary]
        row_ids = torch.arange(len(gt_boundary), device=device)
        prob_leak = probs_boundary[row_ids, target_k]
        strength = pair[gt_boundary, target_k]
        penalty = (strength * prob_leak).mean()

        return ce_base + self.boundary_boost * ce_boundary + self.pair_lambda * penalty


class BoundaryContrastiveLoss(nn.Module):
    def __init__(
        self,
        tracker: OnlineConfusionTracker,
        num_classes: int = NUM_SEG_CLASSES,
        temperature: float = 0.5,
        n_queries: int = 256,
        n_keys: int = 512,
        confidence_threshold: float = 0.97,
        boundary_width: int = 3,
    ):
        super().__init__()
        self.tracker = tracker
        self.num_classes = int(num_classes)
        self.temperature = float(temperature)
        self.n_queries = int(n_queries)
        self.n_keys = int(n_keys)
        self.conf_threshold = float(confidence_threshold)
        self.boundary_width = int(boundary_width)

    def forward(
        self,
        embeddings: torch.Tensor,
        logits: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        device = embeddings.device
        _, embed_dim, feat_h, feat_w = embeddings.shape
        embeddings = embeddings.float()

        masks_ds = F.interpolate(
            masks.unsqueeze(1).float(),
            size=(feat_h, feat_w),
            mode="nearest",
        ).squeeze(1).long()
        logits_ds = F.interpolate(
            logits.float(),
            size=(feat_h, feat_w),
            mode="bilinear",
            align_corners=False,
        )
        boundary = extract_boundary_mask(masks_ds, width=max(1, self.boundary_width // 2))

        emb_flat = embeddings.permute(0, 2, 3, 1).reshape(-1, embed_dim)
        mask_flat = masks_ds.reshape(-1)
        boundary_flat = boundary.reshape(-1)
        conf_flat = logits_ds.softmax(dim=1).max(dim=1)[0].reshape(-1)
        valid = (mask_flat >= 0) & (mask_flat < self.num_classes)

        class_keys = {}
        for cls_id in range(self.num_classes):
            sel = valid & (mask_flat == cls_id)
            idx = sel.nonzero(as_tuple=False).squeeze(1)
            if len(idx) > 0:
                class_keys[cls_id] = emb_flat[idx].mean(dim=0)

        if len(class_keys) < 2:
            return torch.zeros((), device=device, requires_grad=True)

        pair_mat = self.tracker.pair_penalty_matrix().to(device=device, dtype=embeddings.dtype)
        total_loss = torch.zeros((), device=device)
        valid_classes = 0

        for cls_id, pos_key in class_keys.items():
            query_mask = valid & (mask_flat == cls_id) & boundary_flat
            query_idx = query_mask.nonzero(as_tuple=False).squeeze(1)
            if len(query_idx) < 2:
                continue

            query_conf = conf_flat[query_idx]
            hard_mask = query_conf <= self.conf_threshold
            hard_idx = query_idx[hard_mask] if int(hard_mask.sum().item()) > 0 else query_idx

            num_queries = min(self.n_queries, len(hard_idx))
            perm = torch.randperm(len(hard_idx), device=device)[:num_queries]
            selected_queries = hard_idx[perm]
            queries = emb_flat[selected_queries]

            pos_sim = (queries * pos_key.unsqueeze(0)).sum(dim=1) / self.temperature

            neg_classes = [other for other in class_keys if other != cls_id]
            if not neg_classes:
                continue

            conf_scores = torch.stack([pair_mat[cls_id, other] for other in neg_classes]).clamp(min=1e-6)
            conf_probs = conf_scores / conf_scores.sum()
            neg_counts = (conf_probs * self.n_keys).long().clamp(min=1)

            neg_keys_list = []
            for idx_neg, neg_cls in enumerate(neg_classes):
                neg_idx = (valid & (mask_flat == neg_cls)).nonzero(as_tuple=False).squeeze(1)
                if len(neg_idx) == 0:
                    continue
                n_samples = min(int(neg_counts[idx_neg].item()), len(neg_idx))
                neg_perm = torch.randperm(len(neg_idx), device=device)[:n_samples]
                neg_keys_list.append(emb_flat[neg_idx[neg_perm]])

            if not neg_keys_list:
                continue

            neg_keys = torch.cat(neg_keys_list, dim=0)
            neg_sim = (queries @ neg_keys.t()) / self.temperature
            logits_nce = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            labels_nce = torch.zeros(num_queries, dtype=torch.long, device=device)

            total_loss = total_loss + F.cross_entropy(logits_nce, labels_nce)
            valid_classes += 1

        if valid_classes == 0:
            return torch.zeros((), device=device, requires_grad=True)
        return total_loss / valid_classes

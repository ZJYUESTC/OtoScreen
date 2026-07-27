from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_to_size(x: torch.Tensor, size: Tuple[int, int], *, mode: str) -> torch.Tensor:
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode=mode, align_corners=False if mode != "nearest" else None)


def _build_box_mask(scores: torch.Tensor, threshold: float) -> torch.Tensor:
    batch, channels, height, width = scores.shape
    box_mask = torch.ones_like(scores)
    for batch_id in range(batch):
        for channel_id in range(channels):
            score = scores[batch_id, channel_id]
            active = score > threshold
            if not bool(active.any()):
                continue
            coords = active.nonzero(as_tuple=False)
            y0 = int(coords[:, 0].min().item())
            y1 = int(coords[:, 0].max().item()) + 1
            x0 = int(coords[:, 1].min().item())
            x1 = int(coords[:, 1].max().item()) + 1
            channel_mask = torch.zeros_like(score)
            channel_mask[y0:y1, x0:x1] = 1.0
            box_mask[batch_id, channel_id] = channel_mask
    return box_mask


def _sinkhorn_normalize(mat: torch.Tensor, iters: int, eps: float = 1e-6) -> torch.Tensor:
    out = mat.clamp_min(eps)
    for _ in range(iters):
        out = out / out.sum(dim=1, keepdim=True).clamp_min(eps)
        out = out / out.sum(dim=2, keepdim=True).clamp_min(eps)
    return out


class AffinityRefinement(nn.Module):
    def __init__(
        self,
        *,
        refine_target: str = "logits",
        affinity_resolution: int = 32,
        sinkhorn_iters: int = 3,
        sinkhorn_temp: float = 0.1,
        box_threshold: float = 0.4,
    ):
        super().__init__()
        if refine_target not in {"logits", "boundary", "both"}:
            raise ValueError(f"Unsupported refine_target: {refine_target}")
        self.refine_target = refine_target
        self.affinity_resolution = int(affinity_resolution)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sinkhorn_temp = float(sinkhorn_temp)
        self.box_threshold = float(box_threshold)

    def _affinity_size(self, feature: torch.Tensor) -> Tuple[int, int]:
        if self.affinity_resolution <= 0:
            return feature.shape[-2:]
        size = min(self.affinity_resolution, feature.shape[-2], feature.shape[-1])
        return size, size

    def _build_refine_matrix(self, feature: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = feature.shape
        feature = F.normalize(feature.flatten(2), dim=1)
        feature_t = feature.transpose(1, 2)
        similarity = torch.bmm(feature_t, feature)
        affinity = torch.exp((similarity / max(self.sinkhorn_temp, 1e-6)).clamp(min=-20.0, max=20.0))
        d_mat = _sinkhorn_normalize(affinity, self.sinkhorn_iters)
        high_order = torch.bmm(d_mat, d_mat.transpose(1, 2))
        refine_mat = torch.maximum(d_mat, high_order)
        refine_mat = refine_mat / refine_mat.sum(dim=2, keepdim=True).clamp_min(1e-6)
        return refine_mat.view(batch, -1, refine_mat.shape[-1])

    def _refine_logits(self, refine_mat: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        affinity_size = int(refine_mat.shape[-1] ** 0.5)
        lowres_logits = _normalize_to_size(logits, (affinity_size, affinity_size), mode="bilinear")
        probs = F.softmax(lowres_logits, dim=1)
        box_mask = _build_box_mask(probs.detach(), self.box_threshold)
        probs_flat = probs.flatten(2).transpose(1, 2)
        refined = torch.bmm(refine_mat, probs_flat).transpose(1, 2).reshape_as(probs)
        refined = box_mask * refined + (1.0 - box_mask) * probs
        refined_sum = refined.sum(dim=1, keepdim=True)
        refined = torch.where(refined_sum > 1e-6, refined / refined_sum.clamp_min(1e-6), probs)
        refined = refined.clamp(min=1e-6)
        refined_logits = torch.log(refined)
        return _normalize_to_size(refined_logits, logits.shape[-2:], mode="bilinear")

    def _refine_boundary(self, refine_mat: torch.Tensor, boundary_logits: torch.Tensor) -> torch.Tensor:
        affinity_size = int(refine_mat.shape[-1] ** 0.5)
        lowres_boundary = _normalize_to_size(boundary_logits, (affinity_size, affinity_size), mode="bilinear")
        probs = torch.sigmoid(lowres_boundary)
        box_mask = _build_box_mask(probs.detach(), self.box_threshold)
        probs_flat = probs.flatten(2).transpose(1, 2)
        refined = torch.bmm(refine_mat, probs_flat).transpose(1, 2).reshape_as(probs)
        refined = box_mask * refined + (1.0 - box_mask) * probs
        refined = refined.clamp(min=1e-5, max=1.0 - 1e-5)
        refined_logits = torch.logit(refined)
        return _normalize_to_size(refined_logits, boundary_logits.shape[-2:], mode="bilinear")

    def forward(
        self,
        feature: torch.Tensor,
        *,
        logits: Optional[torch.Tensor] = None,
        boundary_logits: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        affinity_size = self._affinity_size(feature)
        affinity_feature = _normalize_to_size(feature, affinity_size, mode="bilinear")
        refine_mat = self._build_refine_matrix(affinity_feature)

        outputs: dict[str, torch.Tensor] = {}
        if self.refine_target in {"logits", "both"} and logits is not None:
            outputs["logits"] = self._refine_logits(refine_mat, logits)
        if self.refine_target in {"boundary", "both"} and boundary_logits is not None:
            outputs["boundary"] = self._refine_boundary(refine_mat, boundary_logits)
        outputs["affinity_resolution"] = torch.tensor(affinity_size[0], device=feature.device)
        return outputs

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resize_labels(labels: torch.Tensor, size: Tuple[int, int], ignore_index: int = 255) -> torch.Tensor:
    valid = labels.ne(ignore_index).unsqueeze(1).float()
    resized = F.interpolate(labels.unsqueeze(1).float(), size=size, mode="nearest").squeeze(1).long()
    valid_resized = F.interpolate(valid, size=size, mode="nearest").squeeze(1) > 0.5
    resized = torch.where(valid_resized, resized, torch.full_like(resized, ignore_index))
    return resized


def sinkhorn_transport(cost: torch.Tensor, iterations: int = 3, epsilon: float = 0.05) -> torch.Tensor:
    if cost.numel() == 0:
        return cost
    eps = max(float(epsilon), 1e-6)
    q = torch.exp(-cost / eps)
    q = q / q.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)

    bsz, num_pixels, num_proto = q.shape
    row_target = torch.full(
        (bsz, num_pixels),
        1.0 / max(num_pixels, 1),
        device=q.device,
        dtype=q.dtype,
    )
    col_target = torch.full(
        (bsz, num_proto),
        1.0 / max(num_proto, 1),
        device=q.device,
        dtype=q.dtype,
    )

    for _ in range(max(int(iterations), 1)):
        q = q * (row_target / q.sum(dim=2).clamp_min(1e-6)).unsqueeze(-1)
        q = q * (col_target / q.sum(dim=1).clamp_min(1e-6)).unsqueeze(1)
    return q


class PrototypeMemory(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_prototypes: int,
        channels: int,
        momentum: float = 0.999,
        ignore_index: int = 255,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_prototypes = int(num_prototypes)
        self.channels = int(channels)
        self.momentum = float(momentum)
        self.ignore_index = int(ignore_index)
        self.eps = float(eps)

        self.register_buffer(
            "prototypes",
            torch.zeros(self.num_classes, self.num_prototypes, self.channels),
        )
        self.register_buffer(
            "prototype_valid",
            torch.zeros(self.num_classes, self.num_prototypes, dtype=torch.bool),
        )
        self.register_buffer(
            "prototype_updates",
            torch.zeros(self.num_classes, self.num_prototypes),
        )

    @torch.no_grad()
    def reset_memory(self) -> None:
        self.prototypes.zero_()
        self.prototype_valid.zero_()
        self.prototype_updates.zero_()

    @torch.no_grad()
    def _update_slot(self, class_id: int, new_proto: torch.Tensor) -> None:
        valid_slots = self.prototype_valid[class_id]
        if not bool(valid_slots.any()):
            slot = 0
        elif bool((~valid_slots).any()):
            slot = int((~valid_slots).nonzero(as_tuple=False)[0].item())
        else:
            bank = F.normalize(self.prototypes[class_id], dim=-1, eps=self.eps)
            sims = torch.mv(bank, new_proto)
            slot = int(torch.argmax(sims).item())

        if not bool(self.prototype_valid[class_id, slot]):
            self.prototypes[class_id, slot].copy_(new_proto)
            self.prototype_valid[class_id, slot] = True
        else:
            updated = self.momentum * self.prototypes[class_id, slot] + (1.0 - self.momentum) * new_proto
            self.prototypes[class_id, slot].copy_(F.normalize(updated, dim=0, eps=self.eps))
        self.prototype_updates[class_id, slot] += 1.0

    @torch.no_grad()
    def update(self, feature_map: torch.Tensor, labels: torch.Tensor) -> None:
        resized_labels = _resize_labels(labels, feature_map.shape[-2:], ignore_index=self.ignore_index)
        features = F.normalize(feature_map.detach(), dim=1, eps=self.eps)

        batch_size = int(features.shape[0])
        for batch_idx in range(batch_size):
            present = torch.unique(resized_labels[batch_idx])
            for class_id_tensor in present:
                class_id = int(class_id_tensor.item())
                if class_id == self.ignore_index or class_id < 0 or class_id >= self.num_classes:
                    continue
                class_mask = resized_labels[batch_idx].eq(class_id)
                if int(class_mask.sum().item()) == 0:
                    continue
                proto = features[batch_idx, :, class_mask].mean(dim=1)
                proto = F.normalize(proto, dim=0, eps=self.eps)
                self._update_slot(class_id, proto)

    def active_bank(self) -> Tuple[torch.Tensor, torch.Tensor]:
        class_ids = (
            torch.arange(self.num_classes, device=self.prototypes.device)
            .unsqueeze(1)
            .expand(self.num_classes, self.num_prototypes)
            .reshape(-1)
        )
        valid = self.prototype_valid.reshape(-1)
        if not bool(valid.any()):
            empty_bank = self.prototypes.new_zeros((0, self.channels))
            empty_classes = class_ids.new_zeros((0,))
            return empty_bank, empty_classes
        bank = F.normalize(self.prototypes.reshape(-1, self.channels)[valid], dim=-1, eps=self.eps)
        active_classes = class_ids[valid]
        return bank, active_classes


class PrototypeHead(nn.Module):
    def __init__(
        self,
        num_classes: int,
        temp: float = 0.1,
        use_ot: bool = False,
        ot_iters: int = 3,
        ot_eps: float = 0.05,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.temp = float(temp)
        self.use_ot = bool(use_ot)
        self.ot_iters = int(ot_iters)
        self.ot_eps = float(ot_eps)
        self.eps = float(eps)

    def _classwise_logsumexp(self, proto_scores: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        batch, num_pixels, _ = proto_scores.shape
        class_scores = proto_scores.new_full((batch, num_pixels, self.num_classes), -1e4)
        for class_id in range(self.num_classes):
            class_mask = class_ids.eq(class_id)
            if bool(class_mask.any()):
                class_scores[..., class_id] = torch.logsumexp(proto_scores[..., class_mask], dim=-1)
        return class_scores

    def _classwise_ot_scores(self, similarity: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        assign_cost = 1.0 - (similarity + 1.0) * 0.5
        transport = sinkhorn_transport(assign_cost, iterations=self.ot_iters, epsilon=self.ot_eps)
        assignment = transport / transport.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        sim_scores = similarity / max(self.temp, self.eps)

        batch, num_pixels, _ = similarity.shape
        class_scores = similarity.new_full((batch, num_pixels, self.num_classes), -1e4)
        for class_id in range(self.num_classes):
            class_mask = class_ids.eq(class_id)
            if bool(class_mask.any()):
                class_prob = assignment[..., class_mask].sum(dim=-1)
                class_sim = torch.logsumexp(sim_scores[..., class_mask], dim=-1)
                class_scores[..., class_id] = torch.log(class_prob.clamp_min(self.eps)) + class_sim
        return class_scores

    def forward(self, feature_map: torch.Tensor, memory: PrototypeMemory) -> torch.Tensor:
        batch, _, height, width = feature_map.shape
        bank, class_ids = memory.active_bank()
        if bank.shape[0] == 0:
            return feature_map.new_zeros((batch, self.num_classes, height, width))

        pixel_features = F.normalize(feature_map.flatten(2).transpose(1, 2), dim=-1, eps=self.eps)
        similarity = torch.einsum("bnc,pc->bnp", pixel_features, bank)

        if self.use_ot and bank.shape[0] > 1:
            class_scores = self._classwise_ot_scores(similarity, class_ids)
        else:
            proto_scores = similarity / max(self.temp, self.eps)
            class_scores = self._classwise_logsumexp(proto_scores, class_ids)

        return class_scores.permute(0, 2, 1).reshape(batch, self.num_classes, height, width)

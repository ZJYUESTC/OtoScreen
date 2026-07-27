from __future__ import annotations

import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deeplabv3_model import ASPP, FCNHead

try:
    from .affinity import AffinityRefinement
    from .backbones import build_backbone
    from .configs import ExperimentSpec
    from .prototype import PrototypeHead, PrototypeMemory
except ImportError:
    from affinity import AffinityRefinement
    from backbones import build_backbone
    from configs import ExperimentSpec
    from prototype import PrototypeHead, PrototypeMemory


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "ema"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def load_coco_weights(model: nn.Module, checkpoint_path: str) -> Tuple[int, int]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = _extract_state_dict(ckpt)
    own = model.state_dict()
    loaded = 0
    for key, value in state.items():
        if key in own and hasattr(value, "shape") and own[key].shape == value.shape:
            own[key] = value
            loaded += 1
    model.load_state_dict(own, strict=False)
    return loaded, len(own)


def _align_like(feature: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if feature.shape[-2:] == ref.shape[-2:]:
        return feature
    return F.interpolate(feature, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
    ):
        if padding is None:
            padding = ((kernel_size - 1) // 2) * dilation
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ProjectionHead(nn.Module):
    def __init__(self, in_channels: int = 2048, hidden: int = 512, out_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_dim, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(x), dim=1)


class GenericLocalBranch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden = max(min(in_channels, out_channels) // 2, 64)
        self.blocks = nn.Sequential(
            ConvBNAct(in_channels, hidden, kernel_size=3),
            ConvBNAct(hidden, hidden, kernel_size=3),
            ConvBNAct(hidden, out_channels, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.blocks(x), {}


class BoundaryLocalBranch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden = max(min(in_channels, out_channels) // 2, 64)
        self.blocks = nn.Sequential(
            ConvBNAct(in_channels, hidden, kernel_size=3),
            ConvBNAct(hidden, hidden, kernel_size=3, dilation=2),
            ConvBNAct(hidden, hidden, kernel_size=3),
            ConvBNAct(hidden, out_channels, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.blocks(x), {}


class BoundaryGuidedLocalBranch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden = max(min(in_channels, out_channels) // 2, 64)
        self.shared = nn.Sequential(
            ConvBNAct(in_channels, hidden, kernel_size=3),
            ConvBNAct(hidden, hidden, kernel_size=3),
            ConvBNAct(hidden, hidden, kernel_size=3, dilation=2),
        )
        self.detail_proj = ConvBNAct(hidden, out_channels, kernel_size=1, padding=0)
        self.boundary_head = nn.Sequential(
            ConvBNAct(hidden, hidden, kernel_size=3),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        shared = self.shared(x)
        boundary_logits = self.boundary_head(shared)
        boundary_prob = torch.sigmoid(boundary_logits)
        detail_feature = self.detail_proj(shared) * (1.0 + boundary_prob)
        return detail_feature, {"boundary": boundary_logits, "boundary_prob": boundary_prob}


class TopKGuidedLocalBranch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, topk_ratio: float = 0.10, topk_boost: float = 1.00):
        super().__init__()
        hidden = max(min(in_channels, out_channels) // 2, 64)
        self.trunk = nn.Sequential(
            ConvBNAct(in_channels, hidden, kernel_size=3),
            ConvBNAct(hidden, hidden, kernel_size=3),
        )
        self.score = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        self.output_proj = ConvBNAct(hidden, out_channels, kernel_size=1, padding=0)
        self.topk_ratio = float(topk_ratio)
        self.topk_boost = float(topk_boost)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        feature = self.trunk(x)
        score_map = self.score(feature)

        b, _, h, w = score_map.shape
        num_tokens = h * w
        k = max(1, int(num_tokens * self.topk_ratio))
        k = min(k, num_tokens)

        flat_score = score_map.flatten(1)
        topk_idx = torch.topk(flat_score, k=k, dim=1).indices
        topk_mask = torch.zeros_like(flat_score)
        topk_mask.scatter_(1, topk_idx, 1.0)
        topk_mask = topk_mask.view(b, 1, h, w)

        soft_mask = F.avg_pool2d(topk_mask, kernel_size=3, stride=1, padding=1)
        enhanced = feature * (1.0 + self.topk_boost * soft_mask)
        output = self.output_proj(enhanced)
        extras = {"local_score_map": score_map, "topk_mask": soft_mask}
        return output, extras


class MultiStageLocalBranch(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.layer2_proj = ConvBNAct(512, out_channels, kernel_size=1, padding=0)
        self.layer3_proj = ConvBNAct(1024, out_channels, kernel_size=1, padding=0)
        self.fuse = nn.Sequential(
            ConvBNAct(out_channels * 2, out_channels, kernel_size=3),
            ConvBNAct(out_channels, out_channels, kernel_size=1, padding=0),
        )

    def forward(self, layer2: torch.Tensor, layer3: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        feat2 = self.layer2_proj(layer2)
        feat3 = self.layer3_proj(layer3)
        feat2 = _align_like(feat2, feat3)
        fused = self.fuse(torch.cat([feat2, feat3], dim=1))
        return fused, {}


class ConcatFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0),
            nn.Dropout2d(p=0.1),
        )

    def forward(
        self,
        global_feature: torch.Tensor,
        local_feature: torch.Tensor,
        boundary_feature: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        fused = self.fuse(torch.cat([global_feature, local_feature], dim=1))
        return fused, None


class WeakGatedFusion(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int = 128,
        alpha_max: float = 0.10,
        alpha_init: float = 0.04,
    ):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.local_proj = ConvBNAct(channels, channels, kernel_size=1, padding=0)
        self.gate = nn.Sequential(
            ConvBNAct(channels * 2, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

        if self.alpha_max <= 1e-8:
            bias = 0.0
        else:
            ratio = max(min(alpha_init / self.alpha_max, 0.999), 0.001)
            bias = math.log(ratio / (1.0 - ratio))
        self.gate_bias = nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    def forward(
        self,
        global_feature: torch.Tensor,
        local_feature: torch.Tensor,
        boundary_feature: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        local_refine = self.local_proj(local_feature)
        raw_gate = self.gate(torch.cat([global_feature, local_feature], dim=1))
        raw_gate = raw_gate + self.gate_bias.view(1, 1, 1, 1)
        gate = torch.sigmoid(raw_gate) * self.alpha_max
        fused = global_feature + gate * local_refine
        return fused, gate


class BoundaryGuidedWeakGatedFusion(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int = 128,
        alpha_max: float = 0.10,
        alpha_init: float = 0.04,
        boundary_gate_boost: float = 1.00,
    ):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.boundary_gate_boost = float(boundary_gate_boost)
        self.local_proj = ConvBNAct(channels, channels, kernel_size=1, padding=0)
        self.gate = nn.Sequential(
            ConvBNAct(channels * 2, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

        if self.alpha_max <= 1e-8:
            bias = 0.0
        else:
            ratio = max(min(alpha_init / self.alpha_max, 0.999), 0.001)
            bias = math.log(ratio / (1.0 - ratio))
        self.gate_bias = nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    def forward(
        self,
        global_feature: torch.Tensor,
        local_feature: torch.Tensor,
        boundary_feature: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        local_refine = self.local_proj(local_feature)
        raw_gate = self.gate(torch.cat([global_feature, local_feature], dim=1))
        raw_gate = raw_gate + self.gate_bias.view(1, 1, 1, 1)
        weak_gate = torch.sigmoid(raw_gate) * self.alpha_max

        if boundary_feature is None:
            guided_gate = weak_gate
        else:
            boundary_prob = torch.sigmoid(_align_like(boundary_feature, weak_gate))
            guided_gate = torch.clamp(
                weak_gate * (1.0 + self.boundary_gate_boost * boundary_prob),
                max=self.alpha_max,
            )

        fused = global_feature + guided_gate * local_refine
        return fused, guided_gate


class DualBranchWeakGateDeepLabV3(nn.Module):
    def __init__(self, spec: ExperimentSpec, num_classes: int, aux: bool = True):
        super().__init__()
        self.spec = spec
        self.num_classes = int(num_classes)
        self.aux_enabled = bool(aux)

        self.backbone = build_backbone(spec)
        self.aux_classifier = FCNHead(1024, self.num_classes) if self.aux_enabled else None

        self.aspp = ASPP(2048, [12, 24, 36], out_channels=256)
        self.pre_head = ConvBNAct(256, 256, kernel_size=3)
        self.classifier = nn.Conv2d(256, self.num_classes, kernel_size=1, bias=True)
        self.proj = None
        if spec.use_bcc_contrast:
            self.proj = ProjectionHead(
                in_channels=2048,
                hidden=spec.bcc_projection_hidden,
                out_dim=spec.bcc_projection_dim,
            )
        self.affinity_refine = None
        if spec.use_affinity_refine:
            self.affinity_refine = AffinityRefinement(
                refine_target=spec.refine_target,
                affinity_resolution=spec.affinity_resolution,
                sinkhorn_iters=spec.sinkhorn_iters,
                sinkhorn_temp=spec.sinkhorn_temp,
                box_threshold=spec.affinity_box_threshold,
            )
        self.prototype_memory = None
        self.prototype_head = None
        if spec.use_prototype_head:
            proto_channels = self._prototype_feature_channels(spec)
            self.prototype_memory = PrototypeMemory(
                num_classes=self.num_classes,
                num_prototypes=spec.num_prototypes,
                channels=proto_channels,
                momentum=spec.proto_momentum,
            )
            self.prototype_head = PrototypeHead(
                num_classes=self.num_classes,
                temp=spec.proto_temp,
                use_ot=spec.use_ot,
                ot_iters=spec.proto_ot_iters,
                ot_eps=spec.proto_ot_eps,
            )

        if spec.fusion_location == "pre_aspp":
            fusion_channels = 2048
        elif spec.fusion_location in {"post_aspp", "pre_head"}:
            fusion_channels = 256
        else:
            raise ValueError(f"Unsupported fusion location: {spec.fusion_location}")

        self.local_branch = self._build_local_branch(spec, fusion_channels)
        self.fusion = self._build_fusion(spec, fusion_channels)

    @staticmethod
    def _build_local_from_type(spec: ExperimentSpec, in_channels: int, out_channels: int) -> nn.Module:
        if spec.local_branch_type == "generic":
            return GenericLocalBranch(in_channels, out_channels)
        if spec.local_branch_type == "boundary":
            return BoundaryLocalBranch(in_channels, out_channels)
        if spec.local_branch_type == "boundary_guided":
            return BoundaryGuidedLocalBranch(in_channels, out_channels)
        if spec.local_branch_type == "topk_guided":
            return TopKGuidedLocalBranch(
                in_channels=in_channels,
                out_channels=out_channels,
                topk_ratio=spec.topk_ratio,
                topk_boost=spec.topk_boost,
            )
        raise ValueError(f"Unsupported local branch type: {spec.local_branch_type}")

    def _build_local_branch(self, spec: ExperimentSpec, out_channels: int) -> nn.Module:
        if spec.local_source == "mid":
            return self._build_local_from_type(spec, in_channels=1024, out_channels=out_channels)
        if spec.local_source == "highres":
            return self._build_local_from_type(spec, in_channels=512, out_channels=out_channels)
        if spec.local_source == "multistage":
            return MultiStageLocalBranch(out_channels=out_channels)
        raise ValueError(f"Unsupported local source: {spec.local_source}")

    @staticmethod
    def _build_fusion(spec: ExperimentSpec, channels: int) -> nn.Module:
        if spec.fusion_type == "concat":
            return ConcatFusion(channels)
        if spec.fusion_type == "weak_gated":
            return WeakGatedFusion(
                channels=channels,
                hidden_channels=spec.weak_gate_hidden_channels,
                alpha_max=spec.alpha_max,
                alpha_init=spec.alpha_init,
            )
        if spec.fusion_type == "boundary_weak_gated":
            return BoundaryGuidedWeakGatedFusion(
                channels=channels,
                hidden_channels=spec.weak_gate_hidden_channels,
                alpha_max=spec.alpha_max,
                alpha_init=spec.alpha_init,
                boundary_gate_boost=spec.boundary_gate_boost,
            )
        raise ValueError(f"Unsupported fusion type: {spec.fusion_type}")

    def _build_local_feature(
        self, layer2: torch.Tensor, layer3: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.spec.local_source == "multistage":
            return self.local_branch(layer2, layer3)
        if self.spec.local_source == "mid":
            return self.local_branch(layer3)
        if self.spec.local_source == "highres":
            return self.local_branch(layer2)
        raise ValueError(f"Unsupported local source: {self.spec.local_source}")

    @staticmethod
    def _prototype_feature_channels(spec: ExperimentSpec) -> int:
        if spec.proto_feature_layer == "layer3":
            return 1024
        if spec.proto_feature_layer == "backbone_out":
            return 2048
        if spec.proto_feature_layer == "aspp":
            return 256
        if spec.proto_feature_layer == "pre_head":
            return 256
        if spec.proto_feature_layer == "fused":
            if spec.fusion_location == "pre_aspp":
                return 2048
            return 256
        raise ValueError(f"Unsupported proto feature layer: {spec.proto_feature_layer}")

    def _select_prototype_feature(
        self,
        *,
        layer3: torch.Tensor,
        global_out: torch.Tensor,
        aspp_feature: torch.Tensor,
        fused_stage: torch.Tensor,
        pre_head_feature: torch.Tensor,
    ) -> torch.Tensor:
        layer_name = self.spec.proto_feature_layer
        if layer_name == "layer3":
            return layer3
        if layer_name == "backbone_out":
            return global_out
        if layer_name == "aspp":
            return aspp_feature
        if layer_name == "fused":
            return fused_stage
        if layer_name == "pre_head":
            return pre_head_feature
        raise ValueError(f"Unsupported proto feature layer: {layer_name}")

    def forward(
        self,
        x: torch.Tensor,
        prototype_labels: Optional[torch.Tensor] = None,
        update_prototypes: bool = False,
    ) -> Dict[str, torch.Tensor]:
        input_shape = x.shape[-2:]
        features = self.backbone(x)

        layer2 = features["layer2"]
        layer3 = features["layer3"]
        global_out = features["out"]

        local_feature, local_extras = self._build_local_feature(layer2, layer3)
        boundary_feature = local_extras.get("boundary")
        gate_map = None

        if self.spec.fusion_location == "pre_aspp":
            local_stage = _align_like(local_feature, global_out)
            fused_stage, gate_map = self.fusion(global_out, local_stage, boundary_feature)
            aspp_feature = self.aspp(fused_stage)
            pre_head_feature = self.pre_head(aspp_feature)
            logits = self.classifier(pre_head_feature)

        elif self.spec.fusion_location == "post_aspp":
            aspp_feature = self.aspp(global_out)
            local_stage = _align_like(local_feature, aspp_feature)
            fused_stage, gate_map = self.fusion(aspp_feature, local_stage, boundary_feature)
            pre_head_feature = self.pre_head(fused_stage)
            logits = self.classifier(pre_head_feature)

        elif self.spec.fusion_location == "pre_head":
            aspp_feature = self.aspp(global_out)
            pre_head_feature = self.pre_head(aspp_feature)
            local_stage = _align_like(local_feature, pre_head_feature)
            fused_stage, gate_map = self.fusion(pre_head_feature, local_stage, boundary_feature)
            logits = self.classifier(fused_stage)
        else:
            raise ValueError(f"Unsupported fusion location: {self.spec.fusion_location}")

        if self.affinity_refine is not None:
            refined = self.affinity_refine(
                fused_stage,
                logits=logits,
                boundary_logits=boundary_feature,
            )
            logits = refined.get("logits", logits)
            if "boundary" in refined:
                local_extras["boundary"] = refined["boundary"]
            if "affinity_resolution" in refined:
                local_extras["affinity_resolution"] = refined["affinity_resolution"]

        proto_logits = None
        if self.prototype_head is not None and self.prototype_memory is not None:
            proto_feature = self._select_prototype_feature(
                layer3=layer3,
                global_out=global_out,
                aspp_feature=aspp_feature,
                fused_stage=fused_stage,
                pre_head_feature=pre_head_feature,
            )
            if self.training and update_prototypes and prototype_labels is not None:
                self.prototype_memory.update(proto_feature, prototype_labels)
            proto_logits = self.prototype_head(proto_feature, self.prototype_memory)

        result = OrderedDict()
        result["out"] = F.interpolate(logits, size=input_shape, mode="bilinear", align_corners=False)
        if proto_logits is not None:
            result["proto_logits"] = F.interpolate(
                proto_logits,
                size=input_shape,
                mode="bilinear",
                align_corners=False,
            )
        if self.proj is not None:
            result["proj"] = self.proj(global_out)

        if self.aux_classifier is not None:
            aux_logits = self.aux_classifier(layer3)
            result["aux"] = F.interpolate(aux_logits, size=input_shape, mode="bilinear", align_corners=False)

        if gate_map is not None:
            result["gate"] = F.interpolate(gate_map, size=input_shape, mode="bilinear", align_corners=False)

        for key, value in local_extras.items():
            if torch.is_tensor(value) and value.dim() == 4:
                result[key] = F.interpolate(value, size=input_shape, mode="bilinear", align_corners=False)
            elif torch.is_tensor(value):
                result[key] = value

        return result

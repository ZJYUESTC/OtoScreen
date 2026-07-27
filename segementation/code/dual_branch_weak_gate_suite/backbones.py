from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.deeplabv3_model import IntermediateLayerGetter
from src.resnet_backbone import resnet50


class ConvAdapter(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DINOv2Backbone(nn.Module):
    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        freeze_backbone: bool = True,
        patch_size: int = 14,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.freeze_backbone = bool(freeze_backbone)
        self.patch_size = int(patch_size)

        cache_repo = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
        if cache_repo.exists():
            self.vit = torch.hub.load(str(cache_repo), model_name, source="local")
        else:
            self.vit = torch.hub.load("facebookresearch/dinov2", model_name)
        if self.freeze_backbone:
            for param in self.vit.parameters():
                param.requires_grad = False
            self.vit.eval()

        embed_dim = int(getattr(self.vit, "embed_dim", 768))
        self.layer2_adapter = ConvAdapter(embed_dim, 512)
        self.layer3_adapter = ConvAdapter(embed_dim, 1024)
        self.out_adapter = ConvAdapter(embed_dim, 2048)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.vit.eval()
        return self

    def _resize_input(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        target_h = max(self.patch_size, round(height / self.patch_size) * self.patch_size)
        target_w = max(self.patch_size, round(width / self.patch_size) * self.patch_size)
        if target_h == height and target_w == width:
            return x
        return F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        resized = self._resize_input(x)
        ctx = torch.no_grad() if self.freeze_backbone else nullcontext()
        with ctx:
            inter = self.vit.get_intermediate_layers(resized, n=3, reshape=True)

        layer2_raw, layer3_raw, out_raw = inter
        return {
            "layer2": self.layer2_adapter(layer2_raw),
            "layer3": self.layer3_adapter(layer3_raw),
            "out": self.out_adapter(out_raw),
        }


class SAMViTBackbone(nn.Module):
    def __init__(
        self,
        checkpoint: str,
        freeze_backbone: bool = True,
        image_size: int = 1024,
    ) -> None:
        super().__init__()
        from segment_anything import sam_model_registry

        self.freeze_backbone = bool(freeze_backbone)
        self.image_size = int(image_size)
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint)
        self.encoder = sam.image_encoder
        if self.freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

        embed_dim = 256
        self.layer2_adapter = ConvAdapter(embed_dim, 512)
        self.layer3_adapter = ConvAdapter(embed_dim, 1024)
        self.out_adapter = ConvAdapter(embed_dim, 2048)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        resized = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        ctx = torch.no_grad() if self.freeze_backbone else nullcontext()
        with ctx:
            raw = self.encoder(resized)
        return {
            "layer2": self.layer2_adapter(raw),
            "layer3": self.layer3_adapter(raw),
            "out": self.out_adapter(raw),
        }


def build_backbone(spec) -> nn.Module:
    if spec.backbone == "resnet50_coco":
        return_layers = {"layer4": "out", "layer3": "layer3", "layer2": "layer2"}
        backbone = resnet50(pretrain_backbone=False, replace_stride_with_dilation=[False, True, True])
        return IntermediateLayerGetter(backbone, return_layers=return_layers)
    if spec.backbone == "dinov2":
        return DINOv2Backbone(
            model_name=spec.dinov2_model_name,
            freeze_backbone=spec.freeze_backbone,
            patch_size=spec.vit_patch_size,
        )
    if spec.backbone == "sam_vit_b":
        return SAMViTBackbone(
            checkpoint=spec.sam_checkpoint,
            freeze_backbone=spec.freeze_backbone,
            image_size=spec.sam_image_size,
        )
    raise ValueError(f"Unsupported backbone: {spec.backbone}")

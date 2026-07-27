from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from path_config import ABLATION_ROOT, COCO_WEIGHTS, SAM_VIT_B_WEIGHTS, SEG_DATA_PATH


DEFAULT_OUTPUT_ROOT = os.path.join(ABLATION_ROOT, "dual_branch_weak_gate_suite")


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    description: str
    local_source: str
    fusion_location: str
    fusion_type: str
    local_branch_type: str
    alpha_max: float = 0.10
    alpha_init: float = 0.04
    weak_gate_hidden_channels: int = 128
    topk_ratio: float = 0.10
    topk_boost: float = 1.00
    boundary_gate_boost: float = 1.00
    boundary_loss_weight: float = 0.0
    boundary_aware_loss_weight: float = 0.0
    boundary_threshold: float = 0.80
    boundary_dilation_kernel: int = 3
    use_bcc_loss: bool = False
    use_bcc_contrast: bool = False
    bcc_pair_lambda: float = 0.5
    bcc_boundary_width: int = 3
    bcc_boundary_boost: float = 2.0
    bcc_contrast_weight: float = 0.1
    bcc_temperature: float = 0.5
    bcc_n_queries: int = 256
    bcc_n_keys: int = 512
    bcc_conf_threshold: float = 0.97
    bcc_tracker_ema_decay: float = 0.9
    bcc_projection_hidden: int = 512
    bcc_projection_dim: int = 256
    use_affinity_refine: bool = False
    refine_target: str = "logits"
    affinity_resolution: int = 32
    sinkhorn_iters: int = 3
    sinkhorn_temp: float = 0.1
    affinity_box_threshold: float = 0.4
    use_prototype_head: bool = False
    num_prototypes: int = 1
    proto_feature_layer: str = "backbone_out"
    proto_momentum: float = 0.999
    proto_temp: float = 0.1
    use_ot: bool = False
    proto_ot_iters: int = 3
    proto_ot_eps: float = 0.05
    use_confuse_class_focus: bool = False
    confuse_class_weight: float = 1.0
    lambda_proto: float = 0.5
    proto_loss_scope: str = "all"
    proto_focus_class_ids: Tuple[int, ...] = ()
    proto_boundary_focus: bool = False
    proto_low_confidence_focus: bool = False
    proto_confidence_threshold: float = 0.70
    proto_start_epoch: int = 0
    proto_warmup_epochs: int = 0
    backbone: str = "resnet50_coco"
    freeze_backbone: bool = False
    train_base_size: int = 520
    train_crop_size: int = 480
    eval_base_size: int = 520
    dinov2_model_name: str = "dinov2_vitb14"
    sam_checkpoint: str = SAM_VIT_B_WEIGHTS
    vit_patch_size: int = 14
    sam_image_size: int = 1024
    track_train_gap: bool = False
    use_curriculum_copypaste: bool = False
    rare_class_ids: Tuple[int, ...] = ()
    rare_freq_threshold: float = 0.25
    max_paste_per_image: int = 2
    paste_prob: float = 0.35
    curriculum_schedule: str = "linear"
    copy_paste_overlap_thresh: float = 0.10
    aug_preview_count: int = 6
    use_synthetic_pretrain: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


EXPERIMENTS: Dict[str, ExperimentSpec] = {
    "E01_mid_postaspp_concat": ExperimentSpec(
        experiment_id="E01_mid_postaspp_concat",
        description="Mid-level local branch + post-ASPP concat fusion.",
        local_source="mid",
        fusion_location="post_aspp",
        fusion_type="concat",
        local_branch_type="generic",
    ),
    "E02_mid_postaspp_weakgate_a005": ExperimentSpec(
        experiment_id="E02_mid_postaspp_weakgate_a005",
        description="Mid-level local branch + post-ASPP weak gate (alpha=0.05).",
        local_source="mid",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.05,
        alpha_init=0.02,
    ),
    "E03_mid_postaspp_weakgate_a010": ExperimentSpec(
        experiment_id="E03_mid_postaspp_weakgate_a010",
        description="Mid-level local branch + post-ASPP weak gate (alpha=0.10).",
        local_source="mid",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.10,
        alpha_init=0.04,
    ),
    "E04_mid_postaspp_weakgate_a020": ExperimentSpec(
        experiment_id="E04_mid_postaspp_weakgate_a020",
        description="Mid-level local branch + post-ASPP weak gate (alpha=0.20).",
        local_source="mid",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.20,
        alpha_init=0.08,
    ),
    "E05_highres_postaspp_weakgate": ExperimentSpec(
        experiment_id="E05_highres_postaspp_weakgate",
        description="High-resolution local branch + post-ASPP weak gate.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.10,
        alpha_init=0.04,
    ),
    "E06_multistage_postaspp_weakgate": ExperimentSpec(
        experiment_id="E06_multistage_postaspp_weakgate",
        description="Multi-stage local branch + post-ASPP weak gate.",
        local_source="multistage",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.10,
        alpha_init=0.04,
    ),
    "E07_bestsource_preaspp_weakgate": ExperimentSpec(
        experiment_id="E07_bestsource_preaspp_weakgate",
        description="Best-source local branch + pre-ASPP weak gate.",
        local_source="best",
        fusion_location="pre_aspp",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.10,
        alpha_init=0.04,
    ),
    "E08_bestsource_prehead_weakgate": ExperimentSpec(
        experiment_id="E08_bestsource_prehead_weakgate",
        description="Best-source local branch + pre-head weak gate.",
        local_source="best",
        fusion_location="pre_head",
        fusion_type="weak_gated",
        local_branch_type="generic",
        alpha_max=0.10,
        alpha_init=0.04,
    ),
    "E09_boundary_postaspp_weakgate": ExperimentSpec(
        experiment_id="E09_boundary_postaspp_weakgate",
        description="Boundary-oriented local branch + post-ASPP weak gate.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="boundary",
        alpha_max=0.10,
        alpha_init=0.04,
    ),
    "E10_topk_guided_postaspp_weakgate": ExperimentSpec(
        experiment_id="E10_topk_guided_postaspp_weakgate",
        description="Top-K guided local branch + post-ASPP weak gate.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="weak_gated",
        local_branch_type="topk_guided",
        alpha_max=0.10,
        alpha_init=0.04,
        topk_ratio=0.10,
        topk_boost=1.00,
    ),
    "E11_highres_postaspp_boundary_guided": ExperimentSpec(
        experiment_id="E11_highres_postaspp_boundary_guided",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate with boundary-aware supervision.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=1.00,
        boundary_aware_loss_weight=0.50,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
    ),
    "E12_highres_postaspp_boundary_guided_noloss": ExperimentSpec(
        experiment_id="E12_highres_postaspp_boundary_guided_noloss",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate without extra boundary losses.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
    ),
    "E13_highres_postaspp_boundary_guided_bce": ExperimentSpec(
        experiment_id="E13_highres_postaspp_boundary_guided_bce",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate with boundary BCE only.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=1.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
    ),
    "E14_highres_postaspp_boundary_guided_bcc": ExperimentSpec(
        experiment_id="E14_highres_postaspp_boundary_guided_bcc",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate with boundary confusion loss.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.5,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
    ),
    "E15_highres_postaspp_boundary_guided_bcc_contrast": ExperimentSpec(
        experiment_id="E15_highres_postaspp_boundary_guided_bcc_contrast",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate with boundary confusion and contrastive losses.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=True,
        bcc_pair_lambda=0.5,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
    ),
    "E16_highres_postaspp_boundary_guided_bcc_ceonly": ExperimentSpec(
        experiment_id="E16_highres_postaspp_boundary_guided_bcc_ceonly",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate with boundary confusion CE only (no pair penalty).",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.0,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
    ),
    "E17_highres_postaspp_boundary_guided_bcc_paironly": ExperimentSpec(
        experiment_id="E17_highres_postaspp_boundary_guided_bcc_paironly",
        description="High-resolution boundary branch + post-ASPP boundary-guided weak gate with confusion pair penalty only (no boundary-boosted CE).",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.5,
        bcc_boundary_width=3,
        bcc_boundary_boost=0.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
    ),
    "E18_highres_postaspp_boundary_guided_affinity": ExperimentSpec(
        experiment_id="E18_highres_postaspp_boundary_guided_affinity",
        description="E16 backbone with post-ASPP affinity refinement on segmentation logits.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.0,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
        use_affinity_refine=True,
        refine_target="logits",
        affinity_resolution=32,
        sinkhorn_iters=3,
        sinkhorn_temp=0.1,
        affinity_box_threshold=0.4,
    ),
    "E19_highres_postaspp_boundary_guided_affinity_proto": ExperimentSpec(
        experiment_id="E19_highres_postaspp_boundary_guided_affinity_proto",
        description="E18 + EMA prototype memory and RD-inspired prototype auxiliary head.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.0,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
        use_affinity_refine=True,
        refine_target="logits",
        affinity_resolution=32,
        sinkhorn_iters=3,
        sinkhorn_temp=0.1,
        affinity_box_threshold=0.4,
        use_prototype_head=True,
        num_prototypes=1,
        proto_feature_layer="backbone_out",
        proto_momentum=0.999,
        proto_temp=0.1,
        use_ot=False,
        proto_ot_iters=3,
        proto_ot_eps=0.05,
        use_confuse_class_focus=True,
        confuse_class_weight=1.5,
        lambda_proto=0.5,
    ),
    "E19_highres_postaspp_boundary_guided_affinity_proto_ot": ExperimentSpec(
        experiment_id="E19_highres_postaspp_boundary_guided_affinity_proto_ot",
        description="E19 with Sinkhorn prototype-pixel transport enabled.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.0,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
        use_affinity_refine=True,
        refine_target="logits",
        affinity_resolution=32,
        sinkhorn_iters=3,
        sinkhorn_temp=0.1,
        affinity_box_threshold=0.4,
        use_prototype_head=True,
        num_prototypes=1,
        proto_feature_layer="backbone_out",
        proto_momentum=0.999,
        proto_temp=0.1,
        use_ot=True,
        proto_ot_iters=3,
        proto_ot_eps=0.05,
        use_confuse_class_focus=True,
        confuse_class_weight=1.5,
        lambda_proto=0.5,
    ),
    "E20_dinov2_frozen_affinity_proto": ExperimentSpec(
        experiment_id="E20_dinov2_frozen_affinity_proto",
        description="Frozen DINOv2 backbone with the E19 decoder/loss stack for small-data overfit control.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.0,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
        use_affinity_refine=True,
        refine_target="logits",
        affinity_resolution=32,
        sinkhorn_iters=3,
        sinkhorn_temp=0.1,
        affinity_box_threshold=0.4,
        use_prototype_head=True,
        num_prototypes=1,
        proto_feature_layer="backbone_out",
        proto_momentum=0.999,
        proto_temp=0.1,
        use_ot=False,
        proto_ot_iters=3,
        proto_ot_eps=0.05,
        use_confuse_class_focus=True,
        confuse_class_weight=1.5,
        lambda_proto=0.5,
        backbone="dinov2",
        freeze_backbone=True,
        train_base_size=518,
        train_crop_size=518,
        eval_base_size=518,
        dinov2_model_name="dinov2_vitb14",
        vit_patch_size=14,
        track_train_gap=True,
    ),
    "E21_dinov2_frozen_affinity_proto_copypaste": ExperimentSpec(
        experiment_id="E21_dinov2_frozen_affinity_proto_copypaste",
        description="E20 + curriculum copy-paste augmentation focused on rare otoscopy classes.",
        local_source="highres",
        fusion_location="post_aspp",
        fusion_type="boundary_weak_gated",
        local_branch_type="boundary_guided",
        alpha_max=0.12,
        alpha_init=0.04,
        boundary_gate_boost=1.00,
        boundary_loss_weight=0.0,
        boundary_aware_loss_weight=0.0,
        boundary_threshold=0.80,
        boundary_dilation_kernel=3,
        use_bcc_loss=True,
        use_bcc_contrast=False,
        bcc_pair_lambda=0.0,
        bcc_boundary_width=3,
        bcc_boundary_boost=2.0,
        bcc_contrast_weight=0.1,
        bcc_temperature=0.5,
        bcc_n_queries=256,
        bcc_n_keys=512,
        bcc_conf_threshold=0.97,
        bcc_tracker_ema_decay=0.9,
        bcc_projection_hidden=512,
        bcc_projection_dim=256,
        use_affinity_refine=True,
        refine_target="logits",
        affinity_resolution=32,
        sinkhorn_iters=3,
        sinkhorn_temp=0.1,
        affinity_box_threshold=0.4,
        use_prototype_head=True,
        num_prototypes=1,
        proto_feature_layer="backbone_out",
        proto_momentum=0.999,
        proto_temp=0.1,
        use_ot=False,
        proto_ot_iters=3,
        proto_ot_eps=0.05,
        use_confuse_class_focus=True,
        confuse_class_weight=1.5,
        lambda_proto=0.5,
        backbone="dinov2",
        freeze_backbone=True,
        train_base_size=518,
        train_crop_size=518,
        eval_base_size=518,
        dinov2_model_name="dinov2_vitb14",
        vit_patch_size=14,
        track_train_gap=True,
        use_curriculum_copypaste=True,
        rare_class_ids=(3, 5, 6),
        rare_freq_threshold=0.25,
        max_paste_per_image=2,
        paste_prob=0.40,
        curriculum_schedule="linear",
        copy_paste_overlap_thresh=0.08,
        aug_preview_count=6,
        use_synthetic_pretrain=False,
    ),
}


EXPERIMENTS.update(
    {
        "E22_highres_postaspp_boundary_guided_proto_fused": replace(
            EXPERIMENTS["E16_highres_postaspp_boundary_guided_bcc_ceonly"],
            experiment_id="E22_highres_postaspp_boundary_guided_proto_fused",
            description="E16 + prototype auxiliary head tapped from fused post-ASPP features.",
            use_prototype_head=True,
            num_prototypes=1,
            proto_feature_layer="fused",
            proto_momentum=0.999,
            proto_temp=0.1,
            use_ot=False,
            proto_ot_iters=3,
            proto_ot_eps=0.05,
            use_confuse_class_focus=False,
            confuse_class_weight=1.0,
            lambda_proto=0.5,
            proto_loss_scope="all",
            proto_focus_class_ids=(),
            proto_boundary_focus=False,
            proto_low_confidence_focus=False,
            proto_confidence_threshold=0.70,
            proto_start_epoch=0,
            proto_warmup_epochs=0,
        ),
        "E23_highres_postaspp_boundary_guided_proto_focuscls": replace(
            EXPERIMENTS["E16_highres_postaspp_boundary_guided_bcc_ceonly"],
            experiment_id="E23_highres_postaspp_boundary_guided_proto_focuscls",
            description="E16 + prototype auxiliary head supervised only on the confusing malleus-related classes.",
            use_prototype_head=True,
            num_prototypes=1,
            proto_feature_layer="backbone_out",
            proto_momentum=0.999,
            proto_temp=0.1,
            use_ot=False,
            proto_ot_iters=3,
            proto_ot_eps=0.05,
            use_confuse_class_focus=False,
            confuse_class_weight=1.0,
            lambda_proto=0.5,
            proto_loss_scope="focus_classes",
            proto_focus_class_ids=(3, 4, 5),
            proto_boundary_focus=False,
            proto_low_confidence_focus=False,
            proto_confidence_threshold=0.70,
            proto_start_epoch=0,
            proto_warmup_epochs=0,
        ),
        "E24_highres_postaspp_boundary_guided_proto_hardpix": replace(
            EXPERIMENTS["E16_highres_postaspp_boundary_guided_bcc_ceonly"],
            experiment_id="E24_highres_postaspp_boundary_guided_proto_hardpix",
            description="E16 + prototype auxiliary head supervised only on boundary or low-confidence hard pixels.",
            use_prototype_head=True,
            num_prototypes=1,
            proto_feature_layer="backbone_out",
            proto_momentum=0.999,
            proto_temp=0.1,
            use_ot=False,
            proto_ot_iters=3,
            proto_ot_eps=0.05,
            use_confuse_class_focus=False,
            confuse_class_weight=1.0,
            lambda_proto=0.5,
            proto_loss_scope="all",
            proto_focus_class_ids=(),
            proto_boundary_focus=True,
            proto_low_confidence_focus=True,
            proto_confidence_threshold=0.70,
            proto_start_epoch=0,
            proto_warmup_epochs=0,
        ),
        "E25_highres_postaspp_boundary_guided_proto_warmup": replace(
            EXPERIMENTS["E16_highres_postaspp_boundary_guided_bcc_ceonly"],
            experiment_id="E25_highres_postaspp_boundary_guided_proto_warmup",
            description="E16 + prototype auxiliary head with delayed linear warmup to avoid early over-regularization.",
            use_prototype_head=True,
            num_prototypes=1,
            proto_feature_layer="backbone_out",
            proto_momentum=0.999,
            proto_temp=0.1,
            use_ot=False,
            proto_ot_iters=3,
            proto_ot_eps=0.05,
            use_confuse_class_focus=False,
            confuse_class_weight=1.0,
            lambda_proto=0.5,
            proto_loss_scope="all",
            proto_focus_class_ids=(),
            proto_boundary_focus=False,
            proto_low_confidence_focus=False,
            proto_confidence_threshold=0.70,
            proto_start_epoch=20,
            proto_warmup_epochs=20,
        ),
    }
)


EXPERIMENT_ORDER: List[str] = [
    "E01_mid_postaspp_concat",
    "E02_mid_postaspp_weakgate_a005",
    "E03_mid_postaspp_weakgate_a010",
    "E04_mid_postaspp_weakgate_a020",
    "E05_highres_postaspp_weakgate",
    "E06_multistage_postaspp_weakgate",
    "E07_bestsource_preaspp_weakgate",
    "E08_bestsource_prehead_weakgate",
    "E09_boundary_postaspp_weakgate",
    "E10_topk_guided_postaspp_weakgate",
    "E11_highres_postaspp_boundary_guided",
    "E12_highres_postaspp_boundary_guided_noloss",
    "E13_highres_postaspp_boundary_guided_bce",
    "E14_highres_postaspp_boundary_guided_bcc",
    "E15_highres_postaspp_boundary_guided_bcc_contrast",
    "E16_highres_postaspp_boundary_guided_bcc_ceonly",
    "E17_highres_postaspp_boundary_guided_bcc_paironly",
    "E18_highres_postaspp_boundary_guided_affinity",
    "E19_highres_postaspp_boundary_guided_affinity_proto",
    "E19_highres_postaspp_boundary_guided_affinity_proto_ot",
    "E20_dinov2_frozen_affinity_proto",
    "E21_dinov2_frozen_affinity_proto_copypaste",
    "E22_highres_postaspp_boundary_guided_proto_fused",
    "E23_highres_postaspp_boundary_guided_proto_focuscls",
    "E24_highres_postaspp_boundary_guided_proto_hardpix",
    "E25_highres_postaspp_boundary_guided_proto_warmup",
]


DEFAULT_EPOCHS = 150
DEFAULT_BATCH_SIZE = 4
DEFAULT_LR = 0.001
DEFAULT_WEIGHT_DECAY = 1e-6
DEFAULT_SEED = 42


def all_experiment_ids() -> List[str]:
    return list(EXPERIMENT_ORDER)


def resolve_experiment(experiment_id: str, best_source: str = "highres") -> ExperimentSpec:
    if experiment_id not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment id: {experiment_id}")
    spec = EXPERIMENTS[experiment_id]

    if spec.local_source != "best":
        return spec

    if best_source not in {"mid", "highres", "multistage"}:
        raise ValueError("best_source must be one of: mid, highres, multistage")

    return replace(
        spec,
        local_source=best_source,
        description=f"{spec.description} (resolved best_source={best_source})",
    )


def default_paths() -> Dict[str, str]:
    return {
        "data_path": SEG_DATA_PATH,
        "coco_weights": COCO_WEIGHTS,
        "output_root": DEFAULT_OUTPUT_ROOT,
    }

#!/usr/bin/env python3
"""
train_v13_4.py
==============
v13.4 single-experiment runner for the otoscope classification project.

Design goals:
1. Reuse the proven v13.3 training / evaluation pipeline.
2. Complete the missing ablations around the best v13.2 anchor
   (`local_topk2_weakgate_a020`).
3. Cover structural, regularization, and lightweight c2f ablations that were
   not isolated in v13.3.
4. Preserve the automatic CUDA OOM fallback behavior.
5. Support lightweight smoke tests via dataset subsampling.

Supported split modes:
  --split_mode predefined : train on train.txt, evaluate on val.txt
  --split_mode full_test  : train on trainval.txt, evaluate on test.txt
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

import calibration_utils
import train_v13_2_cv as base


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {'1', 'true', 't', 'yes', 'y', 'on'}:
        return True
    if text in {'0', 'false', 'f', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {value}')


def build_preset(**overrides):
    preset = {
        'use_local': True,
        'use_c2f': False,
        'fusion_type': 'weak_gated',
        'local_topk': 2,
        'local_loss_weight': 0.20,
        'local_dropout': 0.10,
        'weak_gate_alpha_max': 0.20,
        'weak_gate_init': 0.08,
        'weak_gate_hidden_dim': 256,
        'label_smoothing': 0.10,
        'use_shape_distortions': True,
        'sampler_mode': 'balanced',
        'use_class_weights': True,
        'loss_name': 'cross_entropy',
        'train_logit_adjust_tau': 1.0,
        'eval_logit_adjust_tau': 0.0,
    }
    preset.update(overrides)
    return preset


EXPERIMENTS = [
    'local_topk2_weakgate_a020',
    'local_topk1_weakgate_a020',
    'local_topk3_weakgate_a020',
    'local_topk4_weakgate_a020',
    'local_topk2_weakgate_a020_drop000',
    'local_topk2_weakgate_a020_drop020',
    'local_topk2_weakgate_a020_localhd256',
    'local_topk2_weakgate_a020_localhd768',
    'local_topk2_weakgate_a020_gatehd128',
    'local_topk2_weakgate_a020_gatehd512',
    'local_topk2_weakgate_a020_ls005_only',
    'local_topk2_weakgate_a020_ls000_only',
    'local_topk2_weakgate_a020_nodist_only',
    'local_topk2_weakgate_c2f_l005_a020',
    'local_topk2_weakgate_c2f_l010_a020',
]


EXPERIMENT_PRESETS = {
    'local_topk2_weakgate_a020': build_preset(),
    'local_topk1_weakgate_a020': build_preset(
        local_topk=1,
    ),
    'local_topk3_weakgate_a020': build_preset(
        local_topk=3,
    ),
    'local_topk4_weakgate_a020': build_preset(
        local_topk=4,
    ),
    'local_topk2_weakgate_a020_drop000': build_preset(
        local_dropout=0.00,
    ),
    'local_topk2_weakgate_a020_drop020': build_preset(
        local_dropout=0.20,
    ),
    'local_topk2_weakgate_a020_localhd256': build_preset(
        local_hidden_dim=256,
    ),
    'local_topk2_weakgate_a020_localhd768': build_preset(
        local_hidden_dim=768,
    ),
    'local_topk2_weakgate_a020_gatehd128': build_preset(
        weak_gate_hidden_dim=128,
    ),
    'local_topk2_weakgate_a020_gatehd512': build_preset(
        weak_gate_hidden_dim=512,
    ),
    'local_topk2_weakgate_a020_ls005_only': build_preset(
        label_smoothing=0.05,
    ),
    'local_topk2_weakgate_a020_ls000_only': build_preset(
        label_smoothing=0.00,
    ),
    'local_topk2_weakgate_a020_nodist_only': build_preset(
        use_shape_distortions=False,
    ),
    'local_topk2_weakgate_c2f_l005_a020': build_preset(
        use_c2f=True,
        coarse_loss_weight=0.05,
    ),
    'local_topk2_weakgate_c2f_l010_a020': build_preset(
        use_c2f=True,
        coarse_loss_weight=0.10,
    ),
}


DEFAULT_CFG = copy.deepcopy(base.DEFAULT_CFG)
DEFAULT_CFG.update({
    'data_root': './data_merged/VOCdevkit/VOC2007',
    'output_dir': './v13_4_results',
    'experiment': 'local_topk2_weakgate_a020',
    'use_sr': False,
    'use_coord_att': False,
    'split_mode': 'predefined',
    'use_shape_distortions': True,
    'sampler_mode': 'balanced',
    'use_class_weights': True,
    'loss_name': 'cross_entropy',
    'train_logit_adjust_tau': 1.0,
    'eval_logit_adjust_tau': 0.0,
    'calibration_method': 'none',
    'calibration_n_bins': 15,
    'use_noise_adaptation': False,
    'noise_lambda': 0.0,
    'noise_warmup_epochs': 0,
    'noise_layer_lr_scale': 1.0,
    'noise_offdiag_init': 0.01,
    'max_train_samples': 0,
    'max_eval_samples': 0,
})


class VOCSingleLabelDataset(base.VOCSingleLabelDataset):
    """v13.4 dataset wrapper that tolerates UTF-8 BOM in split files."""

    def __init__(self, img_dir, anno_dir, split_file, class_names=base.CLASS_NAMES):
        self.img_dir = img_dir
        self.anno_dir = anno_dir
        self.class_names = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.num_classes = len(class_names)
        with open(split_file, 'r', encoding='utf-8-sig') as handle:
            raw_ids = [
                line.strip().split()[0].lstrip('\ufeff')
                for line in handle
                if line.strip()
            ]
        self.image_ids, self.labels, self.records = [], [], []
        skipped = 0
        for image_id in raw_ids:
            xml_path = os.path.join(anno_dir, f'{image_id}.xml')
            if not os.path.exists(xml_path):
                skipped += 1
                continue
            tree = ET.parse(xml_path)
            obj = tree.find('object')
            if obj is None:
                skipped += 1
                continue
            cls_name = obj.find('name').text
            if cls_name not in self.class_to_idx:
                skipped += 1
                continue
            label_idx = self.class_to_idx[cls_name]
            self.image_ids.append(image_id)
            self.labels.append(label_idx)
            self.records.append({'id': image_id, 'label': label_idx})
        self.ids = self.image_ids
        print(
            f"[Dataset] Loaded {len(self)} samples, {self.num_classes} classes, "
            f"split={os.path.basename(split_file)}"
            f"{f', skipped={skipped}' if skipped else ''}"
        )


def maybe_limit_raw_dataset(dataset, max_samples, split_name, seed):
    max_samples = int(max_samples or 0)
    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(int(seed))
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    indices = np.sort(indices[:max_samples]).tolist()
    print(f'[Smoke] Limiting {split_name} to {len(indices)} samples')
    return base.IndexedSubsetDataset(dataset, indices, split_name=split_name)


def get_train_transform_album(cfg):
    crop_size = int(cfg['crop_size'])
    v2 = hasattr(base.A, 'Affine')
    aug = [base.A.Resize(crop_size, crop_size)]
    if v2:
        aug.append(base.A.Affine(
            translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
            scale=(0.85, 1.15),
            rotate=(-30, 30),
            border_mode=base.cv2.BORDER_REFLECT_101,
            p=0.7,
        ))
    else:
        aug.append(base.A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.15,
            rotate_limit=30,
            border_mode=base.cv2.BORDER_REFLECT_101,
            p=0.7,
        ))

    if cfg.get('use_shape_distortions', True):
        distort = [
            base.A.ElasticTransform(alpha=30, sigma=5, p=1.0),
            base.A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
        ]
        try:
            distort.append(base.A.OpticalDistortion(distort_limit=0.3, p=1.0))
        except TypeError:
            pass
        aug.append(base.A.OneOf(distort, p=0.3))

    aug.append(base.A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6))
    aug.append(base.A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=20, p=0.5))

    try:
        aug.append(base.A.RandomGamma(gamma_limit=(70, 130), p=0.3))
    except Exception:
        pass

    try:
        aug.append(base.A.Downscale(scale_range=(0.5, 0.9), p=0.2))
    except Exception:
        try:
            aug.append(base.A.Downscale(scale_min=0.5, scale_max=0.9, p=0.2))
        except Exception:
            pass

    try:
        aug.append(base.A.ImageCompression(quality_range=(50, 95), p=0.2))
    except Exception:
        try:
            aug.append(base.A.ImageCompression(quality_lower=50, quality_upper=95, p=0.2))
        except Exception:
            pass

    try:
        aug.append(base.A.GaussNoise(std_range=(0.02, 0.1), p=0.2))
    except TypeError:
        try:
            aug.append(base.A.GaussNoise(var_limit=(5, 25), p=0.2))
        except TypeError:
            aug.append(base.A.GaussNoise(p=0.2))

    try:
        aug.append(base.A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(crop_size // 20, crop_size // 10),
            hole_width_range=(crop_size // 20, crop_size // 10),
            fill=0,
            p=0.3,
        ))
    except TypeError:
        try:
            aug.append(base.A.CoarseDropout(
                max_holes=4,
                max_height=crop_size // 10,
                max_width=crop_size // 10,
                fill_value=0,
                p=0.3,
            ))
        except TypeError:
            aug.append(base.A.CoarseDropout(p=0.3))

    aug += [
        base.A.HorizontalFlip(p=0.5),
        base.A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        base.ToTensorV2(),
    ]
    return base.A.Compose(aug)


def get_train_transform_tv(cfg):
    scale_size = int(cfg['scale_size'])
    crop_size = int(cfg['crop_size'])
    ops = [
        transforms.Resize((scale_size, scale_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
    ]
    if cfg.get('use_shape_distortions', True):
        ops.append(transforms.RandomAffine(degrees=30, translate=(0.1, 0.1), scale=(0.85, 1.15)))
    ops += [
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ]
    return transforms.Compose(ops)


def build_transforms(cfg):
    if base.HAS_ALBUM and base.HAS_CV2:
        train_album = get_train_transform_album(cfg)
        val_album = base.get_val_transform_album(cfg['crop_size'])
        train_tv = val_tv = None
    else:
        train_album = val_album = None
        train_tv = get_train_transform_tv(cfg)
        val_tv = base.get_val_transform_tv(cfg['scale_size'], cfg['crop_size'])
    return train_album, val_album, train_tv, val_tv


def build_datasets(cfg, device_str='cpu'):
    root = cfg['data_root']
    split_mode = str(cfg.get('split_mode', 'predefined'))

    if split_mode == 'predefined':
        raw_train, raw_val, _ = base._load_predefined_splits(root, load_test=False)
        cfg['_effective_eval_split'] = 'val'
    elif split_mode == 'full_test':
        raw_trainval, raw_test = base._load_trainval_and_test(root, load_test=True)
        raw_train, raw_val = raw_trainval, raw_test
        cfg['_effective_eval_split'] = 'test'
    else:
        raise ValueError(f'Unsupported split_mode: {split_mode}')

    raw_train = maybe_limit_raw_dataset(raw_train, cfg.get('max_train_samples', 0), 'smoke_train', cfg['seed'])
    raw_val = maybe_limit_raw_dataset(raw_val, cfg.get('max_eval_samples', 0), 'smoke_eval', cfg['seed'] + 1)

    preprocessor = base.build_preprocessor(cfg, device_str=device_str)
    train_album, val_album, train_tv, val_tv = build_transforms(cfg)
    train_set = base.WrappedDataset(raw_train, preprocessor=preprocessor, album_transform=train_album, tv_transform=train_tv)
    val_set = base.WrappedDataset(raw_val, preprocessor=preprocessor, album_transform=val_album, tv_transform=val_tv)
    return raw_train, raw_val, train_set, val_set, preprocessor


def build_test_artifacts(cfg, device_str='cpu'):
    _, _, raw_test = base._load_predefined_splits(cfg['data_root'], load_test=True)
    raw_test = maybe_limit_raw_dataset(raw_test, cfg.get('max_eval_samples', 0), 'smoke_test', cfg['seed'] + 1)
    preprocessor = base.build_preprocessor(cfg, device_str=device_str)
    _, val_album, _, val_tv = build_transforms(cfg)
    test_set = base.WrappedDataset(raw_test, preprocessor=preprocessor, album_transform=val_album, tv_transform=val_tv)
    test_loader = make_val_loader(cfg, test_set)
    return raw_test, test_set, test_loader, preprocessor


def make_train_loader(cfg, raw_train, train_set, sampler_mode=None):
    sampler_mode = str(sampler_mode or cfg.get('sampler_mode', 'balanced'))
    sampler = None
    shuffle = True
    if sampler_mode == 'balanced':
        weights = raw_train.get_sample_weights()
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        shuffle = False
    elif sampler_mode != 'natural':
        raise ValueError(f'Unsupported sampler_mode: {sampler_mode}')

    return DataLoader(
        train_set,
        batch_size=cfg['batch_size'],
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg['workers'],
        pin_memory=True,
        drop_last=False,
    )


def make_val_loader(cfg, val_set):
    return DataLoader(
        val_set,
        batch_size=max(1, cfg['batch_size'] // 2),
        shuffle=False,
        num_workers=cfg['workers'],
        pin_memory=True,
        drop_last=False,
    )


class NoiseTransitionLayer(nn.Module):
    """Stochastic transition layer that maps clean posteriors to noisy labels."""

    def __init__(self, num_classes, offdiag_init=0.01, eps=1e-6):
        super().__init__()
        self.num_classes = int(num_classes)
        self.eps = float(eps)
        offdiag_init = float(np.clip(offdiag_init, 1e-5, 0.49))
        raw_init = float(np.log(offdiag_init / (1.0 - offdiag_init)))
        self.raw_offdiag = nn.Parameter(torch.full((self.num_classes, self.num_classes), raw_init))
        self.register_buffer('identity', torch.eye(self.num_classes, dtype=torch.float32))

    def get_transition_matrix(self):
        offdiag = torch.sigmoid(self.raw_offdiag) * (1.0 - self.identity)
        matrix = self.identity + offdiag
        return matrix / matrix.sum(dim=1, keepdim=True).clamp_min(self.eps)

    def forward(self, clean_probs):
        return clean_probs @ self.get_transition_matrix()


class V13Model(base.V13Model):
    """v13.4 model with completed ablation support around the v13.2 anchor."""

    def __init__(self, cfg, class_counts, pretrained=True):
        super().__init__(cfg, class_counts, pretrained=pretrained)
        counts = np.maximum(np.asarray(class_counts, dtype=np.float32), 1.0)
        priors = counts / counts.sum()
        self.use_class_weights = bool(cfg.get('use_class_weights', True))
        self.loss_name = str(cfg.get('loss_name', 'cross_entropy'))
        self.label_smoothing = float(cfg.get('label_smoothing', 0.0))
        self.train_logit_adjust_tau = float(cfg.get('train_logit_adjust_tau', 1.0))
        self.eval_logit_adjust_tau = float(cfg.get('eval_logit_adjust_tau', 0.0))
        self.use_noise_adaptation = bool(cfg.get('use_noise_adaptation', False))
        self.noise_lambda = float(cfg.get('noise_lambda', 0.0))
        self.noise_warmup_epochs = int(cfg.get('noise_warmup_epochs', 0))
        self.noise_layer_lr_scale = float(cfg.get('noise_layer_lr_scale', 1.0))
        self.noise_offdiag_init = float(cfg.get('noise_offdiag_init', 0.01))
        self.register_buffer('class_prior_probs', torch.tensor(priors, dtype=torch.float32))
        self.register_buffer('log_class_priors', torch.log(self.class_prior_probs.clamp_min(1e-12)))
        self.register_buffer('log_class_counts', torch.log(torch.tensor(counts, dtype=torch.float32)))
        if self.use_noise_adaptation:
            self.noise_transition = NoiseTransitionLayer(
                self.num_classes,
                offdiag_init=self.noise_offdiag_init,
            )
            self.register_buffer('noise_eye', torch.eye(self.num_classes, dtype=torch.float32))
        else:
            self.noise_transition = None
            self.register_buffer('noise_eye', torch.eye(self.num_classes, dtype=torch.float32))

    def adjust_logits_for_loss(self, logits):
        adjusted_logits = logits
        if self.loss_name == 'balanced_softmax':
            adjusted_logits = logits + self.log_class_counts.view(1, -1)
        elif self.loss_name == 'logit_adjustment':
            adjusted_logits = logits + self.train_logit_adjust_tau * self.log_class_priors.view(1, -1)
        elif self.loss_name != 'cross_entropy':
            raise ValueError(f'Unsupported loss_name: {self.loss_name}')
        return adjusted_logits

    def _build_soft_targets(self, targets, num_classes, device, dtype):
        soft_targets = torch.full(
            (targets.size(0), num_classes),
            fill_value=self.label_smoothing / max(num_classes - 1, 1),
            device=device,
            dtype=dtype,
        )
        soft_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        return soft_targets

    def get_noise_transition_matrix(self):
        if self.noise_transition is None:
            return None
        return self.noise_transition.get_transition_matrix()

    def compute_noise_regularizer(self):
        if not self.use_noise_adaptation or self.noise_transition is None or self.noise_lambda == 0.0:
            return self.log_class_priors.new_tensor(0.0)
        matrix = self.get_noise_transition_matrix()
        sign, logabsdet = torch.linalg.slogdet(matrix + self.noise_eye * 1e-6)
        safe_logdet = torch.where(sign > 0, logabsdet, torch.full_like(logabsdet, -30.0))
        return self.noise_lambda * safe_logdet

    def compute_fine_loss(self, logits, targets, epoch=0):
        weight = self.class_weights if self.use_class_weights else None
        adjusted_logits = self.adjust_logits_for_loss(logits)
        if (
            not self.use_noise_adaptation
            or self.noise_transition is None
            or epoch < self.noise_warmup_epochs
        ):
            return F.cross_entropy(
                adjusted_logits,
                targets,
                weight=weight,
                label_smoothing=self.label_smoothing,
            )

        clean_probs = torch.softmax(adjusted_logits, dim=1)
        noisy_probs = self.noise_transition(clean_probs).clamp_min(1e-8)
        log_noisy_probs = torch.log(noisy_probs)
        soft_targets = self._build_soft_targets(
            targets,
            num_classes=adjusted_logits.size(1),
            device=adjusted_logits.device,
            dtype=adjusted_logits.dtype,
        )
        per_sample = -(soft_targets * log_noisy_probs).sum(dim=1)
        if weight is not None:
            sample_weights = weight.gather(0, targets)
            return (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-12)
        return per_sample.mean()

    def adjust_logits_for_eval(self, logits):
        if abs(self.eval_logit_adjust_tau) <= 1e-8:
            return logits
        return logits + self.eval_logit_adjust_tau * self.log_class_priors.view(1, -1)

    def compute_loss(self, logits, feat_vec, aux, targets, epoch=0):
        fine_loss = self.compute_fine_loss(logits, targets, epoch=epoch)
        coarse_loss = feat_vec.new_tensor(0.0)
        local_loss = feat_vec.new_tensor(0.0)
        pair_loss = feat_vec.new_tensor(0.0)
        noise_reg_loss = self.compute_noise_regularizer() if epoch >= self.noise_warmup_epochs else feat_vec.new_tensor(0.0)
        total = fine_loss + noise_reg_loss

        if self.uses_c2f:
            coarse_targets = self.coarse_map_tensor[targets]
            coarse_loss = F.cross_entropy(aux['coarse_logits'], coarse_targets)
            total = total + self.cfg['coarse_loss_weight'] * coarse_loss
        if self.uses_local:
            local_loss = self.compute_fine_loss(aux['local_logits'], targets, epoch=epoch)
            total = total + self.cfg['local_loss_weight'] * local_loss

        return total, {
            'fine_loss': float(fine_loss.detach().item()),
            'coarse_loss': float(coarse_loss.detach().item()),
            'local_loss': float(local_loss.detach().item()),
            'pair_loss': float(pair_loss.detach().item()),
            'noise_reg_loss': float(noise_reg_loss.detach().item()),
        }


def adjust_logits_for_eval(model, logits):
    if hasattr(model, 'adjust_logits_for_eval'):
        return model.adjust_logits_for_eval(logits)
    return logits


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_logits, all_targets = [], []
    aux_stats = {}
    for batch in loader:
        imgs = batch['image'].to(device)
        logits, _, aux = model(imgs)
        logits = adjust_logits_for_eval(model, logits)
        all_logits.append(logits.cpu())
        all_targets.append(batch['label'])
        if 'fusion_gate' in aux and aux['fusion_gate'] is not None:
            gate = aux['fusion_gate'].detach().cpu()
            aux_stats.setdefault('fusion_gate_mean', []).append(float(gate.mean().item()))
        if 'attn_map' in aux and aux['attn_map'] is not None:
            aux_stats['has_attention'] = True
    logits_cat = torch.cat(all_logits)
    targets_np = torch.cat(all_targets).numpy()
    probs = torch.softmax(logits_cat, dim=1).numpy()
    preds = logits_cat.argmax(dim=1).numpy()
    if 'fusion_gate_mean' in aux_stats:
        aux_stats['fusion_gate_mean'] = float(np.mean(aux_stats['fusion_gate_mean']))
    return preds, probs, targets_np, aux_stats


def evaluate_active_split(cfg, model_path, class_counts, val_loader, raw_val, preprocessor):
    device = torch.device(f'cuda:{cfg["gpu"]}' if torch.cuda.is_available() else 'cpu')
    model = V13Model(cfg, class_counts.tolist(), pretrained=False).to(device)
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=False)
    eval_split_name, eval_split_role, eval_split_label = base._get_eval_split_metadata(cfg)
    checkpoint_epoch = ckpt.get('epoch')
    checkpoint_selection = str(ckpt.get('checkpoint_selection', 'val_mAP'))

    print(f'>>> Loaded checkpoint: epoch={checkpoint_epoch}, selection={checkpoint_selection}')
    print(f'\n>>> Evaluating: {cfg["experiment"]} on {eval_split_label} (single center crop) ...')
    preds, probs, tgt, aux_stats = evaluate(model, val_loader, device)
    metrics = base.compute_metrics(preds, probs, tgt, cfg['num_classes'])
    metrics['aux_stats'] = aux_stats

    tta_crops = int(cfg['tta_crops'])
    metrics_tta = None
    if tta_crops > 0:
        print(f'>>> Evaluating: {cfg["experiment"]} on {eval_split_label} + TTA ({tta_crops}-crop) ...')
        tta_set = base.TTADataset(raw_val, cfg['scale_size'], cfg['crop_size'], tta_crops, preprocessor)
        tta_bs = max(1, cfg['batch_size'] // max(tta_crops // 5 * 2, 1))
        tta_loader = DataLoader(
            tta_set,
            batch_size=tta_bs,
            shuffle=False,
            num_workers=cfg['workers'],
            pin_memory=True,
        )
        model.eval()
        all_logits, all_targets = [], []
        with torch.no_grad():
            for batch in base.tqdm(tta_loader, desc='TTA'):
                imgs = batch['image'].to(device)
                batch_size, num_crops = imgs.shape[0], imgs.shape[1]
                logits, _, _ = model(imgs.view(batch_size * num_crops, *imgs.shape[2:]))
                logits = logits.view(batch_size, num_crops, -1).mean(1)
                logits = adjust_logits_for_eval(model, logits)
                all_logits.append(logits.cpu())
                all_targets.append(batch['label'])
        logits_cat = torch.cat(all_logits)
        tgt_np = torch.cat(all_targets).numpy()
        probs_tta = torch.softmax(logits_cat, 1).numpy()
        preds_tta = logits_cat.argmax(1).numpy()
        metrics_tta = base.compute_metrics(preds_tta, probs_tta, tgt_np, cfg['num_classes'])

    keys = ['mAP', 'CP', 'CR', 'CF1', 'OP', 'OR', 'OF1', 'Acc']
    print('\n' + '=' * 78)
    print(f'  {cfg["experiment"].upper()} EVALUATION RESULTS')
    print(f'  Eval split : {eval_split_label}')
    print('=' * 78)
    if metrics_tta is not None:
        print(f"  {'Metric':<8s} {'EMA':>10s} {'EMA+TTA':>10s}")
        print('  ' + '-' * 30)
        for key in keys:
            print(f"  {key:<8s} {metrics[key] * 100:>9.2f}% {metrics_tta[key] * 100:>9.2f}%")
    else:
        for key in keys:
            print(f"  {key:<8s} {metrics[key] * 100:>9.2f}%")

    best_metrics = metrics_tta or metrics
    print(f"\n  Per-class ({'EMA+TTA' if metrics_tta else 'EMA'}):")
    print(f"  {'#':>3s} {'Class':<28s} {'AP':>7s} {'P':>7s} {'R':>7s} {'F1':>7s}")
    for class_index in range(cfg['num_classes']):
        print(
            f"  {class_index:>3d} {base.CLASS_NAMES[class_index]:<28s} "
            f"{best_metrics['mAP_per_class'][class_index] * 100:>6.1f}% "
            f"{best_metrics['precision_per_class'][class_index] * 100:>6.1f}% "
            f"{best_metrics['recall_per_class'][class_index] * 100:>6.1f}% "
            f"{best_metrics['f1_per_class'][class_index] * 100:>6.1f}%"
        )
    print('=' * 78)

    def to_jsonable(metrics_dict):
        out = {}
        for key, value in metrics_dict.items():
            if isinstance(value, (float, np.floating)):
                out[key] = float(value)
            else:
                out[key] = value
        return out

    results = {
        'method': cfg['experiment'],
        'ema': to_jsonable(metrics),
        'class_names': base.CLASS_NAMES,
        'coarse_names': base.parse_coarse_map(cfg['coarse_map'], cfg['coarse_names'], cfg['num_classes'])[1],
        'confusion_pairs': [list(pair) for pair in base.parse_confusion_pairs(cfg['confusion_pairs'])],
        'oom_retry_final_batch_size': cfg['batch_size'],
        'oom_retry_final_grad_accum_steps': cfg['grad_accum_steps'],
        'split_mode': cfg.get('split_mode', 'predefined'),
        'effective_eval_split': cfg.get('_effective_eval_split'),
        'eval_split_name': eval_split_name,
        'eval_split_role': eval_split_role,
        'eval_split_label': eval_split_label,
        'checkpoint_epoch': checkpoint_epoch,
        'checkpoint_selection': checkpoint_selection,
        'loss_name': cfg.get('loss_name'),
        'sampler_mode': cfg.get('sampler_mode'),
        'use_class_weights': bool(cfg.get('use_class_weights', True)),
        'use_shape_distortions': bool(cfg.get('use_shape_distortions', True)),
        'train_logit_adjust_tau': float(cfg.get('train_logit_adjust_tau', 1.0)),
        'eval_logit_adjust_tau': float(cfg.get('eval_logit_adjust_tau', 0.0)),
        'max_train_samples': int(cfg.get('max_train_samples', 0)),
        'max_eval_samples': int(cfg.get('max_eval_samples', 0)),
    }
    if metrics_tta is not None:
        results['ema_tta'] = to_jsonable(metrics_tta)

    out_path = os.path.join(cfg['output_dir'], 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as handle:
        base.json.dump(results, handle, indent=2, ensure_ascii=False, default=str)
    legacy_out_path = os.path.join(cfg['output_dir'], 'test_results.json')
    if legacy_out_path != out_path:
        with open(legacy_out_path, 'w', encoding='utf-8') as handle:
            base.json.dump(results, handle, indent=2, ensure_ascii=False, default=str)
    print(f'Results saved to {out_path}')
    if legacy_out_path != out_path:
        print(f'Legacy-compatible copy saved to {legacy_out_path}')
    return metrics_tta['mAP'] if metrics_tta is not None else metrics['mAP']


def select_primary_metrics(payload):
    if isinstance(payload.get('ema_tta'), dict):
        return payload['ema_tta'], 'ema_tta'
    if isinstance(payload.get('ema'), dict):
        return payload['ema'], 'ema'
    raise RuntimeError('No ema/ema_tta metrics found in payload.')


def summarize_noise_transition_from_model(model):
    if not hasattr(model, 'get_noise_transition_matrix'):
        return None
    matrix = model.get_noise_transition_matrix()
    if matrix is None:
        return None
    return calibration_utils.summarize_noise_transition_matrix(
        matrix.detach().cpu().numpy()
    )


def evaluate_checkpoint_with_calibration(
    eval_cfg,
    ckpt_path,
    class_counts,
    raw_val,
    raw_test,
    preprocessor,
    device,
):
    model = V13Model(eval_cfg, class_counts.tolist(), pretrained=False).to(device)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=False)
    checkpoint_epoch = ckpt.get('epoch')
    checkpoint_selection = str(ckpt.get('checkpoint_selection', 'val_mAP'))
    calibration_method = str(eval_cfg.get('calibration_method', 'none')).lower()
    if calibration_method not in {'ts', 'nts'}:
        raise ValueError(f'Unsupported calibration_method: {calibration_method}')

    noise_summary = summarize_noise_transition_from_model(model)
    if calibration_method == 'nts' and noise_summary is None:
        raise RuntimeError(
            'NTS calibration requires a learned noise transition matrix, but none was found in the checkpoint.'
        )

    use_tta = int(eval_cfg.get('tta_crops', 0)) > 0
    print(f'>>> Loaded checkpoint: epoch={checkpoint_epoch}, selection={checkpoint_selection}')
    print(
        f'>>> Calibrating {eval_cfg["experiment"]} with {calibration_method.upper()} '
        f'({"TTA" if use_tta else "single-crop"})'
    )
    val_inference = calibration_utils.collect_split_logits_with_oom_retry(
        model=model,
        raw_dataset=raw_val,
        preprocessor=preprocessor,
        cfg=eval_cfg,
        device=device,
        adjust_logits_fn=adjust_logits_for_eval,
        split_label='validation calibration',
        use_tta=use_tta,
    )
    test_inference = calibration_utils.collect_split_logits_with_oom_retry(
        model=model,
        raw_dataset=raw_test,
        preprocessor=preprocessor,
        cfg=eval_cfg,
        device=device,
        adjust_logits_fn=adjust_logits_for_eval,
        split_label='test evaluation',
        use_tta=use_tta,
    )

    if calibration_method == 'ts':
        fit = calibration_utils.fit_temperature_scaling(
            logits=val_inference.logits,
            targets=val_inference.targets,
        )
    else:
        fit = calibration_utils.fit_noisy_temperature_scaling(
            logits=val_inference.logits,
            targets=val_inference.targets,
            noise_transition_matrix=np.asarray(noise_summary['matrix'], dtype=np.float64),
            n_bins=int(eval_cfg.get('calibration_n_bins', 15)),
        )

    split_metadata = {
        'effective_eval_split': eval_cfg.get('_effective_eval_split'),
        'eval_split_name': 'test',
        'eval_split_role': 'test',
        'eval_split_label': 'test split',
        'checkpoint_epoch': checkpoint_epoch,
        'checkpoint_selection': checkpoint_selection,
    }
    payload = calibration_utils.build_calibrated_eval_payload(
        cfg=eval_cfg,
        split_metadata=split_metadata,
        val_inference=val_inference,
        test_inference=test_inference,
        calibration_fit=fit,
        noise_summary=noise_summary,
    )
    result_path = calibration_utils.save_payload(payload, eval_cfg['output_dir'])
    primary, source = select_primary_metrics(payload)
    print(
        f"  Calibration fitted: T={fit.temperature:.6f} | "
        f"{fit.objective_name} {fit.objective_before:.6f} -> {fit.objective_after:.6f}"
    )
    print(
        f"  Test metrics after calibration ({source}): "
        f"mAP={float(primary['mAP']):.6f} "
        f"Acc={float(primary['Acc']):.6f} "
        f"CF1={float(primary['CF1']):.6f} "
        f"ECE={float(primary.get('ECE', 0.0)):.6f}"
    )
    print(f'  Calibrated results saved to {result_path}')
    return payload, result_path


def train(cfg):
    device = torch.device(f'cuda:{cfg["gpu"]}' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> Training experiment: {cfg['experiment']} on {device}")
    print(f"    Backbone flags: use_sr={cfg['use_sr']}, use_coord_att={cfg['use_coord_att']}")
    print(
        '    v13.4 flags: '
        f"sampler_mode={cfg.get('sampler_mode')}, "
        f"use_class_weights={bool(cfg.get('use_class_weights', True))}, "
        f"loss_name={cfg.get('loss_name')}, "
        f"use_shape_distortions={bool(cfg.get('use_shape_distortions', True))}, "
        f"calibration_method={cfg.get('calibration_method', 'none')}"
    )
    raw_train, raw_val, train_set, val_set, preprocessor = build_datasets(cfg, str(device))
    class_counts = raw_train.get_class_counts()
    val_loader = make_val_loader(cfg, val_set)
    split_mode = str(cfg.get('split_mode', 'predefined'))
    use_per_epoch_eval = split_mode != 'full_test'

    model = V13Model(cfg, class_counts.tolist(), pretrained=True).to(device)
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f'    Total params: {total_params:,} | Trainable: {trainable_params:,}')
    print(f'    Class counts : {class_counts}')
    print(
        f"    Train logit adjust tau: {cfg.get('train_logit_adjust_tau', 1.0)} | "
        f"Eval logit adjust tau: {cfg.get('eval_logit_adjust_tau', 0.0)}"
    )
    if model.use_noise_adaptation:
        print(
            f"    Noise adaptation: enabled | lambda={model.noise_lambda} | "
            f"warmup_epochs={model.noise_warmup_epochs} | "
            f"layer_lr_scale={model.noise_layer_lr_scale} | "
            f"offdiag_init={model.noise_offdiag_init}"
        )
    if model.uses_c2f:
        print(f'    Coarse names : {model.coarse_names}')
    if model.uses_pairtrain:
        print(f'    Confusion pairs: {model.pairs}')
    if not use_per_epoch_eval:
        print(
            '    Full-test mode: skipping per-epoch evaluation on test.txt; '
            'the final EMA checkpoint will be tested once after training.'
        )

    best_records = {
        'val_mAP': {
            'value': None,
            'epoch': 0,
            'path': os.path.join(cfg['output_dir'], f"{cfg['experiment']}_best_val_mAP_ema.pth"),
        },
        'val_Acc': {
            'value': None,
            'epoch': 0,
            'path': os.path.join(cfg['output_dir'], f"{cfg['experiment']}_best_val_Acc_ema.pth"),
        },
        'val_CF1': {
            'value': None,
            'epoch': 0,
            'path': os.path.join(cfg['output_dir'], f"{cfg['experiment']}_best_val_CF1_ema.pth"),
        },
    }
    train_loader = make_train_loader(cfg, raw_train, train_set, sampler_mode=cfg.get('sampler_mode', 'balanced'))
    ema = base.EMAModel(model, decay=cfg['ema_decay'])
    param_groups = []
    noise_params = []
    if getattr(model, 'noise_transition', None) is not None:
        noise_params = list(model.noise_transition.parameters())
    noise_param_ids = {id(param) for param in noise_params}
    main_params = [param for param in model.parameters() if id(param) not in noise_param_ids]
    if main_params:
        param_groups.append({
            'params': main_params,
            'lr': cfg['lr'],
            'weight_decay': cfg['weight_decay'],
        })
    if noise_params:
        param_groups.append({
            'params': noise_params,
            'lr': cfg['lr'] * float(cfg.get('noise_layer_lr_scale', 1.0)),
            'weight_decay': cfg['weight_decay'],
        })
    optimizer = base.optim.AdamW(param_groups, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = base.WarmupCosineScheduler(optimizer, cfg['warmup_epochs'], cfg['epochs'])

    for epoch in range(cfg['epochs']):
        scheduler.step(epoch)
        base.train_one_epoch(model, train_loader, optimizer, scheduler, ema, device, cfg, epoch)
        ema.apply_shadow(model)
        if use_per_epoch_eval:
            preds, probs, tgt, aux_stats = evaluate(model, val_loader, device)
            val_metrics = base.compute_metrics(preds, probs, tgt, cfg['num_classes'])
            val_metrics['aux_stats'] = aux_stats
            print(
                f"  EMA Val mAP:{val_metrics['mAP'] * 100:.2f}%  "
                f"CF1:{val_metrics['CF1'] * 100:.2f}%  "
                f"Acc:{val_metrics['Acc'] * 100:.2f}%"
            )
            for metric_name in ['mAP', 'Acc', 'CF1']:
                selection = f'val_{metric_name}'
                current_value = float(val_metrics[metric_name])
                if best_records[selection]['value'] is None or current_value > best_records[selection]['value']:
                    best_records[selection]['value'] = current_value
                    best_records[selection]['epoch'] = epoch + 1
                    base.save_best_checkpoint(
                        best_records[selection]['path'],
                        best_records[selection]['epoch'],
                        model,
                        ema,
                        current_value,
                        cfg,
                        class_counts,
                        checkpoint_selection=selection,
                    )
                    print(
                        f"  *** New best EMA {metric_name}: {current_value * 100:.2f}% "
                        f"(epoch {epoch + 1}) ***"
                    )
        elif epoch + 1 == cfg['epochs']:
            final_epoch = epoch + 1
            final_path = os.path.join(cfg['output_dir'], f"{cfg['experiment']}_last_epoch_ema.pth")
            base.save_best_checkpoint(
                final_path,
                final_epoch,
                model,
                ema,
                None,
                cfg,
                class_counts,
                checkpoint_selection='last_epoch_ema',
            )
            for selection in best_records.keys():
                best_records[selection]['value'] = None
                best_records[selection]['epoch'] = final_epoch
                best_records[selection]['path'] = final_path
            print(f'  Saved final EMA checkpoint from epoch {final_epoch} for one-shot test evaluation.')
        ema.restore(model)

    if use_per_epoch_eval:
        print(f"\n[{cfg['experiment']}] Best checkpoints on validation:")
        for selection, record in best_records.items():
            if record['value'] is None:
                continue
            print(
                f"  {selection}: {record['value'] * 100:.2f}% "
                f"at epoch {record['epoch']} | {record['path']}"
            )
    else:
        print(f"\n[{cfg['experiment']}] Final EMA checkpoint epoch: {best_records['val_mAP']['epoch']} (one-shot test mode)")
    return best_records, class_counts, raw_val, preprocessor


def run_with_oom_retry(cfg):
    attempt = 0
    while True:
        attempt += 1
        try:
            print('=' * 78)
            print(f"train_v13_4.py - Experiment: {cfg['experiment'].upper()} | attempt {attempt}")
            print('Plain EfficientNetV2-S + v13.4 missing-ablation experiment runner')
            print('=' * 78)
            for key in ['batch_size', 'grad_accum_steps', 'lr', 'epochs', 'ema_decay', 'label_smoothing', 'experiment']:
                print(f'  {key}: {cfg[key]}')
            print(f"  split_mode: {cfg['split_mode']}")
            print(f"  fusion_type: {cfg['fusion_type']}")
            print(f"  local_topk: {cfg['local_topk']}")
            print(f"  local_loss_weight: {cfg['local_loss_weight']}")
            print(f"  use_shape_distortions: {bool(cfg.get('use_shape_distortions', True))}")
            print(f"  sampler_mode: {cfg.get('sampler_mode')}")
            print(f"  use_class_weights: {bool(cfg.get('use_class_weights', True))}")
            print(f"  loss_name: {cfg.get('loss_name')}")
            print(f"  train_logit_adjust_tau: {cfg.get('train_logit_adjust_tau', 1.0)}")
            print(f"  eval_logit_adjust_tau: {cfg.get('eval_logit_adjust_tau', 0.0)}")
            print(f"  calibration_method: {cfg.get('calibration_method', 'none')}")
            print(f"  calibration_n_bins: {cfg.get('calibration_n_bins', 15)}")
            print(f"  use_noise_adaptation: {bool(cfg.get('use_noise_adaptation', False))}")
            if bool(cfg.get('use_noise_adaptation', False)):
                print(f"  noise_lambda: {cfg.get('noise_lambda', 0.0)}")
                print(f"  noise_warmup_epochs: {cfg.get('noise_warmup_epochs', 0)}")
                print(f"  noise_layer_lr_scale: {cfg.get('noise_layer_lr_scale', 1.0)}")
                print(f"  noise_offdiag_init: {cfg.get('noise_offdiag_init', 0.01)}")
            if cfg['fusion_type'] == 'weak_gated':
                print(f"  weak_gate_alpha_max: {cfg['weak_gate_alpha_max']}")
                print(f"  weak_gate_init: {cfg['weak_gate_init']}")
            if cfg['split_mode'] == 'predefined':
                print('  training splits: train.txt / val.txt')
                print('  test.txt is evaluated only by the separate test.py entry point')
            else:
                print('  full_test mode: trainval.txt / test.txt')
            if int(cfg.get('max_train_samples', 0)) > 0 or int(cfg.get('max_eval_samples', 0)) > 0:
                print(f"  max_train_samples: {cfg.get('max_train_samples', 0)}")
                print(f"  max_eval_samples: {cfg.get('max_eval_samples', 0)}")
            print('=' * 78)
            return base.run_experiment_once(cfg)
        except RuntimeError as exc:
            if not base.is_oom_error(exc):
                raise
            if not torch.cuda.is_available():
                raise
            previous_batch_size = int(cfg['batch_size'])
            previous_grad_accum = int(cfg['grad_accum_steps'])
            if previous_batch_size <= 1:
                raise RuntimeError('CUDA OOM persisted even with batch_size=1; aborting.') from exc
            new_batch_size = max(1, previous_batch_size // 2)
            new_grad_accum = max(1, previous_grad_accum * 2)
            print('\n' + '!' * 78)
            print(
                'CUDA OOM detected. Restarting from scratch with '
                f'batch_size {previous_batch_size} -> {new_batch_size}, '
                f'grad_accum_steps {previous_grad_accum} -> {new_grad_accum}'
            )
            print('!' * 78 + '\n')
            cfg['batch_size'] = new_batch_size
            cfg['grad_accum_steps'] = new_grad_accum
            torch.cuda.empty_cache()


def install_v13_4_overrides():
    base.EXPERIMENTS = EXPERIMENTS
    base.EXPERIMENT_PRESETS = EXPERIMENT_PRESETS
    base.DEFAULT_CFG = DEFAULT_CFG
    base.VOCSingleLabelDataset = VOCSingleLabelDataset
    base.V13Model = V13Model
    base.build_transforms = build_transforms
    base.build_datasets = build_datasets
    base.build_test_artifacts = build_test_artifacts
    base.make_train_loader = make_train_loader
    base.make_val_loader = make_val_loader
    base.evaluate = evaluate
    base.evaluate_active_split = evaluate_active_split
    base.train = train
    base.run_experiment_once = run_experiment_once


def run_experiment_once(cfg):
    os.makedirs(cfg['output_dir'], exist_ok=True)
    base.seed_everything(int(cfg['seed']))
    with open(os.path.join(cfg['output_dir'], 'config.json'), 'w', encoding='utf-8') as handle:
        json.dump(cfg, handle, indent=2, ensure_ascii=False, default=str)
    best_records, _, _, _ = train(cfg)
    summary = {
        selection: {
            'validation_metric': record.get('value'),
            'epoch': record.get('epoch'),
            'checkpoint_path': record.get('path'),
        }
        for selection, record in best_records.items()
    }
    with open(os.path.join(cfg['output_dir'], 'validation_best_checkpoints.json'), 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description='v13.4 missing-ablation otoscope classification experiments')

    def add(*names, **kwargs):
        # Keep only explicitly provided CLI values so experiment presets remain intact.
        kwargs.setdefault('default', argparse.SUPPRESS)
        parser.add_argument(*names, **kwargs)

    add('--experiment', type=str, choices=EXPERIMENTS)
    add('--data_root', type=str)
    add('--output_dir', type=str)
    add('--epochs', type=int)
    add('--batch_size', type=int)
    add('--grad_accum_steps', type=int)
    add('--lr', type=float)
    add('--weight_decay', type=float)
    add('--warmup_epochs', type=int)
    add('--ema_decay', type=float)
    add('--tta_crops', type=int)
    add('--label_smoothing', type=float)
    add('--workers', type=int)
    add('--gpu', type=int)
    add('--scale_size', type=int)
    add('--crop_size', type=int)
    add('--seed', type=int)
    add('--num_classes', type=int)
    add('--use_sr', type=str2bool)
    add('--sr_scale', type=int, choices=[2, 4])
    add('--sr_backend', type=str)
    add('--sr_model_path', type=str)
    add('--sr_opencv_algo', type=str)
    add('--sr_cache_dir', type=str)
    add('--use_coord_att', type=str2bool)

    add('--coarse_map', type=str)
    add('--coarse_names', type=str)
    add('--coarse_loss_weight', type=float)
    add('--split_mode', type=str, choices=['predefined', 'full_test'])
    add('--confusion_pairs', type=str)

    add('--local_topk', type=int)
    add('--local_loss_weight', type=float)
    add('--local_dropout', type=float)
    add('--local_hidden_dim', type=int)

    add('--fusion_type', type=str, choices=['concat', 'weak_gated'])
    add('--weak_gate_alpha_max', type=float)
    add('--weak_gate_init', type=float)
    add('--weak_gate_hidden_dim', type=int)
    add('--attn_pool_temperature', type=float)

    add('--use_shape_distortions', type=str2bool)
    add('--sampler_mode', type=str, choices=['balanced', 'natural'])
    add('--use_class_weights', type=str2bool)
    add('--loss_name', type=str, choices=['cross_entropy', 'balanced_softmax', 'logit_adjustment'])
    add('--train_logit_adjust_tau', type=float)
    add('--eval_logit_adjust_tau', type=float)
    add('--calibration_method', type=str, choices=['none', 'ts', 'nts'])
    add('--calibration_n_bins', type=int)
    add('--use_noise_adaptation', type=str2bool)
    add('--noise_lambda', type=float)
    add('--noise_warmup_epochs', type=int)
    add('--noise_layer_lr_scale', type=float)
    add('--noise_offdiag_init', type=float)
    add('--max_train_samples', type=int)
    add('--max_eval_samples', type=int)
    return parser.parse_args()


def main():
    install_v13_4_overrides()
    args = parse_args()
    cli_cfg = vars(args)
    selected_experiment = cli_cfg.get('experiment', DEFAULT_CFG['experiment'])
    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg.update(EXPERIMENT_PRESETS.get(selected_experiment, {}))
    cfg.update(cli_cfg)
    cfg['experiment'] = selected_experiment
    run_with_oom_retry(cfg)


install_v13_4_overrides()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
train_v13_2_cv.py
=================
Scheme-B v13.2 experiments for fine-grained otoscope classification.

This version supports a cheaper model-selection workflow:
1) a predefined 8:1:1 train/val/test split for model comparison
2) optional deterministic fixed validation splitting on trainval.txt
3) optional stratified K-fold cross-validation when stricter selection is worth the cost
4) final evaluation on the active evaluation split:
   - val.txt under predefined
   - the fixed validation split under fixed_val
   - the held-out validation fold under kfold
   - test.txt under full_test

Supported experiments (--experiment):
  baseline                           : plain EfficientNetV2-S (no SR, no CoordAtt, no local branch)
  local_topk2_ref                    : best v13.1 setup (top-k=2 + concat fusion)
  local_topk2_weakgate_a010          : top-k=2 + conservative weak-gated fusion, alpha_max=0.10
  local_topk2_weakgate_a020          : top-k=2 + conservative weak-gated fusion, alpha_max=0.20
  local_topk2_weakgate_c2f_l02_a010  : weak-gated fusion + coarse head (weight=0.20), alpha_max=0.10
  local_topk2_weakgate_c2f_l02_a020  : weak-gated fusion + coarse head (weight=0.20), alpha_max=0.20

Split modes:
  --split_mode predefined : read train.txt / val.txt / test.txt from ImageSets/Main
  --split_mode fixed_val  : train/val split is created once from trainval.txt using
                            a deterministic stratified holdout split
  --split_mode kfold      : train/val split is created from trainval.txt using StratifiedKFold
                            and final evaluation is reported on that validation fold
  --split_mode full_test  : train on trainval.txt, evaluate on test.txt

OOM fallback:
- start from the user-provided batch_size / grad_accum_steps
- if CUDA out-of-memory happens, halve batch_size and double grad_accum_steps
- retry from scratch until the run succeeds or batch_size reaches 1
"""

import os
import json
import math
import copy
import random
import argparse
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from PIL import Image

warnings.filterwarnings('ignore')

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False
try:
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet
    HAS_REALESRGAN = True
except ImportError:
    HAS_REALESRGAN = False


CLASS_NAMES = [
    'normal', 'secretory_otitis_media', 'acute_otitis_media',
    'chronic_otitis_media', 'poor_ventilation', 'bullous_myringitis',
    'tympanic_perforation', 'tympanic_tube', 'tympanosclerosis',
    'ear_canal_cerumen', 'adhesive_otitis_media', 'cholesteatoma',
    'fungal_otitis_externa', 'tympanic_hemotympanum', 'ear_canal_foreign_body',
]

NUM_CLASSES = len(CLASS_NAMES)
EXPERIMENTS = [
    'baseline',
    'local_topk2_ref',
    'local_topk2_weakgate_a010',
    'local_topk2_weakgate_a020',
    'local_topk2_weakgate_c2f_l02_a010',
    'local_topk2_weakgate_c2f_l02_a020',
]

# Coarse groups used by the weak coarse-to-fine auxiliary branch.
# 0: normal
# 1: effusion / ventilation / adhesion-related middle-ear conditions
# 2: acute / hemorrhagic inflammatory patterns
# 3: chronic structural / post-structural tympanic membrane disorders
# 4: ear-canal / external-canal conditions
DEFAULT_COARSE_MAP = '0,1,2,3,1,2,3,3,3,4,1,3,4,2,4'
DEFAULT_COARSE_NAMES = 'normal,effusion_related,acute_inflammatory,chronic_structural,ear_canal_external'

EXPERIMENT_PRESETS = {
    'baseline': {
        'use_local': False,
        'use_c2f': False,
        'fusion_type': 'concat',
        'local_topk': 2,
        'weak_gate_alpha_max': 0.0,
        'weak_gate_init': 0.0,
    },
    'local_topk2_ref': {
        'use_local': False,
        'use_c2f': False,
        'fusion_type': 'concat',
        'local_topk': 2,
        'weak_gate_alpha_max': 0.0,
    },
    'local_topk2_weakgate_a010': {
        'use_local': True,
        'use_c2f': False,
        'fusion_type': 'concat',
        'local_topk': 2,
        'weak_gate_alpha_max': 0.0,
        'weak_gate_init': 0.0,
    },
    'local_topk2_weakgate_a020': {
        'use_local': True,
        'use_c2f': False,
        'fusion_type': 'weak_gated',
        'local_topk': 2,
        'weak_gate_alpha_max': 0.20,
        'weak_gate_init': 0.08,
    },
    'local_topk2_weakgate_c2f_l02_a010': {
        'use_local': True,
        'use_c2f': True,
        'fusion_type': 'weak_gated',
        'local_topk': 2,
        'coarse_loss_weight': 0.20,
        'weak_gate_alpha_max': 0.10,
        'weak_gate_init': 0.04,
    },
    'local_topk2_weakgate_c2f_l02_a020': {
        'use_local': True,
        'use_c2f': True,
        'fusion_type': 'weak_gated',
        'local_topk': 2,
        'coarse_loss_weight': 0.20,
        'weak_gate_alpha_max': 0.20,
        'weak_gate_init': 0.08,
    },
}

DEFAULT_CFG = {
    'num_classes': NUM_CLASSES,
    'epochs': 100,
    'batch_size': 32,
    'grad_accum_steps': 1,
    'lr': 1e-4,
    'weight_decay': 1e-4,
    'warmup_epochs': 5,
    'scale_size': 640,
    'crop_size': 576,
    'ema_decay': 0.999,
    'tta_crops': 5,
    'label_smoothing': 0.1,
    'data_root': '/mnt/MobileNet_v3/data_merged/VOCdevkit/VOC2007',
    'output_dir': '/mnt/MobileNet_v3/v13_2_results',
    'workers': 32,
    'gpu': 0,
    'seed': 42,
    'use_sr': False,
    'sr_scale': 2,
    'sr_backend': 'auto',
    'sr_model_path': '',
    'sr_opencv_algo': 'espcn',
    'sr_cache_dir': './sr_weights',
    'use_coord_att': False,
    'experiment': 'baseline',
    'use_local': True,
    'use_c2f': False,
    'fusion_type': 'weak_gated',
    # Coarse-to-fine auxiliary branch.
    'coarse_map': DEFAULT_COARSE_MAP,
    'coarse_names': DEFAULT_COARSE_NAMES,
    'coarse_loss_weight': 0.20,
    # Local discriminative branch.
    'local_topk': 2,
    'local_loss_weight': 0.20,
    'local_dropout': 0.10,
    'local_hidden_dim': 512,
    # Conservative weak gate.
    'weak_gate_alpha_max': 0.10,
    'weak_gate_init': 0.04,
    'weak_gate_hidden_dim': 256,
    # Compatibility.
    'attn_pool_temperature': 1.0,
    'gated_hidden_dim': 256,
    'confusion_pairs': '',
    'split_mode': 'predefined',
    'fixed_val_ratio': 0.25,
    'cv_num_folds': 4,
    'cv_fold_index': 0,
}

REALESRGAN_URLS = {

    2: 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
    4: 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
}
REALESRGAN_WEIGHT_NAMES = {2: 'RealESRGAN_x2plus.pth', 4: 'RealESRGAN_x4plus.pth'}


class VOCSingleLabelDataset:
    def __init__(self, img_dir, anno_dir, split_file, class_names=CLASS_NAMES):
        self.img_dir = img_dir
        self.anno_dir = anno_dir
        self.class_names = class_names
        self.class_to_idx = {n: i for i, n in enumerate(class_names)}
        self.num_classes = len(class_names)
        with open(split_file, 'r', encoding='utf-8') as f:
            raw_ids = [line.strip().split()[0] for line in f if line.strip()]
        self.image_ids, self.labels, self.records = [], [], []
        skipped = 0
        for img_id in raw_ids:
            xml_path = os.path.join(anno_dir, f"{img_id}.xml")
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
            self.image_ids.append(img_id)
            self.labels.append(label_idx)
            self.records.append({'id': img_id, 'label': label_idx})
        # Keep a stable alias so downstream code can rely on either name.
        self.ids = self.image_ids
        print(f"[Dataset] Loaded {len(self)} samples, {self.num_classes} classes, split={os.path.basename(split_file)}"
              f"{f', skipped={skipped}' if skipped else ''}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            path = os.path.join(self.img_dir, f"{img_id}{ext}")
            if os.path.exists(path):
                return {'image': Image.open(path).convert('RGB'), 'label': self.labels[idx], 'name': img_id}
        path = os.path.join(self.img_dir, f"{img_id}.jpg")
        return {'image': Image.open(path).convert('RGB'), 'label': self.labels[idx], 'name': img_id}

    def get_class_counts(self):
        c = np.zeros(self.num_classes, dtype=np.int64)
        for lbl in self.labels:
            c[lbl] += 1
        return c

    def get_sample_weights(self):
        counts = np.maximum(self.get_class_counts().astype(np.float64), 1.0)
        cw = 1.0 / counts
        return [cw[lbl] for lbl in self.labels]


class SuperResPreprocessor:
    def __init__(self, scale=2, backend='auto', model_path='',
                 opencv_algo='espcn', cache_dir='./sr_weights', device='cpu'):
        self.scale = scale
        self.backend = self._resolve(backend)
        self.device = device
        self._up = None
        if self.backend == 'realesrgan':
            self._init_realesrgan(scale, cache_dir)
        elif self.backend == 'opencv':
            self._init_opencv(scale, model_path, opencv_algo)
        print(f"[SuperResPreprocessor] backend={self.backend}, scale=x{scale}")

    def _resolve(self, req):
        if req != 'auto':
            return req
        if HAS_REALESRGAN:
            return 'realesrgan'
        if HAS_CV2:
            try:
                cv2.dnn_superres.DnnSuperResImpl_create()
                return 'opencv'
            except AttributeError:
                pass
        return 'lanczos'

    def _init_realesrgan(self, scale, cache_dir):
        import importlib
        import urllib.request
        os.makedirs(cache_dir, exist_ok=True)
        wn = REALESRGAN_WEIGHT_NAMES[scale]
        wp = os.path.join(cache_dir, wn)
        RRDBNet_cls = None
        for mp in ['basicsr.archs.rrdbnet_arch', 'realesrgan.archs.rrdbnet_arch']:
            try:
                RRDBNet_cls = getattr(importlib.import_module(mp), 'RRDBNet')
                break
            except Exception:
                pass
        if RRDBNet_cls is None:
            self.backend = 'lanczos'
            return
        RESR_cls = None
        for mp in ['realesrgan', 'realesrgan.realesrgan']:
            try:
                RESR_cls = getattr(importlib.import_module(mp), 'RealESRGANer')
                break
            except Exception:
                pass
        if RESR_cls is None:
            self.backend = 'lanczos'
            return
        if not os.path.exists(wp):
            try:
                urllib.request.urlretrieve(REALESRGAN_URLS[scale], wp)
            except Exception:
                self.backend = 'lanczos'
                return
        model = RRDBNet_cls(num_in_ch=3, num_out_ch=3, num_feat=64,
                            num_block=23, num_grow_ch=32, scale=scale)
        gid = 0 if self.device != 'cpu' else None
        self._up = RESR_cls(scale=scale, model_path=wp, model=model,
                            tile=256, tile_pad=10, pre_pad=0, half=False, gpu_id=gid)

    def _init_opencv(self, scale, model_path, algo):
        if not model_path or not os.path.exists(model_path):
            self.backend = 'lanczos'
            return
        try:
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(model_path)
            sr.setModel(algo, scale)
            self._up = sr
        except Exception:
            self.backend = 'lanczos'

    def __call__(self, img):
        if self.backend == 'realesrgan':
            arr = np.array(img)
            try:
                out, _ = self._up.enhance(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), outscale=self.scale)
                return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            except Exception:
                pass
        elif self.backend == 'opencv':
            arr = np.array(img)
            try:
                out = self._up.upsample(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            except Exception:
                pass
        w, h = img.size
        return img.resize((w * self.scale, h * self.scale), Image.LANCZOS)


class OtoscopePreprocessor:
    def __init__(self, clip_limit=2.0, tile_size=8, reflection_thresh=250, inpaint_radius=3):
        self.cl = clip_limit
        self.ts = tile_size
        self.rt = reflection_thresh
        self.ir = inpaint_radius

    def __call__(self, img):
        if not HAS_CV2:
            return img
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.cl, tileGridSize=(self.ts, self.ts))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        mask = (gray > self.rt).astype(np.uint8) * 255
        if mask.sum() > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.dilate(mask, k, iterations=1)
            arr = cv2.inpaint(arr, mask, self.ir, cv2.INPAINT_TELEA)
        return Image.fromarray(arr)


class CombinedPreprocessor:
    def __init__(self, use_sr=True, sr_scale=2, sr_backend='auto',
                 sr_model_path='', sr_opencv_algo='espcn', sr_cache_dir='./sr_weights',
                 device='cpu'):
        self.sr = (SuperResPreprocessor(scale=sr_scale, backend=sr_backend,
                                        model_path=sr_model_path, opencv_algo=sr_opencv_algo,
                                        cache_dir=sr_cache_dir, device=device)
                   if use_sr else None)
        self.oto = OtoscopePreprocessor()

    def __call__(self, img):
        if self.sr:
            img = self.sr(img)
        return self.oto(img)


class CoordAtt(nn.Module):
    def __init__(self, inp, reduction=32):
        super().__init__()
        mid = max(8, inp // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(inp, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(mid, inp, 1, bias=False)
        self.conv_w = nn.Conv2d(mid, inp, 1, bias=False)

    def forward(self, x):
        _, _, h, w = x.shape
        xh = self.pool_h(x)
        xw = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([xh, xw], dim=2))))
        xh_a, xw_a = torch.split(y, [h, w], dim=2)
        return x * torch.sigmoid(self.conv_h(xh_a)) * torch.sigmoid(self.conv_w(xw_a.permute(0, 1, 3, 2)))


class Backbone(nn.Module):
    def __init__(self, pretrained=True, use_coord_att=True):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_v2_s(weights=weights)
        self.features = backbone.features
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 128, 128)
            for i in range(6):
                dummy = self.features[i](dummy)
            ch5 = dummy.shape[1]
            dummy = self.features[6](dummy)
            ch6 = dummy.shape[1]
        self.ca5 = CoordAtt(ch5) if use_coord_att else None
        self.ca6 = CoordAtt(ch6) if use_coord_att else None
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        for i in range(5):
            x = self.features[i](x)
        x = self.features[5](x)
        if self.ca5 is not None:
            x = self.ca5(x)
        x = self.features[6](x)
        if self.ca6 is not None:
            x = self.ca6(x)
        x = self.features[7](x)
        feat_map = x
        feat_vec = self.avgpool(x).flatten(1)
        return feat_vec, feat_map


class StandardHead(nn.Module):
    def __init__(self, feat_dim=1280, num_classes=NUM_CLASSES, dropout=0.2):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))

    def forward(self, feat_vec):
        return self.fc(feat_vec)


class AttentionPooling(nn.Module):
    def __init__(self, channels=1280, temperature=1.0):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.temperature = temperature

    def forward(self, feat_map):
        b, c, h, w = feat_map.shape
        attn = self.score(feat_map).view(b, -1) / max(self.temperature, 1e-6)
        attn = torch.softmax(attn, dim=1)
        tokens = feat_map.view(b, c, -1)
        pooled = torch.sum(tokens * attn.unsqueeze(1), dim=2)
        return pooled, attn.view(b, 1, h, w)


class TopKLocalBranch(nn.Module):
    def __init__(self, channels=1280, topk=6, hidden_dim=512, dropout=0.1, num_classes=NUM_CLASSES):
        super().__init__()
        self.topk = topk
        self.score = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.proj = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels),
        )
        self.local_head = StandardHead(channels, num_classes, dropout=dropout)

    def forward(self, feat_map):
        b, c, h, w = feat_map.shape
        score_map = self.score(feat_map).view(b, -1)
        k = min(self.topk, score_map.size(1))
        topk_idx = torch.topk(score_map, k=k, dim=1).indices
        tokens = feat_map.view(b, c, -1).transpose(1, 2)
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, c)
        local_tokens = torch.gather(tokens, dim=1, index=gather_idx)
        local_feat = local_tokens.mean(dim=1)
        local_feat = self.proj(local_feat)
        local_logits = self.local_head(local_feat)
        return local_feat, local_logits, score_map.view(b, 1, h, w)



class WeakGatedFusion(nn.Module):
    def __init__(self, feat_dim=1280, hidden_dim=256, alpha_max=0.10, alpha_init=0.04, dropout=0.1):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.local_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if self.alpha_max <= 1e-8:
            bias = 0.0
        else:
            ratio = max(min(alpha_init / self.alpha_max, 0.999), 0.001)
            bias = math.log(ratio / (1.0 - ratio))
        self.gate_bias = nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    def forward(self, global_feat, local_feat):
        local_proj = self.local_proj(local_feat)
        raw = self.gate_mlp(torch.cat([global_feat, local_feat], dim=1)) + self.gate_bias.view(1, 1)
        gate = torch.sigmoid(raw) * self.alpha_max
        fused = global_feat + gate * local_proj
        return fused, gate


class V13Model(nn.Module):
    def __init__(self, cfg, class_counts, pretrained=True):
        super().__init__()
        self.cfg = cfg
        self.experiment = cfg['experiment']
        self.num_classes = cfg['num_classes']
        self.backbone = Backbone(pretrained=pretrained, use_coord_att=cfg['use_coord_att'])
        self.uses_pairtrain = False
        self.pairs = []

        counts = np.maximum(np.array(class_counts, dtype=np.float32), 1.0)
        inv = 1.0 / counts
        inv = inv / inv.sum() * len(inv)
        inv = np.clip(inv, 0.5, 10.0)
        self.register_buffer('class_weights', torch.tensor(inv, dtype=torch.float32))
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights, label_smoothing=cfg['label_smoothing'])

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.attn_pool = None
        self.local_branch = TopKLocalBranch(
            channels=1280,
            topk=cfg['local_topk'],
            hidden_dim=cfg['local_hidden_dim'],
            dropout=cfg['local_dropout'],
            num_classes=self.num_classes,
        ) if self.uses_local else None

        self.concat_fusion = None
        self.weak_gated_fusion = None
        if self.uses_local:
            if self.fusion_type == 'concat':
                self.concat_fusion = nn.Sequential(
                    nn.Linear(1280 * 2, 1280),
                    nn.SiLU(inplace=True),
                    nn.Dropout(0.2),
                )
            elif self.fusion_type == 'weak_gated':
                self.weak_gated_fusion = WeakGatedFusion(
                    feat_dim=1280,
                    hidden_dim=cfg['weak_gate_hidden_dim'],
                    alpha_max=cfg['weak_gate_alpha_max'],
                    alpha_init=cfg['weak_gate_init'],
                    dropout=cfg['local_dropout'],
                )
            else:
                raise ValueError(f"Unsupported fusion_type: {self.fusion_type}")

        self.head = StandardHead(1280, self.num_classes)

        coarse_ids, coarse_names = parse_coarse_map(cfg['coarse_map'], cfg['coarse_names'], self.num_classes)
        self.register_buffer('coarse_map_tensor', torch.tensor(coarse_ids, dtype=torch.long))
        self.coarse_names = coarse_names
        self.num_coarse_classes = len(coarse_names)
        self.coarse_head = StandardHead(1280, self.num_coarse_classes) if self.uses_c2f else None

    @property
    def uses_attnpool(self):
        return bool(self.cfg.get('use_attnpool', False))

    @property
    def uses_c2f(self):
        return bool(self.cfg.get('use_c2f', False))

    @property
    def uses_local(self):
        return bool(self.cfg.get('use_local', False))

    @property
    def fusion_type(self):
        return str(self.cfg.get('fusion_type', 'concat'))

    def pool_global(self, feat_map):
        if self.attn_pool is not None:
            return self.attn_pool(feat_map)
        return self.avgpool(feat_map).flatten(1), None

    def forward(self, x):
        base_feat, feat_map = self.backbone(x)
        global_feat, attn_map = self.pool_global(feat_map)
        main_feat = global_feat
        aux = {'feat_map': feat_map, 'global_feat': global_feat, 'attn_map': attn_map}
        if self.uses_local:
            local_feat, local_logits, local_score_map = self.local_branch(feat_map)
            aux['local_feat'] = local_feat
            aux['local_logits'] = local_logits
            aux['local_score_map'] = local_score_map
            if self.fusion_type == 'concat':
                main_feat = self.concat_fusion(torch.cat([global_feat, local_feat], dim=1))
                aux['fusion_gate'] = None
            elif self.fusion_type == 'weak_gated':
                main_feat, gate = self.weak_gated_fusion(global_feat, local_feat)
                aux['fusion_gate'] = gate
        logits = self.head(main_feat)
        aux['main_feat'] = main_feat
        if self.uses_c2f:
            aux['coarse_logits'] = self.coarse_head(global_feat)
        return logits, main_feat, aux

    def compute_loss(self, logits, feat_vec, aux, targets, epoch=0):
        fine_loss = self.criterion(logits, targets)
        coarse_loss = feat_vec.new_tensor(0.0)
        local_loss = feat_vec.new_tensor(0.0)
        pair_loss = feat_vec.new_tensor(0.0)
        total = fine_loss

        if self.uses_c2f:
            coarse_targets = self.coarse_map_tensor[targets]
            coarse_loss = F.cross_entropy(aux['coarse_logits'], coarse_targets)
            total = total + self.cfg['coarse_loss_weight'] * coarse_loss
        if self.uses_local:
            local_loss = self.criterion(aux['local_logits'], targets)
            total = total + self.cfg['local_loss_weight'] * local_loss

        return total, {
            'fine_loss': float(fine_loss.detach().item()),
            'coarse_loss': float(coarse_loss.detach().item()),
            'local_loss': float(local_loss.detach().item()),
            'pair_loss': float(pair_loss.detach().item()),
        }


class WrappedDataset(torch.utils.data.Dataset):

    def __init__(self, base, preprocessor=None, album_transform=None, tv_transform=None):
        self.base = base
        self.preprocessor = preprocessor
        self.album_transform = album_transform
        self.tv_transform = tv_transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        image, label = sample['image'], sample['label']
        if isinstance(image, torch.Tensor):
            image = transforms.ToPILImage()(image)
        if self.preprocessor:
            image = self.preprocessor(image)
        if self.album_transform:
            tensor = self.album_transform(image=np.array(image))['image']
        elif self.tv_transform:
            tensor = self.tv_transform(image)
        else:
            tensor = transforms.ToTensor()(image)
        return {'image': tensor, 'label': label}


def get_train_transform_album(crop_size):
    v2 = hasattr(A, 'Affine')
    aug = [A.Resize(crop_size, crop_size)]
    if v2:
        aug.append(A.Affine(translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
                            scale=(0.85, 1.15), rotate=(-30, 30),
                            border_mode=cv2.BORDER_REFLECT_101, p=0.7))
    else:
        aug.append(A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15,
                                      rotate_limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.7))
    distort = [A.ElasticTransform(alpha=30, sigma=5, p=1.0),
               A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0)]
    try:
        distort.append(A.OpticalDistortion(distort_limit=0.3, p=1.0))
    except TypeError:
        pass
    aug.append(A.OneOf(distort, p=0.3))
    aug.append(A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6))
    aug.append(A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=20, p=0.5))
    try:
        aug.append(A.RandomGamma(gamma_limit=(70, 130), p=0.3))
    except Exception:
        pass
    try:
        aug.append(A.Downscale(scale_range=(0.5, 0.9), p=0.2))
    except Exception:
        try:
            aug.append(A.Downscale(scale_min=0.5, scale_max=0.9, p=0.2))
        except Exception:
            pass
    try:
        aug.append(A.ImageCompression(quality_range=(50, 95), p=0.2))
    except Exception:
        try:
            aug.append(A.ImageCompression(quality_lower=50, quality_upper=95, p=0.2))
        except Exception:
            pass
    try:
        aug.append(A.GaussNoise(std_range=(0.02, 0.1), p=0.2))
    except TypeError:
        try:
            aug.append(A.GaussNoise(var_limit=(5, 25), p=0.2))
        except TypeError:
            aug.append(A.GaussNoise(p=0.2))
    try:
        aug.append(A.CoarseDropout(num_holes_range=(1, 4),
                                   hole_height_range=(crop_size // 20, crop_size // 10),
                                   hole_width_range=(crop_size // 20, crop_size // 10),
                                   fill=0, p=0.3))
    except TypeError:
        try:
            aug.append(A.CoarseDropout(max_holes=4, max_height=crop_size // 10,
                                       max_width=crop_size // 10, fill_value=0, p=0.3))
        except TypeError:
            aug.append(A.CoarseDropout(p=0.3))
    aug += [
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
    return A.Compose(aug)


def get_val_transform_album(crop_size):
    return A.Compose([
        A.Resize(crop_size, crop_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_train_transform_tv(scale_size, crop_size):
    return transforms.Compose([
        transforms.Resize((scale_size, scale_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])


def get_val_transform_tv(scale_size, crop_size):
    return transforms.Compose([
        transforms.Resize((scale_size, scale_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, v, n=1):
        self.val = v
        self.sum += v * n
        self.count += n
        self.avg = self.sum / self.count


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.opt = optimizer
        self.we = warmup_epochs
        self.te = total_epochs
        self.ml = min_lr
        self.base_lrs = [g['lr'] for g in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.we:
            scale = (epoch + 1) / max(self.we, 1)
        else:
            progress = (epoch - self.we) / max(1, self.te - self.we)
            scale = 0.5 * (1 + math.cos(math.pi * progress))
        for pg, base_lr in zip(self.opt.param_groups, self.base_lrs):
            pg['lr'] = max(base_lr * scale, self.ml)

    def get_lr(self):
        return [g['lr'] for g in self.opt.param_groups]


class EMAModel:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def compute_metrics(preds, probs, targets, num_classes=NUM_CLASSES):
    targets_oh = np.eye(num_classes)[targets]
    ap_per = []
    for c in range(num_classes):
        if targets_oh[:, c].sum() > 0:
            ap_per.append(average_precision_score(targets_oh[:, c], probs[:, c]))
        else:
            ap_per.append(0.0)
    return {
        'mAP': np.mean(ap_per),
        'Acc': accuracy_score(targets, preds),
        'CP': precision_score(targets, preds, average='macro', zero_division=0),
        'CR': recall_score(targets, preds, average='macro', zero_division=0),
        'CF1': f1_score(targets, preds, average='macro', zero_division=0),
        'OP': precision_score(targets, preds, average='micro', zero_division=0),
        'OR': recall_score(targets, preds, average='micro', zero_division=0),
        'OF1': f1_score(targets, preds, average='micro', zero_division=0),
        'mAP_per_class': ap_per,
        'precision_per_class': precision_score(targets, preds, average=None, zero_division=0, labels=range(num_classes)).tolist(),
        'recall_per_class': recall_score(targets, preds, average=None, zero_division=0, labels=range(num_classes)).tolist(),
        'f1_per_class': f1_score(targets, preds, average=None, zero_division=0, labels=range(num_classes)).tolist(),
        'confusion_matrix': confusion_matrix(targets, preds, labels=range(num_classes)).tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_logits, all_targets = [], []
    aux_stats = {}
    for batch in loader:
        imgs = batch['image'].to(device)
        logits, _, aux = model(imgs)
        all_logits.append(logits.cpu())
        all_targets.append(batch['label'])
        if 'attn_map' in aux and aux['attn_map'] is not None:
            aux_stats['has_attention'] = True
    logits_cat = torch.cat(all_logits)
    targets_np = torch.cat(all_targets).numpy()
    probs = torch.softmax(logits_cat, dim=1).numpy()
    preds = logits_cat.argmax(dim=1).numpy()
    return preds, probs, targets_np, aux_stats


def build_preprocessor(cfg, device_str='cpu'):
    return CombinedPreprocessor(
        use_sr=cfg['use_sr'], sr_scale=cfg['sr_scale'],
        sr_backend=cfg['sr_backend'], sr_model_path=cfg['sr_model_path'],
        sr_opencv_algo=cfg['sr_opencv_algo'], sr_cache_dir=cfg['sr_cache_dir'],
        device=device_str,
    )


def build_transforms(cfg):
    if HAS_ALBUM and HAS_CV2:
        train_album = get_train_transform_album(cfg['crop_size'])
        val_album = get_val_transform_album(cfg['crop_size'])
        train_tv = val_tv = None
    else:
        train_album = val_album = None
        train_tv = get_train_transform_tv(cfg['scale_size'], cfg['crop_size'])
        val_tv = get_val_transform_tv(cfg['scale_size'], cfg['crop_size'])
    return train_album, val_album, train_tv, val_tv


def _pick_existing_split(split_dir, candidates, split_role):
    for name in candidates:
        path = os.path.join(split_dir, name)
        if os.path.exists(path):
            print(f"[Dataset] Using {split_role} split: {name}")
            return path
    raise FileNotFoundError(
        f"Could not find a valid {split_role} split file in {split_dir}. "
        f"Tried: {', '.join(candidates)}"
    )



class IndexedSubsetDataset(torch.utils.data.Dataset):
    def __init__(self, base, indices, split_name='subset'):
        self.base = base
        self.indices = list(indices)
        self.split_name = split_name
        self.class_names = getattr(base, 'class_names', CLASS_NAMES)
        self.labels = [int(base.labels[i]) for i in self.indices]
        base_ids = getattr(base, 'ids', getattr(base, 'image_ids', None))
        if base_ids is None:
            raise AttributeError(f'{type(base).__name__} must define ids or image_ids for subset views.')
        self.ids = [base_ids[i] for i in self.indices]
        base_records = getattr(base, 'records', None)
        if base_records is not None:
            self.records = [base_records[i] for i in self.indices]
        else:
            self.records = [{'id': sid, 'label': lbl} for sid, lbl in zip(self.ids, self.labels)]
        self.id_to_label = {sid: lbl for sid, lbl in zip(self.ids, self.labels)}
        counts = self.get_class_counts()
        print(f"[Dataset] Built {split_name}: {len(self.indices)} samples, class counts={counts.tolist()}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.base[self.indices[idx]]

    def get_class_counts(self):
        return np.bincount(np.array(self.labels, dtype=np.int64), minlength=len(self.class_names))

    def get_sample_weights(self):
        counts = np.maximum(self.get_class_counts(), 1)
        return np.array([1.0 / counts[y] for y in self.labels], dtype=np.float32)


def _load_trainval_and_test(root, load_test=True):
    img_dir = os.path.join(root, 'JPEGImages')
    anno_dir = os.path.join(root, 'Annotations')
    split_dir = os.path.join(root, 'ImageSets', 'Main')
    trainval_txt = os.path.join(split_dir, 'trainval.txt')
    test_txt = os.path.join(split_dir, 'test.txt')
    if not os.path.exists(trainval_txt):
        raise FileNotFoundError(f'Missing required split file: {trainval_txt}')
    raw_trainval = VOCSingleLabelDataset(img_dir, anno_dir, trainval_txt)
    raw_test = None
    if load_test:
        if not os.path.exists(test_txt):
            raise FileNotFoundError(f'Missing required split file: {test_txt}')
        raw_test = VOCSingleLabelDataset(img_dir, anno_dir, test_txt)
    return raw_trainval, raw_test


def _load_predefined_splits(root, load_test=True):
    img_dir = os.path.join(root, 'JPEGImages')
    anno_dir = os.path.join(root, 'Annotations')
    split_dir = os.path.join(root, 'ImageSets', 'Main')
    train_txt = _pick_existing_split(split_dir, ['train.txt'], 'train')
    val_txt = _pick_existing_split(split_dir, ['val.txt'], 'validation')
    raw_train = VOCSingleLabelDataset(img_dir, anno_dir, train_txt)
    raw_val = VOCSingleLabelDataset(img_dir, anno_dir, val_txt)
    raw_test = None
    if load_test:
        test_txt = _pick_existing_split(split_dir, ['test.txt'], 'test')
        raw_test = VOCSingleLabelDataset(img_dir, anno_dir, test_txt)
    return raw_train, raw_val, raw_test


def _build_kfold_indices(labels, num_folds, fold_index, seed):
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    nonzero = counts[counts > 0]
    min_count = int(nonzero.min()) if len(nonzero) else 0
    if num_folds > min_count:
        raise ValueError(
            f'cv_num_folds={num_folds} is too large for stratified K-fold. '
            f'The rarest non-empty class only has {min_count} samples.'
        )
    if not (0 <= fold_index < num_folds):
        raise ValueError(f'cv_fold_index must be in [0, {num_folds - 1}], got {fold_index}')
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    all_indices = np.arange(len(labels), dtype=np.int64)
    splits = list(skf.split(all_indices, labels))
    train_idx, val_idx = splits[fold_index]
    return train_idx.tolist(), val_idx.tolist()


def _build_fixed_val_indices(labels, val_ratio, seed):
    labels = np.asarray(labels, dtype=np.int64)
    if not (0.0 < float(val_ratio) < 1.0):
        raise ValueError(f'fixed_val_ratio must be in (0, 1), got {val_ratio}')
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    nonzero = counts[counts > 0]
    min_count = int(nonzero.min()) if len(nonzero) else 0
    num_present_classes = int(len(nonzero))
    val_size = int(round(len(labels) * float(val_ratio)))
    if val_size < num_present_classes:
        raise ValueError(
            f'fixed_val_ratio={val_ratio} yields only {val_size} validation samples, '
            f'which is fewer than the {num_present_classes} non-empty classes.'
        )
    if min_count < 2:
        raise ValueError(
            'fixed_val requires at least 2 samples in every non-empty class so both '
            'train and validation splits can contain that class.'
        )
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=float(val_ratio), random_state=seed)
    all_indices = np.arange(len(labels), dtype=np.int64)
    train_idx, val_idx = next(splitter.split(all_indices, labels))
    train_counts = np.bincount(labels[train_idx], minlength=NUM_CLASSES)
    val_counts = np.bincount(labels[val_idx], minlength=NUM_CLASSES)
    missing_train = [c for c in range(NUM_CLASSES) if counts[c] > 0 and train_counts[c] <= 0]
    missing_val = [c for c in range(NUM_CLASSES) if counts[c] > 0 and val_counts[c] <= 0]
    if missing_train or missing_val:
        raise ValueError(
            'fixed_val split failed to preserve all non-empty classes. '
            f'missing_train={missing_train}, missing_val={missing_val}'
        )
    return train_idx.tolist(), val_idx.tolist()


def build_datasets(cfg, device_str='cpu'):
    root = cfg['data_root']
    split_mode = str(cfg.get('split_mode', 'predefined'))
    raw_trainval = raw_test = None

    if split_mode == 'predefined':
        raw_train, raw_val, _ = _load_predefined_splits(root, load_test=False)
        cfg['_effective_eval_split'] = 'val'
    elif split_mode == 'fixed_val':
        raw_trainval, raw_test = _load_trainval_and_test(root, load_test=False)
        train_idx, val_idx = _build_fixed_val_indices(
            raw_trainval.labels,
            float(cfg['fixed_val_ratio']),
            int(cfg['seed']),
        )
        raw_train = IndexedSubsetDataset(raw_trainval, train_idx, split_name='trainval_fixed_val_train')
        raw_val = IndexedSubsetDataset(raw_trainval, val_idx, split_name='trainval_fixed_val_val')
        cfg['_effective_eval_split'] = 'trainval_fixed_val'
    elif split_mode == 'kfold':
        raw_trainval, raw_test = _load_trainval_and_test(root, load_test=False)
        train_idx, val_idx = _build_kfold_indices(
            raw_trainval.labels,
            int(cfg['cv_num_folds']),
            int(cfg['cv_fold_index']),
            int(cfg['seed']),
        )
        raw_train = IndexedSubsetDataset(raw_trainval, train_idx, split_name=f"trainval_fold{cfg['cv_fold_index']}_train")
        raw_val = IndexedSubsetDataset(raw_trainval, val_idx, split_name=f"trainval_fold{cfg['cv_fold_index']}_val")
        cfg['_effective_eval_split'] = f"trainval_fold_{cfg['cv_fold_index']}"
    elif split_mode == 'full_test':
        raw_trainval, raw_test = _load_trainval_and_test(root, load_test=True)
        raw_train = raw_trainval
        raw_val = raw_test
        cfg['_effective_eval_split'] = 'test'
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    preprocessor = build_preprocessor(cfg, device_str=device_str)
    train_album, val_album, train_tv, val_tv = build_transforms(cfg)
    train_set = WrappedDataset(raw_train, preprocessor=preprocessor, album_transform=train_album, tv_transform=train_tv)
    val_set = WrappedDataset(raw_val, preprocessor=preprocessor, album_transform=val_album, tv_transform=val_tv)
    return raw_train, raw_val, train_set, val_set, preprocessor


def build_test_artifacts(cfg, device_str='cpu'):
    _, _, raw_test = _load_predefined_splits(cfg['data_root'], load_test=True)
    preprocessor = build_preprocessor(cfg, device_str=device_str)
    _, val_album, _, val_tv = build_transforms(cfg)
    test_set = WrappedDataset(raw_test, preprocessor=preprocessor, album_transform=val_album, tv_transform=val_tv)
    test_loader = make_val_loader(cfg, test_set)
    return raw_test, test_set, test_loader, preprocessor


def make_train_loader(cfg, raw_train, train_set, sampler_mode='balanced'):
    sampler = None
    shuffle = True
    if sampler_mode == 'balanced':
        weights = raw_train.get_sample_weights()
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        shuffle = False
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


def parse_index_list(text):
    text = str(text).strip()
    if not text:
        return []
    return sorted({int(x.strip()) for x in text.split(',') if x.strip()})


def parse_confusion_pairs(text):
    text = str(text).strip()
    if not text:
        return []
    pairs = []
    for chunk in text.split(';'):
        chunk = chunk.strip()
        if not chunk:
            continue
        nums = [int(x.strip()) for x in chunk.split(',') if x.strip()]
        if len(nums) != 2:
            raise ValueError(f'Invalid confusion pair spec: {chunk}')
        a, b = sorted(nums)
        if a == b:
            continue
        pairs.append((a, b))
    out = []
    seen = set()
    for p in pairs:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def pair_to_name(pair):
    return f'{pair[0]}_{pair[1]}'


def parse_coarse_map(map_text, name_text, num_classes):
    coarse_ids = [int(x.strip()) for x in str(map_text).split(',') if x.strip()]
    if len(coarse_ids) != num_classes:
        raise ValueError(f'coarse_map must provide exactly {num_classes} integers, got {len(coarse_ids)}')
    max_id = max(coarse_ids)
    min_id = min(coarse_ids)
    if min_id < 0:
        raise ValueError('coarse_map ids must be non-negative')
    raw_names = [x.strip() for x in str(name_text).split(',') if x.strip()]
    if raw_names and len(raw_names) != max_id + 1:
        raise ValueError('coarse_names count must match max coarse id + 1')
    if not raw_names:
        raw_names = [f'coarse_{i}' for i in range(max_id + 1)]
    return coarse_ids, raw_names


def train_one_epoch(model, loader, optimizer, scheduler, ema, device, cfg, epoch):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    fine_meter = AverageMeter()
    coarse_meter = AverageMeter()
    local_meter = AverageMeter()
    pair_meter = AverageMeter()
    accum = cfg['grad_accum_steps']
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f'Epoch {epoch + 1}/{cfg["epochs"]}')
    for step, batch in enumerate(pbar):
        imgs = batch['image'].to(device)
        targets = batch['label'].to(device).long()
        logits, feat_vec, aux = model(imgs)
        loss, loss_dict = model.compute_loss(logits, feat_vec, aux, targets, epoch=epoch)
        (loss / accum).backward()
        if (step + 1) % accum == 0 or (step + 1) == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            ema.update(model)
        batch_acc = (logits.argmax(1) == targets).float().mean().item()
        loss_meter.update(float(loss.detach().item()), imgs.size(0))
        acc_meter.update(batch_acc, imgs.size(0))
        fine_meter.update(loss_dict['fine_loss'], imgs.size(0))
        coarse_meter.update(loss_dict['coarse_loss'], imgs.size(0))
        local_meter.update(loss_dict['local_loss'], imgs.size(0))
        pair_meter.update(loss_dict['pair_loss'], imgs.size(0))
        pbar.set_postfix(loss=f'{loss_meter.avg:.4f}', acc=f'{acc_meter.avg:.3f}',
                         fine=f'{fine_meter.avg:.3f}', coarse=f'{coarse_meter.avg:.3f}',
                         local=f'{local_meter.avg:.3f}', pair=f'{pair_meter.avg:.3f}',
                         lr=f'{scheduler.get_lr()[0]:.2e}')


def save_best_checkpoint(path, epoch, model, ema, best_mAP, cfg, class_counts, checkpoint_selection='val_mAP'):
    payload = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'ema_state_dict': ema.state_dict(),
        'best_mAP': best_mAP,
        'checkpoint_selection': checkpoint_selection,
        'config': cfg,
        'class_counts': class_counts.tolist(),
        'class_names': CLASS_NAMES,
        'experiment': cfg['experiment'],
    }
    torch.save(payload, path)


def train(cfg):
    device = torch.device(f'cuda:{cfg["gpu"]}' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> Training experiment: {cfg['experiment']} on {device}")
    print(f"    Backbone flags: use_sr={cfg['use_sr']}, use_coord_att={cfg['use_coord_att']}")
    raw_train, raw_val, train_set, val_set, preprocessor = build_datasets(cfg, str(device))
    class_counts = raw_train.get_class_counts()
    val_loader = make_val_loader(cfg, val_set)
    split_mode = str(cfg.get('split_mode', 'predefined'))
    use_per_epoch_eval = split_mode != 'full_test'

    model = V13Model(cfg, class_counts.tolist(), pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'    Total params: {total_params:,} | Trainable: {trainable_params:,}')
    print(f'    Class counts : {class_counts}')
    if model.uses_c2f:
        print(f'    Coarse names : {model.coarse_names}')
    if model.uses_pairtrain:
        print(f'    Confusion pairs: {model.pairs}')
    if not use_per_epoch_eval:
        print('    Full-test mode: skipping per-epoch evaluation on test.txt; '
              'the final EMA checkpoint will be tested once after training.')

    best_mAP, best_epoch = None, 0
    best_path = os.path.join(cfg['output_dir'], f"{cfg['experiment']}_best_ema.pth")
    train_loader = make_train_loader(cfg, raw_train, train_set, sampler_mode='balanced')
    ema = EMAModel(model, decay=cfg['ema_decay'])
    optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = WarmupCosineScheduler(optimizer, cfg['warmup_epochs'], cfg['epochs'])

    for epoch in range(cfg['epochs']):
        scheduler.step(epoch)
        train_one_epoch(model, train_loader, optimizer, scheduler, ema, device, cfg, epoch)
        ema.apply_shadow(model)
        if use_per_epoch_eval:
            preds, probs, tgt, aux_stats = evaluate(model, val_loader, device)
            val_metrics = compute_metrics(preds, probs, tgt, cfg['num_classes'])
            print(f"  EMA Val mAP:{val_metrics['mAP'] * 100:.2f}%  CF1:{val_metrics['CF1'] * 100:.2f}%  Acc:{val_metrics['Acc'] * 100:.2f}%")
            if best_mAP is None or val_metrics['mAP'] > best_mAP:
                best_mAP, best_epoch = val_metrics['mAP'], epoch + 1
                save_best_checkpoint(
                    best_path, best_epoch, model, ema, best_mAP, cfg, class_counts,
                    checkpoint_selection='val_mAP',
                )
                print(f"  *** New best EMA mAP: {best_mAP * 100:.2f}% (epoch {best_epoch}) ***")
        elif epoch + 1 == cfg['epochs']:
            best_epoch = epoch + 1
            save_best_checkpoint(
                best_path, best_epoch, model, ema, None, cfg, class_counts,
                checkpoint_selection='last_epoch_ema',
            )
            print(f"  Saved final EMA checkpoint from epoch {best_epoch} for one-shot test evaluation.")
        ema.restore(model)

    if use_per_epoch_eval:
        print(f"\n[{cfg['experiment']}] Best EMA mAP: {best_mAP * 100:.2f}% at epoch {best_epoch}")
    else:
        print(f"\n[{cfg['experiment']}] Final EMA checkpoint epoch: {best_epoch} (one-shot test mode)")
    return best_path, class_counts, val_loader, raw_val, preprocessor


class TTADataset(torch.utils.data.Dataset):
    def __init__(self, base, scale_size=640, crop_size=576, tta_crops=10, preprocessor=None):
        self.base = base
        self.tta_crops = tta_crops
        self.preprocessor = preprocessor
        self.pre = transforms.Resize((scale_size, scale_size))
        self.five = transforms.FiveCrop(crop_size)
        self.post = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        image = sample['image']
        if isinstance(image, torch.Tensor):
            image = transforms.ToPILImage()(image)
        if self.preprocessor:
            image = self.preprocessor(image)
        image = self.pre(image)
        crops = list(self.five(image))
        if self.tta_crops >= 10:
            crops += [transforms.functional.hflip(c) for c in crops]
        return {'image': torch.stack([self.post(c) for c in crops]), 'label': sample['label']}


def _get_eval_split_metadata(cfg):
    split_name = str(cfg.get('_effective_eval_split') or cfg.get('split_mode', 'eval'))
    split_mode = str(cfg.get('split_mode', 'predefined'))
    if split_mode == 'predefined':
        role = 'validation'
        label = f'predefined validation split ({split_name})'
    elif split_mode == 'fixed_val':
        role = 'validation'
        label = f'fixed validation split ({split_name})'
    elif split_mode == 'kfold':
        fold_index = int(cfg.get('cv_fold_index', 0))
        num_folds = int(cfg.get('cv_num_folds', 1))
        role = 'validation'
        label = f'validation fold {fold_index + 1}/{num_folds} ({split_name})'
    elif split_name == 'test':
        role = 'test'
        label = 'test split'
    else:
        role = 'evaluation'
        label = split_name
    return split_name, role, label


def evaluate_active_split(cfg, model_path, class_counts, val_loader, raw_val, preprocessor):
    device = torch.device(f'cuda:{cfg["gpu"]}' if torch.cuda.is_available() else 'cpu')
    model = V13Model(cfg, class_counts.tolist(), pretrained=False).to(device)
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=False)
    eval_split_name, eval_split_role, eval_split_label = _get_eval_split_metadata(cfg)
    checkpoint_epoch = ckpt.get('epoch')
    checkpoint_selection = str(ckpt.get('checkpoint_selection', 'val_mAP'))

    print(f">>> Loaded checkpoint: epoch={checkpoint_epoch}, selection={checkpoint_selection}")
    print(f"\n>>> Evaluating: {cfg['experiment']} on {eval_split_label} (single center crop) ...")
    preds, probs, tgt, aux_stats = evaluate(model, val_loader, device)
    metrics = compute_metrics(preds, probs, tgt, cfg['num_classes'])
    metrics['aux_stats'] = aux_stats

    tta_crops = cfg['tta_crops']
    metrics_tta = None
    if tta_crops > 0:
        print(f">>> Evaluating: {cfg['experiment']} on {eval_split_label} + TTA ({tta_crops}-crop) ...")
        tta_set = TTADataset(raw_val, cfg['scale_size'], cfg['crop_size'], tta_crops, preprocessor)
        tta_bs = max(1, cfg['batch_size'] // max(tta_crops // 5 * 2, 1))
        tta_loader = DataLoader(tta_set, batch_size=tta_bs, shuffle=False,
                                num_workers=cfg['workers'], pin_memory=True)
        model.eval()
        all_logits, all_targets = [], []
        with torch.no_grad():
            for batch in tqdm(tta_loader, desc='TTA'):
                imgs = batch['image'].to(device)
                bsz, ncrops = imgs.shape[0], imgs.shape[1]
                logits, _, _ = model(imgs.view(bsz * ncrops, *imgs.shape[2:]))
                logits = logits.view(bsz, ncrops, -1).mean(1)
                all_logits.append(logits.cpu())
                all_targets.append(batch['label'])
        logits_cat = torch.cat(all_logits)
        tgt_np = torch.cat(all_targets).numpy()
        probs_tta = torch.softmax(logits_cat, 1).numpy()
        preds_tta = logits_cat.argmax(1).numpy()
        metrics_tta = compute_metrics(preds_tta, probs_tta, tgt_np, cfg['num_classes'])

    keys = ['mAP', 'CP', 'CR', 'CF1', 'OP', 'OR', 'OF1', 'Acc']
    print('\n' + '=' * 78)
    print(f"  {cfg['experiment'].upper()} EVALUATION RESULTS")
    print(f"  Eval split : {eval_split_label}")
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
    for c in range(cfg['num_classes']):
        print(f"  {c:>3d} {CLASS_NAMES[c]:<28s} "
              f"{best_metrics['mAP_per_class'][c] * 100:>6.1f}% "
              f"{best_metrics['precision_per_class'][c] * 100:>6.1f}% "
              f"{best_metrics['recall_per_class'][c] * 100:>6.1f}% "
              f"{best_metrics['f1_per_class'][c] * 100:>6.1f}%")
    print('=' * 78)

    def to_jsonable(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, (float, np.floating)):
                out[k] = float(v)
            else:
                out[k] = v
        return out

    results = {
        'method': cfg['experiment'],
        'ema': to_jsonable(metrics),
        'class_names': CLASS_NAMES,
        'coarse_names': parse_coarse_map(cfg['coarse_map'], cfg['coarse_names'], cfg['num_classes'])[1],
        'confusion_pairs': [list(p) for p in parse_confusion_pairs(cfg['confusion_pairs'])],
        'oom_retry_final_batch_size': cfg['batch_size'],
        'oom_retry_final_grad_accum_steps': cfg['grad_accum_steps'],
        'split_mode': cfg.get('split_mode', 'predefined'),
        'fixed_val_ratio': cfg.get('fixed_val_ratio'),
        'effective_eval_split': cfg.get('_effective_eval_split'),
        'eval_split_name': eval_split_name,
        'eval_split_role': eval_split_role,
        'eval_split_label': eval_split_label,
        'checkpoint_epoch': checkpoint_epoch,
        'checkpoint_selection': checkpoint_selection,
        'cv_num_folds': cfg.get('cv_num_folds'),
        'cv_fold_index': cfg.get('cv_fold_index'),
    }
    if metrics_tta is not None:
        results['ema_tta'] = to_jsonable(metrics_tta)
    out_path = os.path.join(cfg['output_dir'], 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    legacy_out_path = os.path.join(cfg['output_dir'], 'test_results.json')
    if legacy_out_path != out_path:
        # Keep the legacy filename for downstream tools that still expect it.
        with open(legacy_out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f'Results saved to {out_path}')
    if legacy_out_path != out_path:
        print(f'Legacy-compatible copy saved to {legacy_out_path}')
    return metrics_tta['mAP'] if metrics_tta is not None else metrics['mAP']


def is_oom_error(exc):
    msg = str(exc).lower()
    return 'out of memory' in msg or 'cuda error: out of memory' in msg or 'cuda out of memory' in msg


def run_experiment_once(cfg):
    os.makedirs(cfg['output_dir'], exist_ok=True)
    seed_everything(cfg['seed'])
    with open(os.path.join(cfg['output_dir'], 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, default=str)
    best_path, class_counts, val_loader, raw_val, preprocessor = train(cfg)
    return evaluate_active_split(cfg, best_path, class_counts, val_loader, raw_val, preprocessor)



def run_with_oom_retry(cfg):
    attempt = 0
    while True:
        attempt += 1
        try:
            print('=' * 78)
            print(f"train_v13_2.py — Experiment: {cfg['experiment'].upper()} | attempt {attempt}")
            print('Plain EfficientNetV2-S + Scheme-B evaluation (no SR, no CoordAtt)')
            print('=' * 78)
            for key in ['batch_size', 'grad_accum_steps', 'lr', 'epochs', 'ema_decay', 'label_smoothing', 'experiment']:
                print(f'  {key}: {cfg[key]}')
            print(f"  use_sr: {cfg['use_sr']}")
            print(f"  use_coord_att: {cfg['use_coord_att']}")
            print(f"  local_topk: {cfg['local_topk']}")
            print(f"  fusion_type: {cfg['fusion_type']}")
            if cfg['fusion_type'] == 'weak_gated':
                print(f"  weak_gate_alpha_max: {cfg['weak_gate_alpha_max']}")
                print(f"  weak_gate_init: {cfg['weak_gate_init']}")
            print(f"  split_mode: {cfg['split_mode']}")
            if cfg['split_mode'] == 'predefined':
                print('  predefined splits: train.txt / val.txt / test.txt')
            elif cfg['split_mode'] == 'fixed_val':
                print(f"  fixed_val_ratio: {cfg['fixed_val_ratio']}")
            elif cfg['split_mode'] == 'kfold':
                print(f"  cv_num_folds: {cfg['cv_num_folds']}")
                print(f"  cv_fold_index: {cfg['cv_fold_index']}")
            print(f"  use_c2f: {cfg['use_c2f']}")
            if cfg.get('use_c2f', False):
                print(f"  coarse_loss_weight: {cfg['coarse_loss_weight']}")
            print('=' * 78)
            return run_experiment_once(cfg)
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            if not torch.cuda.is_available():
                raise
            prev_bs = int(cfg['batch_size'])
            prev_acc = int(cfg['grad_accum_steps'])
            if prev_bs <= 1:
                raise RuntimeError('CUDA OOM persisted even with batch_size=1; aborting.') from exc
            new_bs = max(1, prev_bs // 2)
            new_acc = max(1, prev_acc * 2)
            print('\n' + '!' * 78)
            print(f'CUDA OOM detected. Retrying from scratch with batch_size {prev_bs} -> {new_bs}, '
                  f'grad_accum_steps {prev_acc} -> {new_acc}')
            print('!' * 78 + '\n')
            cfg['batch_size'] = new_bs
            cfg['grad_accum_steps'] = new_acc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()



def parse_args():
    parser = argparse.ArgumentParser(description='v13.2 conservative local-fusion otoscope classification experiments')
    parser.add_argument('--experiment', type=str, default=DEFAULT_CFG['experiment'], choices=EXPERIMENTS)
    parser.add_argument('--data_root', type=str, default=DEFAULT_CFG['data_root'])
    parser.add_argument('--output_dir', type=str, default=DEFAULT_CFG['output_dir'])
    parser.add_argument('--epochs', type=int, default=DEFAULT_CFG['epochs'])
    parser.add_argument('--batch_size', type=int, default=DEFAULT_CFG['batch_size'])
    parser.add_argument('--grad_accum_steps', type=int, default=DEFAULT_CFG['grad_accum_steps'])
    parser.add_argument('--lr', type=float, default=DEFAULT_CFG['lr'])
    parser.add_argument('--weight_decay', type=float, default=DEFAULT_CFG['weight_decay'])
    parser.add_argument('--warmup_epochs', type=int, default=DEFAULT_CFG['warmup_epochs'])
    parser.add_argument('--ema_decay', type=float, default=DEFAULT_CFG['ema_decay'])
    parser.add_argument('--tta_crops', type=int, default=DEFAULT_CFG['tta_crops'])
    parser.add_argument('--label_smoothing', type=float, default=DEFAULT_CFG['label_smoothing'])
    parser.add_argument('--workers', type=int, default=DEFAULT_CFG['workers'])
    parser.add_argument('--gpu', type=int, default=DEFAULT_CFG['gpu'])
    parser.add_argument('--scale_size', type=int, default=DEFAULT_CFG['scale_size'])
    parser.add_argument('--crop_size', type=int, default=DEFAULT_CFG['crop_size'])
    parser.add_argument('--seed', type=int, default=DEFAULT_CFG['seed'])
    parser.add_argument('--num_classes', type=int, default=DEFAULT_CFG['num_classes'])
    parser.add_argument('--use_sr', type=lambda x: x.lower() != 'false', default=DEFAULT_CFG['use_sr'])
    parser.add_argument('--sr_scale', type=int, default=2, choices=[2, 4])
    parser.add_argument('--sr_backend', type=str, default='auto')
    parser.add_argument('--sr_model_path', type=str, default='')
    parser.add_argument('--sr_opencv_algo', type=str, default='espcn')
    parser.add_argument('--sr_cache_dir', type=str, default='./sr_weights')
    parser.add_argument('--use_coord_att', type=lambda x: x.lower() != 'false', default=DEFAULT_CFG['use_coord_att'])

    parser.add_argument('--coarse_map', type=str, default=DEFAULT_CFG['coarse_map'])
    parser.add_argument('--coarse_names', type=str, default=DEFAULT_CFG['coarse_names'])
    parser.add_argument('--coarse_loss_weight', type=float, default=DEFAULT_CFG['coarse_loss_weight'])
    parser.add_argument('--split_mode', type=str, default=DEFAULT_CFG['split_mode'], choices=['predefined', 'fixed_val', 'kfold', 'full_test'])
    parser.add_argument('--fixed_val_ratio', type=float, default=DEFAULT_CFG['fixed_val_ratio'])
    parser.add_argument('--cv_num_folds', type=int, default=DEFAULT_CFG['cv_num_folds'])
    parser.add_argument('--cv_fold_index', type=int, default=DEFAULT_CFG['cv_fold_index'])
    parser.add_argument('--confusion_pairs', type=str, default=DEFAULT_CFG['confusion_pairs'])

    parser.add_argument('--local_topk', type=int, default=DEFAULT_CFG['local_topk'])
    parser.add_argument('--local_loss_weight', type=float, default=DEFAULT_CFG['local_loss_weight'])
    parser.add_argument('--local_dropout', type=float, default=DEFAULT_CFG['local_dropout'])
    parser.add_argument('--local_hidden_dim', type=int, default=DEFAULT_CFG['local_hidden_dim'])

    parser.add_argument('--fusion_type', type=str, default=DEFAULT_CFG['fusion_type'], choices=['concat', 'weak_gated'])
    parser.add_argument('--weak_gate_alpha_max', type=float, default=DEFAULT_CFG['weak_gate_alpha_max'])
    parser.add_argument('--weak_gate_init', type=float, default=DEFAULT_CFG['weak_gate_init'])
    parser.add_argument('--weak_gate_hidden_dim', type=int, default=DEFAULT_CFG['weak_gate_hidden_dim'])
    parser.add_argument('--attn_pool_temperature', type=float, default=DEFAULT_CFG['attn_pool_temperature'])
    return parser.parse_args()


def main():

    args = parse_args()
    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg.update(EXPERIMENT_PRESETS.get(args.experiment, {}))
    cfg.update(vars(args))
    cfg.update(EXPERIMENT_PRESETS.get(cfg['experiment'], {}))
    cfg.update({k: v for k, v in vars(args).items() if v is not None})
    run_with_oom_retry(cfg)


if __name__ == '__main__':
    main()

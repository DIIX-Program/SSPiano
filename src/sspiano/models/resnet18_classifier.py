"""ResNet18 supplementary logo crop classifier (Task 08).

Note: Classifies pre-cropped Ground Truth logo regions; NOT an object detector.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import models, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ResNet18Config:
    """Configurable hyperparameters for ResNet18 training & evaluation."""

    num_classes: int = 6
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 8
    random_seed: int = 42


def set_deterministic_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LetterboxResize:
    """Resize PIL image preserving aspect ratio and pad to square ``(size, size)``."""

    def __init__(self, size: int = 224, fill: Tuple[int, int, int] = (114, 114, 114)) -> None:
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {img.size}")
        scale = self.size / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
        pad_w = self.size - nw
        pad_h = self.size - nh
        left = pad_w // 2
        top = pad_h // 2
        right = pad_w - left
        bottom = pad_h - top
        return ImageOps.expand(resized, border=(left, top, right, bottom), fill=self.fill)


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform). Horizontal flip is intentionally omitted."""
    train_tf = transforms.Compose(
        [
            LetterboxResize(image_size),
            transforms.RandomRotation(degrees=8, fill=(114, 114, 114)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            LetterboxResize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class LogoCropDataset(Dataset):
    """PyTorch Dataset for cropped logo images."""

    def __init__(self, records: List[Dict[str, object]], transform: transforms.Compose) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(str(rec["crop_path"])) as im:
            rgb = im.convert("RGB")
        tensor = self.transform(rgb)
        return tensor, int(rec["class_id"])


def build_resnet18(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Build torchvision ResNet18 with a 6-class linear classification head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def measure_model_inference_ms(
    model: nn.Module,
    tensors: List[torch.Tensor],
    device: torch.device,
    warmup: int = 5,
) -> float:
    """Measure model-only inference latency (ms per crop) excluding I/O and preprocessing."""
    if not tensors:
        return 0.0
    model_eval = model.to(device).eval()
    sample = tensors[0].unsqueeze(0).to(device)
    for _ in range(warmup):
        _ = model_eval(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for t in tensors:
        _ = model_eval(t.unsqueeze(0).to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / float(len(tensors))

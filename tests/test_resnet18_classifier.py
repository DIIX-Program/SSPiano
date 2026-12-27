"""Unit tests for Task 08 ResNet18 classifier and classification metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.evaluation.classification_metrics import compute_classification_metrics
from sspiano.models.resnet18_classifier import (
    LetterboxResize,
    build_resnet18,
    build_transforms,
)


def test_letterbox_and_no_horizontal_flip() -> None:
    img = Image.new("RGB", (200, 50), color=(255, 0, 0))
    lb = LetterboxResize(224)
    out = lb(img)
    assert out.size == (224, 224)

    train_tf, eval_tf = build_transforms(224)
    assert not any(isinstance(t, transforms.RandomHorizontalFlip) for t in train_tf.transforms)
    assert eval_tf(img).shape == (3, 224, 224)


def test_resnet18_output_shape_and_metrics() -> None:
    model = build_resnet18(num_classes=6, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 6)

    brands = ["Yamaha", "Roland", "Kawai", "Casio", "Bosendorfer", "Fazioli"]
    pb, cm, summary = compute_classification_metrics([0, 1, 2], [0, 1, 0], brands)
    assert abs(summary["accuracy"] - 0.6667) < 1e-3
    assert cm.shape == (6, 6)
    assert len(pb) == 6

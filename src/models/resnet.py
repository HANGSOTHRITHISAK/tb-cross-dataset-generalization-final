"""ResNet-18 with the comparison's three-class head."""

from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.data.manifest import file_sha256


def build_resnet18(*, device="cpu", pretrained=True, allow_download=False):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    # Training starts from the checked ImageNet weights. Loading a trained checkpoint builds the
    # architecture without downloading them.
    if weights:
        cache = (
            Path(torch.hub.get_dir())
            / "checkpoints"
            / Path(urlparse(weights.url).path).name
        )
        if not cache.is_file() and not allow_download:
            raise FileNotFoundError(
                "ResNet-18 ImageNet weights are missing; explicitly allow download"
            )
        if cache.is_file() and not file_sha256(cache).startswith("f37072fd"):
            raise ValueError("Cached ResNet-18 weights failed the published hash check")
    model = resnet18(weights=weights)
    # Keep the feature extractor and learn one output per project class.
    model.fc = nn.Linear(model.fc.in_features, 3)
    return model.to(device)

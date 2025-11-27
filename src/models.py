from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_resnet18(num_classes: int = 10) -> nn.Module:
    """
    Create a ResNet-18 tweaked for CIFAR-10 resolution.

    Args:
        num_classes: Output classes.

    Returns:
        Torch model.
    """
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def get_model(name: str = "resnet18", num_classes: int = 10) -> nn.Module:
    """
    Build a model by name.

    Args:
        name: Model name (only resnet18 supported for now).
        num_classes: Output classes.

    Raises:
        ValueError: If unsupported model requested.
    """
    name = name.lower()
    if name == "resnet18":
        return build_resnet18(num_classes)
    raise ValueError(f"Unsupported model: {name}")


def load_model(path: str, device: torch.device, name: str = "resnet18", num_classes: int = 10) -> nn.Module:
    """Load a saved state dict into a fresh model instance."""
    model = get_model(name=name, num_classes=num_classes)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

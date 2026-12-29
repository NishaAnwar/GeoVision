"""Model construction and checkpoint loading."""
import torch
from torch import nn
from torchvision import models

ARCHS = ("resnet18", "mobilenet_v2")


def build_model(arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model


def head(model: nn.Module, arch: str) -> nn.Module:
    return model.fc if arch == "resnet18" else model.classifier


def target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last convolutional block, used by Grad-CAM."""
    return model.layer4[-1] if arch == "resnet18" else model.features[-1]


def load_checkpoint(path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt

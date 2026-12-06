import timm
import torch.nn as nn
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def get_model_input_size(name: str) -> int:
    """Get the expected input size for a model"""
    if "dinov2" in name:
        return 518
    elif "vit" in name and "patch16" in name:
        return 224
    elif "vit" in name and "patch14" in name and "dinov2" not in name:
        return 224
    elif "efficientnet" in name:
        return 224
    elif "resnet" in name:
        return 224
    else:
        # Default fallback
        return 224

def get_model_normalization(name: str):
    """(mean, std) the pretrained weights were trained with; ImageNet statistics for the custom CNN.

    Most timm weights use ImageNet statistics, but not all: the default ViT-S/16 weights
    (augreg_in21k_ft_in1k) expect mean = std = 0.5.
    """
    if name != "custom_baseline":
        cfg = timm.models.get_pretrained_cfg(name)  # the weights timm.create_model(name, pretrained=True) loads
        if cfg is not None and cfg.mean and cfg.std:
            return tuple(cfg.mean), tuple(cfg.std)
    return tuple(IMAGENET_DEFAULT_MEAN), tuple(IMAGENET_DEFAULT_STD)


def make_timm_model(name: str, num_classes: int = 1, pretrained: bool = True) -> nn.Module:
    # Works for ResNet, EfficientNet, ViT, and DINOv2 variants available in timm
    # e.g., "resnet50", "efficientnet_b0", "vit_small_patch16_224", "vit_base_patch14_dinov2"
    # Use appropriate global pooling: empty for CNNs, 'token' for ViTs to get CLS token
    global_pool_setting = "token" if ("vit" in name or "dinov2" in name) else ""
    m = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool=global_pool_setting)
    in_ch = m.num_features
    head = nn.Linear(in_ch, num_classes)

    # Vision transformers (including DINOv2) output flattened features, CNNs need pooling
    if "vit" in name or "dinov2" in name:
        # ViT models already output flattened features
        model = nn.Sequential(m, head)
    else:
        # CNN models need pooling and flattening
        model = nn.Sequential(m, nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)

    return model
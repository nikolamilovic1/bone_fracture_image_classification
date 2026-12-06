import timm
import torch.nn as nn
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

INPUT_SIZE = 224


def get_model_input_size(name: str) -> int:
    """Input size, the same for every model.

    90% of the dataset's images are 224x224 augmentation copies, so a larger input (DINOv2's
    native 518 px) would mostly upsample them: about 5x the compute for no new pixels.
    """
    return INPUT_SIZE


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
    is_vit = "vit" in name or "dinov2" in name
    global_pool_setting = "token" if is_vit else ""
    # ViTs are built for the input size used here; timm resizes the pretrained position embeddings to match
    extra = {"img_size": get_model_input_size(name)} if is_vit else {}
    m = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool=global_pool_setting, **extra)
    in_ch = m.num_features
    head = nn.Linear(in_ch, num_classes)

    # Vision transformers (including DINOv2) output flattened features, CNNs need pooling
    if is_vit:
        # ViT models already output flattened features
        model = nn.Sequential(m, head)
    else:
        # CNN models need pooling and flattening
        model = nn.Sequential(m, nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)

    return model

"""Grad-CAM heatmaps for the CNN and Vision Transformer classifiers."""
import cv2
import numpy as np
import torch.nn as nn
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget


def is_vit(model_name: str) -> bool:
    name = model_name.lower()
    return "vit" in name or "dinov2" in name


def _backbone(model):
    # timm models are wrapped as nn.Sequential(backbone, ..., head) in src/models/timm_backbones.py
    return model[0] if isinstance(model, nn.Sequential) else model


def find_target_layers(model, model_name: str, vit_blocks: int = 4):
    """Layers to attach Grad-CAM to. For transformers, the input norm of each of the last few blocks:
    patch tokens after the final block get no gradient (the head reads only the CLS token), and
    averaging several blocks evens out the few high-norm tokens that dominate a single layer."""
    backbone, name = _backbone(model), model_name.lower()
    if is_vit(name):
        return [block.norm1 for block in backbone.blocks[-vit_blocks:]]
    if "resnet" in name:
        return [backbone.layer4[-1]]
    if "efficientnet" in name:
        return [backbone.bn2]
    convs = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not convs:
        raise ValueError(f"No convolutional layer for Grad-CAM in {model_name}")
    return [convs[-1]]


def vit_reshape_transform(model):
    """Turn ViT tokens (B, prefix + H*W, C) into a CNN-like map (B, C, H, W), dropping CLS/register tokens."""
    prefix = getattr(_backbone(model), "num_prefix_tokens", 1)

    def reshape(tensor):
        patches = tensor[:, prefix:, :]
        side = int(round(patches.shape[1] ** 0.5))
        return patches.reshape(tensor.shape[0], side, side, tensor.shape[2]).permute(0, 3, 1, 2)

    return reshape


def gradcam_overlay(model, input_tensor, rgb_image, model_name, target_class=1, use_pp=None, aug_smooth=False):
    """Grad-CAM for one image.

    target_class=1 explains a fracture prediction, 0 a normal one. CNNs use Grad-CAM++ by default and
    transformers plain Grad-CAM, which is less noisy on token maps. aug_smooth averages the map over
    flipped and rescaled copies of the input (about 6x slower, cleaner).
    Returns the heatmap blended over rgb_image (uint8, HxWx3) and the raw heatmap in [0, 1].
    """
    vit = is_vit(model_name)
    cam_cls = GradCAMPlusPlus if (not vit if use_pp is None else use_pp) else GradCAM
    reshape = vit_reshape_transform(model) if vit else None
    with cam_cls(model=model, target_layers=find_target_layers(model, model_name), reshape_transform=reshape) as cam:
        targets = [BinaryClassifierOutputTarget(target_class)]
        heatmap = cam(input_tensor=input_tensor, targets=targets, aug_smooth=aug_smooth)[0]
    height, width = rgb_image.shape[:2]
    heatmap = cv2.resize(heatmap, (width, height))
    overlay = show_cam_on_image(rgb_image.astype(np.float32) / 255.0, heatmap, use_rgb=True)
    return overlay, heatmap

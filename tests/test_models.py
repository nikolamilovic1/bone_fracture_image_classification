import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.explain.heatmaps import gradcam_overlay
from src.models.factory import make_model

# (model name, input size). Every model is trained at 224 px; DINOv2 resizes its position embeddings to it.
MODELS = [
    ("custom_baseline", 64),
    ("resnet50", 64),
    ("efficientnet_b0", 64),
    ("vit_small_patch16_224", 224),
    ("vit_base_patch14_dinov2", 224),
]


@pytest.mark.parametrize("name, size", MODELS)
def test_forward_and_gradcam(name, size):
    torch.manual_seed(0)
    model = make_model(OmegaConf.create({"model": {"name": name, "pretrained": False}})).eval()
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        assert model(x).numel() == 1  # one fracture logit per image

    rgb = np.random.default_rng(0).integers(0, 255, (size + 10, size + 20, 3), dtype=np.uint8)
    overlay, heatmap = gradcam_overlay(model, x, rgb, name)
    assert overlay.shape == rgb.shape
    assert overlay.dtype == np.uint8
    assert heatmap.shape == rgb.shape[:2]
    assert np.isfinite(heatmap).all()

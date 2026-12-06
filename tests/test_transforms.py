import numpy as np
import pytest
import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from src.data.transforms import model_transforms
from src.models.timm_backbones import get_model_normalization


@pytest.mark.parametrize("name, mean", [
    ("vit_small_patch16_224", (0.5, 0.5, 0.5)),  # the default augreg weights use mean = std = 0.5
    ("resnet50", IMAGENET_DEFAULT_MEAN),
    ("efficientnet_b0", IMAGENET_DEFAULT_MEAN),
    ("vit_base_patch14_dinov2", IMAGENET_DEFAULT_MEAN),
    ("custom_baseline", IMAGENET_DEFAULT_MEAN),  # trained from scratch
])
def test_each_model_gets_the_normalization_of_its_pretrained_weights(name, mean):
    assert get_model_normalization(name)[0] == pytest.approx(mean)


def test_the_eval_transform_applies_the_model_normalization():
    white = np.full((300, 200, 3), 255, dtype=np.uint8)
    x = model_transforms("vit_small_patch16_224")[1](image=white)["image"]
    assert tuple(x.shape) == (3, 224, 224)
    assert torch.allclose(x, torch.ones_like(x))  # (1 - 0.5) / 0.5
    x = model_transforms("resnet50")[1](image=white)["image"]
    expected = (1 - torch.tensor(IMAGENET_DEFAULT_MEAN)) / torch.tensor(IMAGENET_DEFAULT_STD)
    assert torch.allclose(x[:, 0, 0], expected.float(), atol=1e-5)


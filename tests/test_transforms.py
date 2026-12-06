import numpy as np
import pytest
import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from src.data.transforms import build_transforms, model_transforms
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


def test_downscaling_large_images_does_not_alias():
    # One-pixel stripes average to mid-gray. Bilinear downscaling from 2000 px leaves moire (std about 0.29).
    stripes = ((np.arange(2000) % 2) * 255).astype(np.uint8)[None, :, None].repeat(2000, 0).repeat(3, 2)
    for transform in build_transforms(224, mean=(0, 0, 0), std=(1, 1, 1)):
        transform.set_random_seed(0)
        x = transform(image=stripes)["image"]
        center = x[:, 40:-40, 40:-40]  # away from any black border a random affine adds
        assert float(center.mean()) == pytest.approx(0.5, abs=0.02)
        assert float(center.std()) < 0.1

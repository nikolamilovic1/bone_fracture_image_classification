import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # no version check over the network on import

import albumentations as A
import cv2
from albumentations.pytorch.transforms import ToTensorV2
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from ..models.timm_backbones import get_model_input_size, get_model_normalization


def build_transforms(size=224, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD):
    """Light augmentation for training; plain resize and normalization for evaluation.

    Resizing uses pixel-area interpolation: some originals are over 5,000 px, and bilinear
    downscaling to 224 px would alias their fine detail, fracture lines included.
    """
    def resize():
        return A.Resize(size, size, interpolation=cv2.INTER_AREA)

    def normalize():
        return A.Normalize(mean=mean, std=std)

    t_train = A.Compose([
        resize(),
        A.HorizontalFlip(p=0.5),
        A.Affine(
            translate_percent=(-0.02, 0.02),
            scale=(0.9, 1.1),
            rotate=(-12, 12),
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.3),
        normalize(),
        ToTensorV2(),
    ])
    t_val = A.Compose([resize(), normalize(), ToTensorV2()])
    return t_train, t_val


def model_transforms(model_name):
    """(train, eval) transforms with the input size and normalization the model expects."""
    return build_transforms(get_model_input_size(model_name), *get_model_normalization(model_name))

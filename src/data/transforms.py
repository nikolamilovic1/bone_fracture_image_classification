import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # no version check over the network on import

import albumentations as A
import cv2
from albumentations.pytorch.transforms import ToTensorV2


def build_transforms(size=224):
    """Light augmentation for training; plain resize and ImageNet normalization for evaluation."""
    t_train = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.Affine(
            translate_percent=(-0.02, 0.02),
            scale=(0.9, 1.1),
            rotate=(-12, 12),
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.3),
        A.Normalize(),
        ToTensorV2(),
    ])
    t_val = A.Compose([A.Resize(size, size), A.Normalize(), ToTensorV2()])
    return t_train, t_val

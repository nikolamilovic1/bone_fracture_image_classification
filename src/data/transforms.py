import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

def build_transforms(size=224):
    t_train = A.Compose([
        A.Resize(size,size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(0.02,0.1,12,p=0.5,border_mode=0),
        A.RandomBrightnessContrast(0.05,0.05,p=0.3),
        A.Normalize(),
        ToTensorV2()
    ])
    t_val = A.Compose([A.Resize(size,size), A.Normalize(), ToTensorV2()])
    return t_train, t_val
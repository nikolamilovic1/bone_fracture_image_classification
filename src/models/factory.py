from .custom_cnn import BaselineCNN
from .timm_backbones import make_timm_model, get_model_input_size

def make_model(cfg):
    num_classes = 1  # binary baseline
    name = cfg.model.name
    family = "custom" if name == "custom_baseline" else ("vit" if "vit" in name else "cnn")
    if family == "custom":
        return BaselineCNN(num_classes=num_classes, width=getattr(cfg.model, "width", 32))
    else:
        return make_timm_model(name=name, num_classes=num_classes, pretrained=cfg.model.pretrained)

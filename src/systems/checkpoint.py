"""Find trained checkpoints and load them with the architecture they were trained with."""
import logging
import re
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ..models.factory import make_model
from .module import ClassifierModule

log = logging.getLogger(__name__)

# val_auroc_xray (per X-ray, the default since the group-aware split) or val_auroc (per image, older runs)
_VAL_AUROC = re.compile(r"val_auroc(_xray)?=(\d+(?:\.\d+)?)")


def checkpoint_score(path):
    """Validation AUROC written into the file name by scripts/train.py, or None."""
    match = _VAL_AUROC.search(Path(path).name)
    return float(match.group(2)) if match else None


def find_best_checkpoint(checkpoint_dir="checkpoints") -> Path:
    """The checkpoint with the highest validation AUROC, sub-folders included. Falls back to the newest file.

    Scores per X-ray (val_auroc_xray) rank above scores per image (val_auroc), which come from older
    runs on the leaky published split, such as checkpoints/legacy/, and aren't comparable.
    File names round the score to three decimals, so ties happen. They go to the smallest file
    (the model with the fewest parameters), with a warning that lists the tied files.
    """
    paths = sorted(Path(checkpoint_dir).rglob("*.ckpt"))
    if not paths:
        raise FileNotFoundError(f"No checkpoints in {checkpoint_dir}. Train a model first: python scripts/train.py")
    matches = [(_VAL_AUROC.search(path.name), path) for path in paths]
    scored = [((match.group(1) is not None, float(match.group(2))), path) for match, path in matches if match]
    if scored:
        top = max(rank for rank, _ in scored)
        tied = [path for rank, path in scored if rank == top]
        best = min(tied, key=lambda path: path.stat().st_size)
        if len(tied) > 1:
            log.warning("%d checkpoints share the best validation AUROC (%.3f): %s. Using the smallest, %s. "
                        "Pass a checkpoint explicitly to use another.", len(tied), top[1],
                        ", ".join(path.name for path in tied), best.name)
        return best
    newest = max(paths, key=lambda path: path.stat().st_mtime)
    log.warning("No val_auroc in checkpoint file names; using the newest one: %s", newest)
    return newest


def load_classifier(path, fallback_model_name=None, map_location="cpu"):
    """Rebuild the model a checkpoint was trained with and load its weights.

    Checkpoints from scripts/train.py store their config. Older ones don't, so for those
    the model name has to be given. Returns the ClassifierModule in eval mode and the model config.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    saved_cfg = (ckpt.get("hyper_parameters") or {}).get("cfg") or {}
    model_cfg = dict(saved_cfg.get("model") or {})
    if not model_cfg:
        if not fallback_model_name:
            raise ValueError(f"{path} does not record its model; pass the model name, e.g. resnet50")
        log.warning("%s does not record its model; assuming %s", path, fallback_model_name)
        model_cfg = {"name": fallback_model_name}
    model_cfg["pretrained"] = False  # the weights come from the checkpoint
    cfg = OmegaConf.create({"model": model_cfg, "loss": {"name": "bce_with_logits"}})
    module = ClassifierModule(make_model(cfg), cfg)
    module.load_state_dict(ckpt["state_dict"])
    return module.eval(), cfg.model

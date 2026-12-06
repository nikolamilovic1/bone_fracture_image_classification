"""Evaluate a trained checkpoint on the test split.

    python scripts/evaluate.py                                     # best checkpoint in checkpoints/
    python scripts/evaluate.py checkpoint_path=checkpoints/x.ckpt
    python scripts/evaluate.py checkpoint_path=old.ckpt model=vit_s16   # old checkpoints without a stored config
    python scripts/evaluate.py log_to_wandb=false
    python scripts/evaluate.py data.split_manifest=data/split_groups.csv   # the group-aware test split

Writes the metrics and one prediction per test image to evaluation_results/ (set eval_output_dir to change it).
"""
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `src` importable without installing

import hydra
import lightning as L
import pandas as pd
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, open_dict
from torch.utils.data import Subset

from src.data.datamodule import XrayDataModule
from src.systems.checkpoint import find_best_checkpoint, load_classifier

log = logging.getLogger(__name__)

KEY_METRICS = ["loss", "accuracy", "precision", "recall", "specificity", "f1", "auroc", "auprc", "mcc"]


def make_test_logger(cfg, checkpoint_path, enabled=True):
    """A separate W&B run for the test evaluation, or None."""
    if not enabled:
        return None
    if not (cfg.logger.get("wandb", False) and os.getenv("WANDB_API_KEY")):
        log.info("W&B logging is off (no WANDB_API_KEY); results are saved locally only")
        return None
    from lightning.pytorch.loggers import WandbLogger

    name = Path(checkpoint_path).stem
    logger = WandbLogger(
        project=cfg.logger.project,
        name=f"{cfg.logger.run_name}_test_eval_{name}",
        tags=["test_evaluation", "final_metrics"],
        notes=f"Test set evaluation of checkpoint: {name}",
    )
    logger.experiment.config.update({
        "evaluation_checkpoint": str(checkpoint_path),
        "evaluation_type": "test_set",
        "original_run_name": cfg.logger.run_name,
    })
    return logger


def dataset_items(dataset):
    """(path, label) per image in loader order, or None for datasets without files (fake data)."""
    if isinstance(dataset, Subset):
        items = dataset_items(dataset.dataset)
        return None if items is None else [items[i] for i in dataset.indices]
    return getattr(dataset, "items", None)


def save_results(results: dict, output_dir="evaluation_results", predictions=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame([results]).to_csv(out / "test_metrics.csv", index=False)
    if predictions is not None:
        predictions.to_csv(out / "test_predictions.csv", index=False)
    log.info("Results saved to %s", out)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    torch.set_float32_matmul_precision("medium")
    L.seed_everything(cfg.seed, workers=True)

    if cfg.get("checkpoint_path"):
        checkpoint_path = Path(to_absolute_path(cfg.checkpoint_path))
    else:
        checkpoint_path = find_best_checkpoint(to_absolute_path("checkpoints"))
    module, model_cfg = load_classifier(checkpoint_path, fallback_model_name=cfg.model.name)
    log.info("Loaded %s (%s)", checkpoint_path, model_cfg.name)

    # Evaluate with the checkpoint's model config, so test images get that model's input size
    with open_dict(cfg):
        cfg.model = model_cfg
    dm = XrayDataModule(cfg)
    dm.setup("test")
    if dm.test is None:
        log.error("No test split found in %s", cfg.data.data_dir)
        return
    log.info("Test set: %d images", len(dm.test))

    test_logger = make_test_logger(cfg, checkpoint_path, cfg.get("log_to_wandb", True))
    trainer = L.Trainer(devices=1, accelerator="auto", logger=test_logger or False, enable_model_summary=False)
    results = trainer.test(module, dm.test_dataloader(), verbose=False)[0]

    for name in KEY_METRICS:
        if f"test/{name}" in results:
            log.info("%-12s %.4f", name, results[f"test/{name}"])

    # One probability per image, for confidence intervals and figures. Paths are relative to the
    # dataset root, so predictions made on Kaggle match a local copy of the dataset.
    predictions = None
    items = dataset_items(dm.test)
    if items is not None:
        probs = torch.cat(trainer.predict(module, dm.test_dataloader())).cpu().numpy()
        root = Path(to_absolute_path(cfg.data.data_dir))
        predictions = pd.DataFrame({
            "path": [Path(os.path.relpath(path, root)).as_posix() for path, _ in items],
            "label": [label for _, label in items],
            "prob": probs,
        })
    results.update({
        "model": model_cfg.name,
        "checkpoint": checkpoint_path.name,
        "split_manifest": cfg.data.get("split_manifest"),
        "test_images": len(dm.test),
    })
    save_results(results, cfg.get("eval_output_dir") or "evaluation_results", predictions)

    if test_logger:
        summary = {
            f"final_{k}": results[f"test/{k}"]
            for k in ("auroc", "accuracy", "f1", "precision", "recall")
            if f"test/{k}" in results
        }
        test_logger.experiment.summary.update({
            "test_set_size": len(dm.test),
            "model_checkpoint": checkpoint_path.name,
            **summary,
        })
        log.info("Results logged to W&B: %s", test_logger.experiment.url)


if __name__ == "__main__":
    main()

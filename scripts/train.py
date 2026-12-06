"""Train a fracture classifier.

    python scripts/train.py                                  # ResNet50 with the default config
    python scripts/train.py model=vit_s16 train.max_epochs=50
    python scripts/train.py data.use_fake=true train.max_epochs=1   # smoke test, no dataset needed
"""
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `src` importable without installing

import hydra
import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from omegaconf import DictConfig

from src.data.datamodule import XrayDataModule
from src.models.factory import make_model
from src.systems.module import ClassifierModule

log = logging.getLogger(__name__)


def use_wandb(cfg) -> bool:
    return bool(cfg.logger.get("wandb", False) and os.getenv("WANDB_API_KEY"))


def make_logger(cfg):
    from lightning.pytorch.loggers import CSVLogger, WandbLogger

    if use_wandb(cfg):
        return WandbLogger(project=cfg.logger.project, name=cfg.logger.run_name)
    return CSVLogger("logs", name="run")


class WandbCheckpointUploader(Callback):
    """Uploads the best checkpoint to W&B whenever it changes."""

    def __init__(self):
        super().__init__()
        self.uploaded = None

    def _upload(self, trainer):
        best = getattr(trainer.checkpoint_callback, "best_model_path", "")
        if not best or best == self.uploaded:
            return
        try:
            trainer.logger.experiment.save(best, base_path=os.getcwd())
            self.uploaded = best
            log.info("Uploaded %s to W&B", os.path.basename(best))
        except Exception as exc:  # a failed upload shouldn't stop training
            log.warning("Could not upload checkpoint to W&B: %s", exc)

    def on_validation_epoch_end(self, trainer, pl_module):
        self._upload(trainer)

    def on_train_end(self, trainer, pl_module):
        self._upload(trainer)


def monitor_mode(metric: str) -> str:
    """'min' when lower is better (a loss), else 'max' (val/auroc, val/f1, ...)."""
    return "min" if "loss" in metric else "max"


def train(cfg: DictConfig) -> L.Trainer:
    torch.set_float32_matmul_precision("medium")
    L.seed_everything(cfg.seed, workers=True)

    monitor = cfg.train.early_stop_metric  # val/auroc_xray by default: AUROC over X-rays, not images
    mode = monitor_mode(monitor)
    callbacks = [
        ModelCheckpoint(
            dirpath=cfg.train.get("checkpoint_dir", "checkpoints"),
            # e.g. resnet50-epoch=07-val_auroc_xray=0.952.ckpt. The metric name contains "/", which would
            # create sub-folders if Lightning inserted it, hence auto_insert_metric_name=False.
            filename=f"{cfg.model.name}-epoch={{epoch:02d}}-{monitor.replace('/', '_')}={{{monitor}:.3f}}",
            auto_insert_metric_name=False,
            monitor=monitor,
            mode=mode,
            save_top_k=1,
        ),
    ]
    patience = cfg.train.get("early_stop_patience")
    if patience is not None:  # off by default: the one-cycle schedule should run to its end
        callbacks.append(EarlyStopping(monitor=monitor, mode=mode, patience=patience))
    if use_wandb(cfg):
        callbacks.append(WandbCheckpointUploader())

    trainer = L.Trainer(
        max_epochs=cfg.train.max_epochs,
        precision="16-mixed" if cfg.train.amp and torch.cuda.is_available() else "32-true",
        logger=make_logger(cfg),
        callbacks=callbacks,
        log_every_n_steps=10,
    )
    trainer.fit(ClassifierModule(make_model(cfg), cfg), XrayDataModule(cfg))
    log.info("Best checkpoint: %s", trainer.checkpoint_callback.best_model_path)
    return trainer


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    train(cfg)


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
import torchmetrics as tm
from omegaconf import OmegaConf
from torchmetrics.functional.classification import binary_auroc
from typing import Dict, Any

# --------------------------- Helpers ---------------------------

def xray_auroc(probs: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """AUROC over X-rays rather than images: an X-ray's score is the mean probability over its images.

    Most images are augmented copies of a few X-rays, so the image-level AUROC is decided by
    the handful of X-rays with hundreds of copies; here every X-ray counts once.
    """
    _, inverse = torch.unique(groups, return_inverse=True)
    n = int(inverse.max()) + 1
    counts = torch.zeros(n, device=probs.device).index_add_(0, inverse, torch.ones_like(probs, dtype=torch.float))
    mean_prob = torch.zeros(n, device=probs.device).index_add_(0, inverse, probs.float()) / counts
    mean_label = torch.zeros(n, device=probs.device).index_add_(0, inverse, labels.float()) / counts
    if not torch.all((mean_label == 0) | (mean_label == 1)):
        raise ValueError("an X-ray (group) has images with both labels")
    return binary_auroc(mean_prob, mean_label.long())


def to_plain_dict(cfg) -> dict:
    """Config as plain Python types, so checkpoints load with torch.load(weights_only=True)."""
    try:
        return OmegaConf.to_container(cfg, resolve=True)
    except Exception:  # e.g. Hydra's ${now:} resolver is missing outside a Hydra run
        return OmegaConf.to_container(cfg, resolve=False)


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

def build_loss_fn(cfg: Dict[str, Any]) -> nn.Module:
    name = (cfg.get("name") or "bce_with_logits").lower()
    params = cfg.get("params") or {}
    if name in ("bce", "bce_with_logits"):
        return nn.BCEWithLogitsLoss(**params)
    if name == "focal":
        return BinaryFocalLoss(**params)
    raise ValueError(f"Unknown loss: {name}")

def build_optimizer(params, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    name = (cfg.get("name") or "adamw").lower()
    kw = cfg.get("params") or {}
    if name == "adamw":   return torch.optim.AdamW(params, **kw)
    if name == "adam":    return torch.optim.Adam(params, **kw)
    if name == "sgd":     return torch.optim.SGD(params, **kw)
    if name == "rmsprop": return torch.optim.RMSprop(params, **kw)
    if name == "adagrad": return torch.optim.Adagrad(params, **kw)
    if name == "adadelta":return torch.optim.Adadelta(params, **kw)
    raise ValueError(f"Unknown optimizer: {name}")

def build_scheduler(optimizer, cfg: Dict[str, Any], total_steps: int | None):
    name = (cfg.get("name") or "none").lower()
    kw = dict(cfg.get("params") or {})
    if name in ("", "none"):
        return None, {}
    if name == "onecycle":
        if total_steps is not None:
            kw.setdefault("total_steps", total_steps)
        sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, **kw)
        return sched, {"interval": "step", "frequency": 1}
    if name == "steplr":
        return torch.optim.lr_scheduler.StepLR(optimizer, **kw), {"interval": "epoch", "frequency": 1}
    if name == "cosine_annealing":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **kw), {"interval": "epoch", "frequency": 1}
    if name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **kw), {
            "interval": "epoch", "monitor": cfg.get("monitor", "val/auroc"), "frequency": 1
        }
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, **kw), {"interval": "epoch", "frequency": 1}
    if name in ("cosine_warmup", "cosine_warm_restarts"):
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **kw), {"interval": "epoch", "frequency": 1}
    raise ValueError(f"Unknown scheduler: {name}")

# --------------------------- LightningModule ---------------------------

class ClassifierModule(L.LightningModule):
    """
    Minimal, binary classification LightningModule.
    - Config expects: cfg.loss, cfg.optimizer, cfg.scheduler, cfg.train.lr/weight_decay(optional)
    - Model should output logits of shape (B,) or (B,1)
    """
    def __init__(self, model: nn.Module, cfg):
        super().__init__()
        self.model, self.cfg = model, cfg
        # Stored in the checkpoint, so evaluation and the demo can rebuild the same architecture
        self.save_hyperparameters({"cfg": to_plain_dict(cfg)})

        # Loss
        loss_cfg = getattr(cfg, "loss", {"name": "bce_with_logits"})
        self.loss_fn = build_loss_fn(loss_cfg)

        # Metrics: update per-batch, compute once per epoch (reduces noisy warnings)
        metric_kwargs = dict(task="binary", zero_division=0)
        self.train_metrics = tm.MetricCollection({
            "accuracy":   tm.Accuracy(**metric_kwargs),
            "precision":  tm.Precision(**metric_kwargs),
            "recall":     tm.Recall(**metric_kwargs),
            "specificity":tm.Specificity(**metric_kwargs),
            "f1":         tm.F1Score(**metric_kwargs),
            "auroc":      tm.AUROC(task="binary"),
            "auprc":      tm.AveragePrecision(task="binary"),
            "mcc":        tm.MatthewsCorrCoef(task="binary"),
        })
        self.val_metrics = self.train_metrics.clone(prefix="val/")
        self.test_metrics = self.train_metrics.clone(prefix="test/")
        self.train_metrics = self.train_metrics.clone(prefix="train/")
        # Validation probabilities in loader order, for the per-X-ray AUROC at the end of the epoch
        self._val_probs, self._val_labels = [], []

    def forward(self, x):
        logits = self.model(x)
        if logits.ndim == 2 and logits.size(1) == 1:
            logits = logits[:, 0]
        return logits

    def _shared_step(self, batch, stage: str):
        x, y = batch
        y = y.float()  # BCE expects float targets
        # float32: under mixed precision the logits are float16, whose sigmoid rounds every logit
        # above about 8.3 to exactly 1.0, so confident predictions would tie in the AUROC
        logits = self(x).float()
        loss = self.loss_fn(logits, y)

        probs = torch.sigmoid(logits)
        # Update metrics; compute later in *_epoch_end
        if stage == "train":
            self.train_metrics.update(probs.detach(), y.detach().int())
            self.log("train/loss", loss.float(), prog_bar=True, on_step=False, on_epoch=True)
        elif stage == "val":
            self.val_metrics.update(probs.detach(), y.detach().int())
            self._val_probs.append(probs.detach())
            self._val_labels.append(y.detach())
            self.log("val/loss", loss.float(), prog_bar=True, on_step=False, on_epoch=True)
        elif stage == "test":
            self.test_metrics.update(probs.detach(), y.detach().int())
            self.log("test/loss", loss.float(), prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, _):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, _):
        return self._shared_step(batch, "val")
    
    def test_step(self, batch, _):
        return self._shared_step(batch, "test")

    def predict_step(self, batch, _):
        """Fracture probability per image; the labels in the batch are ignored."""
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        return torch.sigmoid(self(x).float())

    def on_train_epoch_end(self):
        m = {k: v.float() for k, v in self.train_metrics.compute().items()}
        self.log_dict(m, prog_bar=False)
        self.train_metrics.reset()

    def on_validation_epoch_start(self):
        self._val_probs, self._val_labels = [], []

    def on_validation_epoch_end(self):
        m = {k: v.float() for k, v in self.val_metrics.compute().items()}
        groups = getattr(getattr(self.trainer, "datamodule", None), "val_groups", None)
        if groups is not None and self._val_probs:
            probs = torch.cat(self._val_probs)
            if len(probs) == len(groups):
                groups = torch.as_tensor(groups, device=probs.device)
                m["val/auroc_xray"] = xray_auroc(probs, torch.cat(self._val_labels), groups).float()
            elif not self.trainer.sanity_checking:  # the sanity check sees only a few batches
                raise RuntimeError(f"{len(probs)} validation predictions for {len(groups)} images")
        self.log_dict(m, prog_bar=True)
        self.val_metrics.reset()
        self._val_probs, self._val_labels = [], []
    
    def on_test_epoch_end(self):
        m = {k: v.float() for k, v in self.test_metrics.compute().items()}
        self.log_dict(m, prog_bar=True)
        self.test_metrics.reset()

    # ------------------ Optimizers & Schedulers ------------------

    def configure_optimizers(self):
        # Optimizer (fallbacks if fields missing)
        opt_cfg = getattr(self.cfg, "optimizer", {}) or {}
        opt_cfg.setdefault("name", "adamw")
        opt_cfg.setdefault("params", {})
        opt_cfg["params"].setdefault("lr", getattr(getattr(self.cfg, "train", {}), "lr", 3e-4))
        opt_cfg["params"].setdefault("weight_decay", getattr(getattr(self.cfg, "train", {}), "weight_decay", 1e-4))
        optimizer = build_optimizer(self.parameters(), opt_cfg)

        # Scheduler
        sch_cfg = getattr(self.cfg, "scheduler", {}) or {}
        sch_cfg.setdefault("name", getattr(getattr(self.cfg, "train", {}), "scheduler", "none"))

        total_steps = getattr(self.trainer, "estimated_stepping_batches", None)
        scheduler, sch_meta = build_scheduler(optimizer, sch_cfg, total_steps)

        if scheduler is None:
            return optimizer

        # Lightning config dict
        lr_sched_dict = {"scheduler": scheduler, **sch_meta}
        # Ensure correct monitor for plateau if not provided
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_sched_dict.setdefault("monitor", getattr(getattr(self.cfg, "train", {}), "early_stop_metric", "val/auroc"))
        return {"optimizer": optimizer, "lr_scheduler": lr_sched_dict}

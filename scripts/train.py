import os
import torch
import lightning as L
from omegaconf import DictConfig
import hydra
from hydra.utils import to_absolute_path
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, Callback
from src.data.datamodule import XrayDataModule
from src.models.factory import make_model
from src.systems.module import ClassifierModule

def make_logger(cfg):
    from lightning.pytorch.loggers import WandbLogger, CSVLogger
    use_wandb = cfg.logger.get("wandb", False) and bool(os.getenv("WANDB_API_KEY"))
    return WandbLogger(project=cfg.logger.project, name=cfg.logger.run_name) if use_wandb else CSVLogger("logs","run")

class WandbCheckpointUploader(Callback):
    """Custom callback to upload best checkpoints to W&B"""
    
    def __init__(self):
        super().__init__()
        self.best_checkpoint_path = None
    
    def on_validation_epoch_end(self, trainer, pl_module):
        """Called when validation epoch ends"""
        if trainer.checkpoint_callback and hasattr(trainer.checkpoint_callback, 'best_model_path'):
            current_best = trainer.checkpoint_callback.best_model_path
            
            # If we have a new best checkpoint and we're using W&B
            if (current_best and current_best != self.best_checkpoint_path and 
                hasattr(trainer.logger, 'experiment')):
                
                try:
                    import wandb
                    if isinstance(trainer.logger.experiment, wandb.sdk.wandb_run.Run):
                        print(f"📤 Uploading best checkpoint to W&B: {current_best}")
                        trainer.logger.experiment.save(current_best, base_path="./")
                        self.best_checkpoint_path = current_best
                        print(f"✅ Successfully uploaded {os.path.basename(current_best)} to W&B")
                except Exception as e:
                    print(f"⚠️ Failed to upload checkpoint to W&B: {e}")
    
    def on_train_end(self, trainer, pl_module):
        """Called when training ends - ensure final best checkpoint is uploaded"""
        if trainer.checkpoint_callback and hasattr(trainer.checkpoint_callback, 'best_model_path'):
            final_best = trainer.checkpoint_callback.best_model_path
            
            if final_best and hasattr(trainer.logger, 'experiment'):
                try:
                    import wandb
                    if isinstance(trainer.logger.experiment, wandb.sdk.wandb_run.Run):
                        print(f"📤 Uploading final best checkpoint to W&B: {final_best}")
                        trainer.logger.experiment.save(final_best, base_path="./")
                        print(f"✅ Training complete - best checkpoint saved to W&B: {os.path.basename(final_best)}")
                except Exception as e:
                    print(f"⚠️ Failed to upload final checkpoint to W&B: {e}")

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    # Optimize tensor operations for better performance
    torch.set_float32_matmul_precision('medium')
    
    L.seed_everything(cfg.seed, workers=True)
    dm = XrayDataModule(cfg)
    backbone = make_model(cfg)
    lit = ClassifierModule(backbone, cfg)
    logger = make_logger(cfg)
    
    # Setup callbacks
    callbacks = []
    
    # Early stopping callback
    early_stop_callback = EarlyStopping(
        monitor=cfg.train.early_stop_metric,
        patience=getattr(cfg.train, 'early_stop_patience', 10),
        mode='max' if 'auc' in cfg.train.early_stop_metric else 'min',
        verbose=True
    )
    callbacks.append(early_stop_callback)
    
    # Model checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints/',
        filename='{epoch}-{val/auroc:.3f}',
        monitor=cfg.train.early_stop_metric,
        mode='max' if 'auc' in cfg.train.early_stop_metric else 'min',
        save_top_k=1,
        verbose=True
    )
    callbacks.append(checkpoint_callback)
    
    # W&B checkpoint uploader (only if using W&B)
    use_wandb = cfg.logger.get("wandb", False) and bool(os.getenv("WANDB_API_KEY"))
    if use_wandb:
        wandb_uploader = WandbCheckpointUploader()
        callbacks.append(wandb_uploader)
        print("✅ W&B checkpoint uploading enabled")
    
    trainer = L.Trainer(
        max_epochs=cfg.train.max_epochs,
        precision="16-mixed" if cfg.train.amp else 32,
        logger=logger, 
        callbacks=callbacks, 
        log_every_n_steps=10
    )
    trainer.fit(lit, dm)

if __name__ == "__main__":
    main()

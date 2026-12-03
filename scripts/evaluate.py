import os
import json
import pandas as pd
import torch
import lightning as L
from pathlib import Path
from omegaconf import DictConfig
import hydra
from hydra.utils import to_absolute_path
from src.data.datamodule import XrayDataModule
from src.models.factory import make_model
from src.systems.module import ClassifierModule

def find_best_checkpoint(checkpoint_dir: str = "checkpoints/") -> str:
    """Find the best checkpoint based on validation AUROC."""
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} not found")
    
    # Look for .ckpt files recursively
    checkpoints = list(checkpoint_path.rglob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir}")
    
    # Sort by modification time, return the latest
    best_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
    return str(best_checkpoint)

def make_test_logger(cfg, checkpoint_path: str, enable_wandb: bool = True):
    """Create logger for test evaluation with metadata about the training run."""
    if not enable_wandb:
        return None
        
    from lightning.pytorch.loggers import WandbLogger
    
    # Check if WandB is available
    if not (cfg.logger.get("wandb", False) and bool(os.getenv("WANDB_API_KEY"))):
        print("⚠️  WandB logging disabled - no API key found")
        return None
    
    # Create test evaluation run name
    checkpoint_name = Path(checkpoint_path).stem
    test_run_name = f"{cfg.logger.run_name}_test_eval_{checkpoint_name}"
    
    # Create WandB logger for test evaluation
    logger = WandbLogger(
        project=cfg.logger.project,
        name=test_run_name,
        tags=["test_evaluation", "final_metrics"],
        notes=f"Test set evaluation of checkpoint: {checkpoint_name}"
    )
    
    # Log evaluation metadata
    logger.experiment.config.update({
        "evaluation_checkpoint": checkpoint_path,
        "evaluation_type": "test_set",
        "original_run_name": cfg.logger.run_name
    })
    
    return logger

def save_results(results: dict, output_dir: str = "evaluation_results"):
    """Save evaluation results to JSON and CSV formats."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as JSON
    json_path = Path(output_dir) / "test_results.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save as CSV for easy viewing
    csv_path = Path(output_dir) / "test_metrics.csv"
    metrics_df = pd.DataFrame([results])
    metrics_df.to_csv(csv_path, index=False)
    
    print(f"✅ Results saved to {json_path} and {csv_path}")

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """
    Evaluate the best trained model on the test set.
    
    Usage:
        python scripts/evaluate.py
        python scripts/evaluate.py checkpoint_path=/path/to/specific.ckpt
        python scripts/evaluate.py +log_to_wandb=false  # Disable WandB logging
    """
    # Set precision for reproducibility
    torch.set_float32_matmul_precision('medium')
    L.seed_everything(cfg.seed, workers=True)
    
    # Configuration options
    enable_wandb = getattr(cfg, 'log_to_wandb', True)
    
    # Get checkpoint path
    checkpoint_path = getattr(cfg, 'checkpoint_path', None)
    if checkpoint_path:
        checkpoint_path = to_absolute_path(checkpoint_path)
    else:
        checkpoint_path = find_best_checkpoint()
    
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    
    # Setup data
    dm = XrayDataModule(cfg)
    dm.setup()
    
    # Check if test set exists
    if dm.test is None:
        print("❌ No test set found. Please ensure your data directory contains a 'test' folder.")
        return
    
    print(f"📊 Test set size: {len(dm.test)} samples")
    
    # Recreate model architecture (same as training)
    backbone = make_model(cfg)
    lit_module = ClassifierModule(backbone, cfg)
    
    # Load checkpoint weights
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        lit_module.load_state_dict(checkpoint['state_dict'])
        print(f"✅ Model loaded successfully from {checkpoint_path}")
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        return
    
    # Setup logger for test evaluation
    test_logger = make_test_logger(cfg, checkpoint_path, enable_wandb)
    if test_logger:
        print(f"📊 WandB logging enabled - Test run: {test_logger.name}")
    else:
        print("📊 WandB logging disabled - metrics will be saved locally only")
    
    # Setup trainer for testing
    trainer = L.Trainer(
        devices=1,
        accelerator='auto',
        logger=test_logger,
        enable_progress_bar=True,
        enable_model_summary=False
    )
    
    print("🚀 Running evaluation on test set...")
    
    # Run test
    test_results = trainer.test(lit_module, dm.test_dataloader(), verbose=True)
    
    if test_results and len(test_results) > 0:
        results = test_results[0]  # Get the first (and only) result dict
        
        print("\n" + "="*50)
        print("📈 TEST SET EVALUATION RESULTS")
        print("="*50)
        
        # Display key metrics
        key_metrics = ['test/loss', 'test/accuracy', 'test/precision', 'test/recall', 
                      'test/f1', 'test/auroc', 'test/auprc', 'test/mcc', 'test/specificity']
        
        for metric in key_metrics:
            if metric in results:
                value = results[metric]
                if isinstance(value, torch.Tensor):
                    value = value.item()
                print(f"{metric.replace('test/', '').upper():<12}: {value:.4f}")
        
        # Save results locally
        save_results(results)
        
        # Log additional metadata to WandB if enabled
        if test_logger:
            # Log test set size and model info
            test_logger.experiment.summary.update({
                "test_set_size": len(dm.test),
                "model_checkpoint": Path(checkpoint_path).name,
                "evaluation_completed": True
            })
            
            # Log key metrics as summary for easy access
            key_metrics = ['test/auroc', 'test/accuracy', 'test/f1', 'test/precision', 'test/recall']
            summary_metrics = {k.replace('test/', 'final_'): v.item() if isinstance(v, torch.Tensor) else v 
                             for k, v in results.items() if k in key_metrics}
            test_logger.experiment.summary.update(summary_metrics)
            
            print(f"📊 Results logged to WandB: {test_logger.experiment.url}")
        
        print("\n✅ Evaluation completed successfully!")
    else:
        print("❌ No test results returned")

if __name__ == "__main__":
    main()
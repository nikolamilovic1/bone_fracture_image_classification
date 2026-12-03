# Bone Fracture Multi-Region X-ray - Image Classification

A PyTorch Lightning-based binary classification system for detecting bone fractures in X-ray images across multiple body regions.

## Training

### Basic Training
```bash
python scripts/train.py
```

### Custom Configuration
```bash
python scripts/train.py data.batch_size=32 train.max_epochs=50
```

## Evaluation

### Test Set Evaluation
After training completes, evaluate the best model on the test set:

```bash
python scripts/evaluate.py
```

### WandB Logging Options
By default, test results are logged to WandB as a separate evaluation run:

```bash
# Enable WandB logging (default)
python scripts/evaluate.py

# Disable WandB logging (local files only)
python scripts/evaluate.py +log_to_wandb=false
```

### Custom Checkpoint Evaluation
```bash
python scripts/evaluate.py checkpoint_path=checkpoints/epoch-15-val_auroc-0.952.ckpt
```

## Best Practices for Train/Validation/Test Workflow

### During Training
- **Validation set** is used for:
  - Early stopping (`val/auroc` metric)
  - Model checkpointing (saves best validation performance)
  - Hyperparameter tuning and model selection

### After Training
- **Test set** evaluation should be run **only once** after all training and hyperparameter tuning is complete
- This prevents "data leakage" and overfitting to test performance
- Use `scripts/evaluate.py` for final model assessment

### Data Structure Expected
```
data/
├── train/
│   ├── fractured/
│   └── not_fractured/
├── val/
│   ├── fractured/
│   └── not_fractured/
└── test/          # Optional - if missing, evaluation script will skip test
    ├── fractured/
    └── not_fractured/
```

## Results

### Local Files
Evaluation results are automatically saved to:
- `evaluation_results/test_results.json` - Complete metrics in JSON format
- `evaluation_results/test_metrics.csv` - Metrics table for easy viewing

### WandB Dashboard
When WandB logging is enabled, test evaluation creates a separate run with:
- **Run Name**: `{original_run_name}_test_eval_{checkpoint_name}`
- **Tags**: `test_evaluation`, `final_metrics`
- **Metrics**: All test performance metrics logged for comparison
- **Metadata**: Checkpoint path, test set size, evaluation timestamp
- **Summary**: Key metrics (AUROC, accuracy, F1) for quick overview

Test evaluation runs are clearly separated from training runs but linked via project and naming convention for easy tracking.
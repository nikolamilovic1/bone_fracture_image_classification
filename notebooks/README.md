# Data Quality and EDA Notebooks

This directory contains notebooks for data quality analysis and exploratory data analysis (EDA).

## 📊 01_data_quality_check.ipynb

**Purpose**: Identify corrupted images and create a clean dataset for training.

### What it does:
- 🔍 Scans all images in the dataset
- 🚨 Identifies corrupted/truncated images
- 📏 Analyzes image sizes, formats, and file sizes
- ⚖️ Checks class balance across splits
- 🖼️ Displays sample images from each class
- 📁 Creates clean dataset files

### Outputs:
- `data/clean_dataset.csv` - List of valid images for training
- `data/corrupted_images.csv` - List of corrupted images found
- `data/remove_corrupted_images.sh` - Script to remove corrupted files

## 🚀 Quick Start

### Option 1: Run the script
```bash
python scripts/run_data_quality_check.py
```

### Option 2: Run the notebook manually
```bash
cd notebooks
jupyter notebook 01_data_quality_check.ipynb
```

## 🔧 Integration with Training

The training pipeline automatically uses the clean dataset when available:

```python
# In your config (configs/data/xray.yaml)
use_clean_dataset: true  # Uses clean dataset if CSV exists

# The datamodule will:
# ✅ Use CleanFolderBinaryDataset if clean_dataset.csv exists  
# ⚠️ Fall back to original FolderBinaryDataset with error handling
```

## 📝 Benefits

### Before (messy):
```python
def __getitem__(self, i):
    try:
        img = Image.open(path).convert("RGB")
        # ... process image
        return x, label
    except Exception as e:
        print(f"Warning: Skipping corrupted image {path}")
        # Return placeholder black image
        return placeholder, label
```

### After (clean):
```python
def __getitem__(self, i):
    # No try/except needed - all images pre-validated!
    img = Image.open(path).convert("RGB")
    # ... process image  
    return x, label
```

## 🗃️ Dataset Quality Metrics

The notebook provides comprehensive analysis:

- **Corruption Detection**: Identifies truncated/damaged files
- **Size Analysis**: Distribution of image dimensions
- **Format Analysis**: JPEG vs PNG usage
- **File Size Analysis**: Detect unusually small/large files
- **Class Balance**: Ensure balanced training splits
- **Sample Visualization**: Preview images from each class

## 🧹 Cleanup Workflow

1. **Run analysis**: `python scripts/run_data_quality_check.py`
2. **Review results**: Check the executed notebook
3. **Remove corrupted files**: `bash notebooks/data/remove_corrupted_images.sh` (optional)
4. **Train with clean data**: The system automatically uses the clean dataset

## ⚙️ Configuration

Control the behavior via config:

```yaml
# configs/data/xray.yaml
use_clean_dataset: true   # Use pre-validated dataset
use_fake: false          # Use real data (not synthetic)
```

## 📈 Expected Results

- **Corrupted Images**: Usually 0.1-1% of dataset
- **Common Issues**: Truncated JPEG files, 0-byte files
- **Size Variation**: X-ray images often vary significantly in size
- **Class Balance**: Check for imbalanced fractured vs non-fractured

This approach ensures robust, reliable training without runtime image loading failures!
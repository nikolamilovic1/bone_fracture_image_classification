# Bone fracture detection on X-rays

[![tests](https://github.com/nikolamilovic1/bone_fracture_image_classification/actions/workflows/tests.yml/badge.svg)](https://github.com/nikolamilovic1/bone_fracture_image_classification/actions/workflows/tests.yml)

A binary classifier (fracture / no fracture) for X-rays of several body regions. It compares a small custom CNN with pretrained CNNs and Vision Transformers, and explains every prediction with Grad-CAM.

> Research project, not a medical device. Not for clinical use.

```mermaid
flowchart LR
    D["Kaggle X-rays<br/>train / val / test"] --> B["Skip 18 corrupted<br/>images"]
    B --> A["Resize and light<br/>augmentation"]
    A --> M{"Model<br/>(Hydra config)"}
    M --> M1["Custom CNN"]
    M --> M2["ResNet50<br/>EfficientNet-B0"]
    M --> M3["ViT-S/16<br/>DINOv2"]
    M1 & M2 & M3 --> T["Lightning training<br/>early stopping on val AUROC"]
    T --> C["Best checkpoint<br/>with its config"]
    C --> E["Test metrics<br/>AUROC, AUPRC, recall,<br/>specificity, MCC"]
    C --> G["Grad-CAM++ heatmaps<br/>and Gradio demo"]
```

## What's inside

- **Five models behind one config switch:** a custom depthwise-separable CNN, ResNet50, EfficientNet-B0, ViT-S/16 and DINOv2 ViT-B/14 (via timm).
- **Training:** PyTorch Lightning with Hydra configs for model, loss, optimizer and scheduler, plus early stopping and checkpointing on validation AUROC.
- **Metrics for a medical task:** AUROC, AUPRC, MCC, recall (sensitivity) and specificity, besides accuracy and F1.
- **Data checks:** a scan for corrupted files found 18 truncated images, 6 in each split. They are listed in a blacklist that the data loader skips.
- **Explainability:** Grad-CAM++ heatmaps for every model family, including the transformers.
- **Tooling:** a Gradio demo, optional Weights & Biases tracking, a Dockerfile, and tests that run in CI on a CPU.

## Quickstart

```bash
git clone https://github.com/nikolamilovic1/bone_fracture_image_classification.git && cd bone_fracture_image_classification
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python scripts/train.py data.use_fake=true train.max_epochs=1   # smoke test on random tensors, no dataset needed
```

On a machine without an NVIDIA GPU, install the CPU build of PyTorch first (see the top of `requirements.txt`). It is much smaller.

## Data

Download the [Bone Fracture Multi-Region X-ray dataset](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data/data) from Kaggle (9,246 train, 828 validation and 506 test images, ODC-By license) and unpack it so the splits are here:

```
data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification/
├── train/  fractured/  not fractured/
├── val/    fractured/  not fractured/
└── test/   fractured/  not fractured/
```

The loader also accepts `not_fractured`, and it stops with an error if a class folder is missing. The blacklist for this dataset is already in `data/`. For another dataset, regenerate it with `python scripts/find_corrupted_images.py`.

## Train

```bash
python scripts/train.py                     # ResNet50, the default
python scripts/train.py model=vit_s16       # also: custom_baseline, efficientnet_b0, dinov2_b14
python scripts/train.py loss=focal optimizer=sgd train.max_epochs=50
```

Each run saves its best checkpoint as `checkpoints/<model>-epoch=NN-val_auroc=0.xxx.ckpt`, together with the config it was trained with. Metrics go to W&B when `WANDB_API_KEY` is set, and to CSV files in `logs/` otherwise.

## Evaluate on the test set

```bash
python scripts/evaluate.py                                     # best checkpoint in checkpoints/
python scripts/evaluate.py checkpoint_path=checkpoints/<file>.ckpt
```

Results are saved to `evaluation_results/`. With W&B on, they also go to a separate run tagged `test_evaluation`. Run the evaluation once, after choosing the model on the validation set, so that no decision depends on the test set.

## Demo

```bash
python demo/app.py   # http://127.0.0.1:7860
```

Upload an X-ray to get the fracture probability and a Grad-CAM heatmap. See [demo/README.md](demo/README.md).

## Tests

```bash
pip install -r requirements-dev.txt && pytest
```

The tests cover the data loader, checkpoint selection, every model family with Grad-CAM, and a short end-to-end training run that saves a checkpoint and loads it back. They run on a CPU in a few seconds.

## Docker

```bash
make build
make train-fake   # 1-epoch smoke test
make train        # full training, with the dataset mounted from ./data
make demo
```

## Project structure

```
configs/     Hydra configs: data, model, loss, optimizer, scheduler, logger
src/
  data/      dataset, transforms, Lightning DataModule
  models/    custom CNN and timm backbones
  systems/   LightningModule (loss, metrics, optimizers) and checkpoint loading
  explain/   Grad-CAM
scripts/     training, evaluation, corrupted-image scan
demo/        Gradio app
notebooks/   exploratory data analysis
tests/       pytest suite
```

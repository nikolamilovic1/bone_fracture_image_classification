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
    C --> G["Grad-CAM heatmaps<br/>and Gradio demo"]
```

## What's inside

- **Five models behind one config switch:** a custom depthwise-separable CNN, ResNet50, EfficientNet-B0, ViT-S/16 and DINOv2 ViT-B/14 (via timm).
- **Training:** PyTorch Lightning with Hydra configs for model, loss, optimizer and scheduler, plus early stopping and checkpointing on validation AUROC.
- **Metrics for a medical task:** AUROC, AUPRC, MCC, recall (sensitivity) and specificity, besides accuracy and F1.
- **Data audit:** the published validation and test splits turned out to be almost entirely copies of training images (see [Data quality](#data-quality-the-published-split-leaks)). A scan also found 18 truncated images, which the loader skips.
- **Explainability:** Grad-CAM heatmaps for every model family, including the transformers (see [Explainability](#explainability)).
- **Tooling:** a Gradio demo, optional Weights & Biases tracking, a Dockerfile, and tests that run in CI on a CPU.

## Quickstart

```bash
git clone https://github.com/nikolamilovic1/bone_fracture_image_classification.git && cd bone_fracture_image_classification
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python scripts/train.py data.use_fake=true train.max_epochs=1   # smoke test on random tensors, no dataset needed
```

On a machine without an NVIDIA GPU, install the CPU build of PyTorch first (see the top of `requirements.txt`). It is much smaller.

## Data

Download the [Bone Fracture Multi-Region X-ray dataset](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data/data) from Kaggle (9,246 train, 829 validation and 506 test images, ODC-By license) and unpack it so the splits are here:

```
data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification/
├── train/  fractured/  not fractured/
├── val/    fractured/  not fractured/
└── test/   fractured/  not fractured/
```

The loader also accepts `not_fractured`, and it stops with an error if a class folder is missing. The blacklist for this dataset is already in `data/`. For another dataset, regenerate it with `python scripts/find_corrupted_images.py`.

![Examples from the test split: fractured (top row) and not fractured (bottom row)](docs/dataset_samples.png)

## Data quality: the published split leaks

Before trusting any score, I checked whether the splits overlap (`python scripts/find_duplicates.py`). They do, almost completely:

![Share of validation and test images that also appear in the training set](docs/data_leakage.png)

- 490 of the 500 test images (98%) are also in the training set: 485 as byte-identical files and 5 as rotated or flipped copies.
- 722 of the 823 validation images (88%) are byte-identical training files.
- Identical files are found by their hash. Near-copies are found by a 256-bit perceptual hash under all flips and rotations, and each one is confirmed by pixel correlation. The full list is in [`data/duplicates.csv`](data/duplicates.csv).

![Test images next to their copies in the training set](docs/duplicate_pairs.png)

So any score on this split mostly measures memorization. That explains the validation AUROC of 0.997–0.999 that earlier runs reached within about ten epochs. The next step is a group-aware split, in which an image and all its copies fall into the same split, and retraining on it. Results will be reported on that split.

## Explainability

Grad-CAM shows which regions push a prediction toward "fracture" or "no fracture". The CNNs use Grad-CAM++. For the transformers, plain Grad-CAM is averaged over the last four blocks and over flipped and rescaled copies of each image, because a single block is dominated by a few high-norm tokens. These examples come from a DINOv2 ViT-B/14 checkpoint after one epoch of fine-tuning, and the last one is a confident mistake. Because of the leak above, the model also saw these test images during training, so the heatmaps show what it looks at, not how well it generalizes.

![Grad-CAM heatmaps on test X-rays](docs/gradcam_examples.png)

To regenerate all figures: `python scripts/make_figures.py --checkpoint <file>.ckpt`. For checkpoints that don't store their config, add `--model vit_base_patch14_dinov2` (or the matching model name).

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

Results are saved to `evaluation_results/`. With W&B on, they also go to a separate run tagged `test_evaluation`. Run the evaluation once, after choosing the model on the validation set, so that no decision depends on the test set. Until the group-aware split exists, scores on the published test split say little (see [Data quality](#data-quality-the-published-split-leaks)).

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
scripts/     training, evaluation, data checks, figures
demo/        Gradio app
docs/        figures used in this README
notebooks/   exploratory data analysis
tests/       pytest suite
```

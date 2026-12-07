# Bone fracture detection on X-rays

[![tests](https://github.com/nikolamilovic1/bone_fracture_image_classification/actions/workflows/tests.yml/badge.svg)](https://github.com/nikolamilovic1/bone_fracture_image_classification/actions/workflows/tests.yml)

A binary classifier (fracture / no fracture) for X-rays of several body regions. It compares a small custom CNN with pretrained CNNs and Vision Transformers, and explains every prediction with Grad-CAM. On a leak-free split with 63 test X-rays, the pretrained models reach an AUROC per X-ray of 0.94–0.97 and the custom CNN 0.83 (see [Results](#results), with confidence intervals).

> Research project, not a medical device. Not for clinical use.

```mermaid
flowchart LR
    D["Kaggle X-rays<br/>10,581 files"] --> B["Skip 18 corrupted<br/>images"]
    B --> S["Group each X-ray with its copies<br/>610 groups, split 80/10/10"]
    S --> A["Resize and light<br/>augmentation"]
    A --> M{"Model<br/>(Hydra config)"}
    M --> M1["Custom CNN"]
    M --> M2["ResNet50<br/>EfficientNet-B0"]
    M --> M3["ViT-S/16<br/>DINOv2"]
    M1 & M2 & M3 --> T["Lightning training<br/>best epoch by val AUROC per X-ray"]
    T --> C["Best checkpoint<br/>with its config"]
    C --> E["Test metrics<br/>AUROC, AUPRC, recall,<br/>specificity, MCC"]
    C --> G["Grad-CAM heatmaps<br/>and Gradio demo"]
```

## What's inside

- **Five models behind one config switch:** a custom depthwise-separable CNN, ResNet50, EfficientNet-B0, ViT-S/16 and DINOv2 ViT-B/14 (via timm).
- **Training:** PyTorch Lightning with Hydra configs for model, loss, optimizer and scheduler. All models see 224 px input with the normalization of their pretrained weights. The kept checkpoint is the epoch with the best validation AUROC per X-ray (one score per X-ray: the mean probability over its copies).
- **Metrics for a medical task:** AUROC, AUPRC, MCC, recall (sensitivity) and specificity, besides accuracy and F1. They are reported per X-ray, with bootstrap confidence intervals and paired comparisons between models.
- **Data audit and a leak-free split:** the published validation and test splits turned out to be almost entirely copies of training images, and the 10,563 readable files come from only about 610 distinct X-rays. A [group-aware split](#a-group-aware-split) keeps each X-ray and all its copies in one split (see [Data quality](#data-quality-the-published-split-leaks)). A scan also found 18 truncated images, which the loader skips.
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

So any score on this split mostly measures memorization. That explains the validation AUROC of 0.997–0.999 that earlier runs reached within about ten epochs. A group-aware split, in which an image and all its copies fall into the same split, fixes this ([next section](#a-group-aware-split)), and results are reported on it.

## A group-aware split

The copies go deeper than identical files. Most file names look like `12-rotated1-rotated3.jpg`: the dataset was built by rotating and cropping X-rays over and over. About 100 X-rays account for 91% of the files, with roughly 80 augmented copies each. `python scripts/make_group_split.py` puts every image into one group with all its copies. Two images are linked when any of these checks says they are copies:

| Images are linked if they are | Groups |
| --- | ---: |
| (each readable file on its own) | 10,563 |
| identical files (MD5) | 3,883 |
| + flipped or rotated copies (perceptual hash, confirmed by pixel correlation) | 3,227 |
| + in the same augmentation chain (`12-rotated…` files of one class) | 648 |
| + copies under different names (DINOv2 nearest neighbours, confirmed by SIFT keypoint matching and pixel correlation after alignment) | 610 |

The last check found, for example, that the chains `29-rotated…` and `46-rotated…` show the same X-ray. Whole groups are then assigned to train, validation and test, 80/10/10 for each class, balancing both the images and the number of groups:

| Split | Images | Fractured | Not fractured | Groups (distinct X-rays) |
| --- | ---: | ---: | ---: | ---: |
| train | 8,447 | 4,167 | 4,280 | 486 |
| val | 1,084 | 515 | 569 | 61 |
| test | 1,032 | 499 | 533 | 63 |

No linked pair crosses a split, and the audit above finds no copies between them. The split is in [`data/split_groups.csv`](data/split_groups.csv) (columns `path`, `label`, `group`, `split`), and `data.split_manifest=data/split_groups.csv` trains and evaluates on it. The default config still reads the published folders. The test split has only 63 distinct X-rays, so test metrics are reported with confidence intervals from a bootstrap over X-rays, not over images. The dataset has no patient IDs, so two different X-rays of one patient, such as the left and the right hand, can still land in different splits.

## Results

There were six runs on a Colab T4 GPU, all from commit `bc9e125`: the five models on the group-aware split, plus ResNet50 again on the published split for comparison. Each model trained for 20 epochs (the custom CNN for 30) with a one-cycle schedule. It kept the epoch with the best validation AUROC per X-ray and was tested once. The settings are in [the notebook](notebooks/train_all_models.ipynb).

The table scores the group-aware test split one X-ray at a time, using the mean probability over its copies. That split has 63 X-rays, 48 of them fractured. The brackets give 95% intervals from a bootstrap over X-rays. Recall, specificity, MCC and F1 use a fixed threshold of 0.5.

| Model | Parameters | AUROC | AUPRC | Recall | Specificity | MCC | F1 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Custom CNN (from scratch) | 0.03 M | 0.826 (0.72–0.91) | 0.950 (0.92–0.98) | 0.729 (0.60–0.85) | 0.867 (0.67–1.00) | 0.515 (0.32–0.69) | 0.824 (0.73–0.90) |
| ResNet50 | 23.5 M | 0.942 (0.81–1.00) | 0.963 (0.89–1.00) | 0.979 (0.94–1.00) | 0.867 (0.67–1.00) | 0.867 (0.69–1.00) | 0.969 (0.93–1.00) |
| EfficientNet-B0 | 4.0 M | 0.968 (0.90–1.00) | 0.987 (0.96–1.00) | 1.000 (1.00–1.00) | 0.800 (0.60–1.00) | 0.868 (0.73–1.00) | 0.970 (0.94–1.00) |
| **ViT-S/16** (picked on validation) | 21.7 M | 0.963 (0.88–1.00) | 0.985 (0.95–1.00) | 0.979 (0.94–1.00) | 0.867 (0.67–1.00) | 0.867 (0.69–1.00) | 0.969 (0.93–1.00) |
| DINOv2 ViT-B/14 | 85.7 M | 0.944 (0.83–1.00) | 0.969 (0.90–1.00) | 0.979 (0.94–1.00) | 0.933 (0.80–1.00) | 0.912 (0.79–1.00) | 0.979 (0.95–1.00) |

The paired bootstrap below compares the models on the same resampled X-rays. All four pretrained models score higher than the custom CNN, by 0.12 to 0.14. But with 63 X-rays, the interval excludes zero only for EfficientNet-B0 and ViT-S/16. Among the pretrained models, every interval for a difference to ViT-S/16 includes zero, so the test split can't rank them.

| Model | AUROC per X-ray minus the custom CNN's (95% CI) | Minus ViT-S/16's (95% CI) |
| --- | --- | --- |
| Custom CNN | — | −0.136 (−0.26 to −0.02) |
| ResNet50 | +0.115 (−0.05 to +0.25) | −0.021 (−0.08 to +0.01) |
| EfficientNet-B0 | +0.142 (+0.03 to +0.26) | +0.006 (−0.01 to +0.03) |
| ViT-S/16 | +0.136 (+0.02 to +0.26) | — |
| DINOv2 ViT-B/14 | +0.118 (−0.03 to +0.25) | −0.018 (−0.07 to +0.01) |

`python scripts/summarize_results.py <results> --reference vit_s16 custom_baseline` prints both comparisons.

**How the model was picked.** The figures and the demo use the model with the best validation AUROC per X-ray, and the test split plays no part in the choice. ViT-S/16 and DINOv2 ViT-B/14 tie at 0.992: each misorders 5 of the 658 fractured–normal pairs among the 61 validation X-rays. A tie goes to the lower validation loss in that epoch, 0.80 against 0.92, which picks ViT-S/16. Its per-image validation AUROC is also higher (0.976 against 0.917), and it has a quarter of DINOv2's parameters. I added this tie-break when the tie appeared. `scripts/summarize_results.py` applies it.

<details>
<summary>Metrics per image</summary>

The scores are higher per image, but 90% of the test images are copies of 10 X-rays, so these numbers mostly reflect those 10. The intervals come from a bootstrap that resamples whole X-rays.

| Model | AUROC | AUPRC | Recall | Specificity | MCC | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Custom CNN | 0.860 (0.64–0.97) | 0.875 (0.57–0.99) | 0.683 (0.26–0.95) | 0.773 (0.48–1.00) | 0.459 (−0.05 to 0.88) | 0.710 (0.30–0.95) |
| ResNet50 | 0.995 (0.98–1.00) | 0.986 (0.93–1.00) | 0.970 (0.92–1.00) | 0.989 (0.96–1.00) | 0.959 (0.90–0.99) | 0.979 (0.94–1.00) |
| EfficientNet-B0 | 0.996 (0.98–1.00) | 0.994 (0.97–1.00) | 1.000 (1.00–1.00) | 0.977 (0.94–0.99) | 0.977 (0.92–0.99) | 0.988 (0.93–1.00) |
| ViT-S/16 | 0.997 (0.99–1.00) | 0.996 (0.97–1.00) | 0.994 (0.96–1.00) | 0.989 (0.96–1.00) | 0.983 (0.93–1.00) | 0.991 (0.95–1.00) |
| DINOv2 ViT-B/14 | 0.993 (0.97–1.00) | 0.979 (0.92–1.00) | 0.864 (0.63–1.00) | 0.994 (0.97–1.00) | 0.869 (0.66–1.00) | 0.924 (0.77–1.00) |

</details>

**What the leaky split would have reported.** ResNet50 trained and tested on the published split reaches an AUROC per X-ray of 0.998 (0.99–1.00) on that split's 153 test X-rays. On the group-aware split it reaches 0.942 (0.81–1.00). The two test sets differ, so this isn't a paired comparison. Still, 98% of the published test images also appear in its training set (see [Data quality](#data-quality-the-published-split-leaks)).

**Image size, a shortcut the models could take.** The augmentation chains are 224×224 copies, mostly of normal X-rays, while most fractured X-rays are single files at their original resolution. On the test split, 46 of the 48 fractured X-rays are at original resolution, but only 8 of the 15 normal ones. So image size alone reaches an AUROC per X-ray of 0.713. The 54 original-resolution X-rays don't carry that size cue. On them, the pretrained models score 0.891–0.943 (ViT-S/16: 0.929), below their 0.942–0.968 on the whole split, and the custom CNN scores 0.845. With only 8 normal X-rays in that subset, intervals would be too wide to help. Still, part of the full-split score may come from image size rather than from the bones.

**Limitations.**

- Each model was trained once (seed 42) and tested on 63 X-rays, only 15 of them normal. The intervals are wide, and another seed or split could change the order of the pretrained models.
- The validation split has 61 X-rays, so its AUROC per X-ray moves in steps of 1/658 and can tie, as it did here.
- The groups approximate X-rays. Without patient IDs, two X-rays of one patient can still land in different splits.
- Image size (above) and possibly the side markers (see [Explainability](#explainability)) are cues that a model can use instead of the bones.
- PyTorch was Colab's preinstalled build: 2.14.1+cu130 when the last runs finished, not the 2.15.0 in `requirements.txt`. Lightning, torchmetrics, timm, albumentations and Hydra were installed at their pinned versions.

## Explainability

Grad-CAM shows which regions push a prediction toward "fracture" or "no fracture". The CNNs use Grad-CAM++. For the transformers, plain Grad-CAM is averaged over the last four blocks and over flipped and rescaled copies of each image, because a single block is dominated by a few high-norm tokens.

These examples come from ViT-S/16, the model picked on validation. They show six different X-rays from the group-aware test split, which the model never saw during training. Each X-ray appears as its least augmented copy, and the last one is the model's most confident mistake. In both correct normal examples, the side marker (R) also lights up, a hint that the model may use cues other than the bones.

![Grad-CAM heatmaps on test X-rays](docs/gradcam_examples.png)

To regenerate all figures: `python scripts/make_figures.py --checkpoint <file>.ckpt --split-manifest data/split_groups.csv --predictions <results>/<run>/test_predictions.csv`. For checkpoints that don't store their config, add `--model vit_small_patch16_224` (or the matching model name).

## Train

```bash
python scripts/train.py                     # ResNet50, the default
python scripts/train.py model=vit_s16       # also: custom_baseline, efficientnet_b0, dinov2_b14
python scripts/train.py loss=focal optimizer=sgd train.max_epochs=50
python scripts/train.py data.split_manifest=data/split_groups.csv   # the group-aware split
```

To train all five models on a free GPU, open [`notebooks/train_all_models.ipynb`](notebooks/train_all_models.ipynb) in [Colab](https://colab.research.google.com/github/nikolamilovic1/bone_fracture_image_classification/blob/main/notebooks/train_all_models.ipynb) or on Kaggle (steps in [notebooks/README.md](notebooks/README.md)). Each run saves its best checkpoint as `checkpoints/<model>-epoch=NN-val_auroc_xray=0.xxx.ckpt`, together with the config it was trained with. Metrics go to W&B when `WANDB_API_KEY` is set, and to CSV files in `logs/` otherwise.

## Evaluate on the test set

```bash
python scripts/evaluate.py                                                 # best checkpoint in checkpoints/
python scripts/evaluate.py "checkpoint_path='checkpoints/<file>.ckpt'"     # quoted for Hydra: the name contains "="
python scripts/evaluate.py data.split_manifest=data/split_groups.csv       # test split of the group-aware split
```

The metrics and one prediction per test image are saved to `evaluation_results/`. With W&B on, they also go to a separate run tagged `test_evaluation`. Run the evaluation once, after choosing the model on the validation set, so that no decision depends on the test set. Scores on the published test split say little (see [Data quality](#data-quality-the-published-split-leaks)). `python scripts/summarize_results.py <folder>` turns the outputs of several runs into a table with confidence intervals.

## Demo

```bash
python demo/app.py   # http://127.0.0.1:7860
```

Upload an X-ray to get the fracture probability and a Grad-CAM heatmap. See [demo/README.md](demo/README.md).

## Tests

```bash
pip install -r requirements-dev.txt && pytest
```

The tests cover the data loader and the split manifest, the copy detection and the group split, checkpoint selection, every model family with Grad-CAM, the metrics behind the results table, and short end-to-end runs that train, save, reload and evaluate a model. They run on a CPU in a few seconds.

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
scripts/     training, evaluation, data checks, group-aware split, results table, figures
data/        split manifest, duplicate report, corrupted-image blacklist
demo/        Gradio app
docs/        figures used in this README
notebooks/   training on Colab or Kaggle, exploratory data analysis
tests/       pytest suite
```

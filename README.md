# Bone fracture detection on X-rays

[![tests](https://github.com/nikolamilovic1/bone_fracture_image_classification/actions/workflows/tests.yml/badge.svg)](https://github.com/nikolamilovic1/bone_fracture_image_classification/actions/workflows/tests.yml)

A binary classifier (fracture / no fracture) for X-rays of several body regions. It compares a small custom CNN with pretrained CNNs and Vision Transformers, and explains every prediction with Grad-CAM.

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
- **Metrics for a medical task:** AUROC, AUPRC, MCC, recall (sensitivity) and specificity, besides accuracy and F1.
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

## Explainability

Grad-CAM shows which regions push a prediction toward "fracture" or "no fracture". The CNNs use Grad-CAM++. For the transformers, plain Grad-CAM is averaged over the last four blocks and over flipped and rescaled copies of each image, because a single block is dominated by a few high-norm tokens. These examples come from a DINOv2 ViT-B/14 checkpoint after one epoch of fine-tuning, and the last one is a confident mistake. Because of the leak above, the model also saw these test images during training, so the heatmaps show what it looks at, not how well it generalizes.

![Grad-CAM heatmaps on test X-rays](docs/gradcam_examples.png)

To regenerate all figures: `python scripts/make_figures.py --checkpoint <file>.ckpt`. For checkpoints that don't store their config, add `--model vit_base_patch14_dinov2` (or the matching model name).

## Train

```bash
python scripts/train.py                     # ResNet50, the default
python scripts/train.py model=vit_s16       # also: custom_baseline, efficientnet_b0, dinov2_b14
python scripts/train.py loss=focal optimizer=sgd train.max_epochs=50
python scripts/train.py data.split_manifest=data/split_groups.csv   # the group-aware split
```

To train all five models on a free GPU, open [`notebooks/train_all_models.ipynb`](notebooks/train_all_models.ipynb) in [Colab](https://colab.research.google.com/github/nikolamilovic1/bone_fracture_image_classification/blob/main/notebooks/train_all_models.ipynb) or on Kaggle (steps in [notebooks/README.md](notebooks/README.md)). Each run saves its best checkpoint as `checkpoints/<model>-epoch=NN-val_auroc=0.xxx.ckpt`, together with the config it was trained with. Metrics go to W&B when `WANDB_API_KEY` is set, and to CSV files in `logs/` otherwise.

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

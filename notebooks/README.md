# Notebooks

| Notebook | What it does |
| --- | --- |
| [`kaggle_train.ipynb`](kaggle_train.ipynb) | Trains and evaluates all five models on free Kaggle GPUs, on the group-aware split in `data/split_groups.csv`. It produces the README's results table. |
| [`01_find_corrupted_images.ipynb`](01_find_corrupted_images.ipynb) | Scans the dataset for truncated or unreadable images and writes `data/corrupted_images_blacklist.csv`, which the data loader skips. The same scan as `python scripts/find_corrupted_images.py`. |
| [`eda.ipynb`](eda.ipynb) | Exploratory analysis: split sizes, class balance, sample images and image sizes. |

## Running `kaggle_train.ipynb` on Kaggle

1. Import the notebook on Kaggle (*Create → New Notebook*, then *File → Import Notebook*).
2. In the settings panel, choose *Accelerator: GPU T4 x2* and turn *Internet* on. Both need a phone-verified Kaggle account.
3. Click *+ Add Input* and add the dataset `bmadushanirodrigo/fracture-multi-region-x-ray-data`.
4. Click *Save Version → Save & Run All (Commit)*. The run takes 1–3 hours in the background.
5. In the saved version's *Output* tab, download `results.zip` and the checkpoint of the model with the best validation AUROC.

For a quick check of the setup, set `SMOKE_TEST = True` in the settings cell: one epoch on 64 images per split.

# Notebooks

| Notebook | What it does |
| --- | --- |
| [`train_all_models.ipynb`](train_all_models.ipynb) | Trains and evaluates all five models on a free Colab or Kaggle GPU, on the group-aware split in `data/split_groups.csv`. It produces the README's results table. |
| [`01_find_corrupted_images.ipynb`](01_find_corrupted_images.ipynb) | Scans the dataset for truncated or unreadable images and writes `data/corrupted_images_blacklist.csv`, which the data loader skips. The same scan as `python scripts/find_corrupted_images.py`. |
| [`eda.ipynb`](eda.ipynb) | Exploratory analysis: split sizes, class balance, sample images and image sizes. |

## Training on Google Colab

1. Open [`train_all_models.ipynb` in Colab](https://colab.research.google.com/github/nikolamilovic1/bone_fracture_image_classification/blob/main/notebooks/train_all_models.ipynb).
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*. When asked, allow the notebook to use your Google Drive.
4. Keep the tab open. The dataset is downloaded from Kaggle without an account, so no Kaggle login is needed.

The cheapest models run first, and DINOv2 runs last, because at its 518 px input it is the slowest by far (6 epochs, several minutes each). Everything takes about 2–3 hours on one T4.

Results and checkpoints are saved to `MyDrive/bone_fracture_results` as each model finishes. Free Colab can disconnect when idle or when its GPU quota runs out. In that case, reconnect and run all cells again: finished models are skipped. A model that was cut off starts over. To train everything again, for example after a change to the training code, first rename or delete `MyDrive/bone_fracture_results`.

If the Kaggle download fails, put the dataset zip at `MyDrive/bone_fracture_data.zip` and run again.

## Training on Kaggle

1. Import the notebook on Kaggle (*Create → New Notebook*, then *File → Import Notebook*).
2. In the settings panel, choose *Accelerator: GPU T4 x2* and turn *Internet* on. Both need a phone-verified Kaggle account.
3. Click *+ Add Input* and add the dataset `bmadushanirodrigo/fracture-multi-region-x-ray-data`.
4. Click *Save Version → Save & Run All (Commit)*. With two GPUs, DINOv2 trains on one while the other models train on the other.
5. In the saved version's *Output* tab, download `results.zip` and the checkpoint of the model with the best validation AUROC.

For a quick check of the setup on either platform, set `SMOKE_TEST = True` in the settings cell: one epoch on 64 images per split.

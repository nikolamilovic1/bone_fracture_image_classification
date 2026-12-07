import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, Subset

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Label -> accepted folder names. The Kaggle dataset names the negative class "not fractured" (with a space).
CLASS_DIRS = {0: ("not fractured", "not_fractured"), 1: ("fractured",)}
SPLITS = ("train", "val", "test")


def find_class_dir(split_dir: Path, names) -> Path:
    for name in names:
        if (split_dir / name).is_dir():
            return split_dir / name
    raise FileNotFoundError(f"{split_dir} has no class folder; expected one of: {', '.join(names)}")


def load_blacklist(blacklist_csv, dataset_root: Path) -> set:
    """Absolute paths of corrupted images. The CSV lists them relative to the dataset root."""
    rel_paths = pd.read_csv(blacklist_csv)["relative_path"]
    paths = set()
    for rel in rel_paths:
        path = dataset_root / rel
        paths.update({str(path), str(path.resolve())})
    log.info("Skipping %d corrupted images listed in %s", len(rel_paths), blacklist_csv)
    return paths


def read_split_manifest(manifest_csv, dataset_root: Path) -> dict:
    """Split -> [(absolute path, label)] from a manifest CSV with columns path, label, split (and optionally group).

    Paths in the manifest are relative to the dataset root, so the same file works locally and on Kaggle.
    Fails loudly on files that are missing under the root and on groups that span more than one split.
    """
    df = pd.read_csv(manifest_csv)
    missing_cols = {"path", "label", "split"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"{manifest_csv} lacks the column(s): {', '.join(sorted(missing_cols))}")
    unknown = set(df.split) - set(SPLITS)
    if unknown:
        raise ValueError(f"{manifest_csv} has unknown split names: {', '.join(sorted(map(str, unknown)))}")
    if not set(df.label) <= {0, 1}:
        raise ValueError(f"{manifest_csv}: labels must be 0 (not fractured) or 1 (fractured)")
    if df.path.duplicated().any():
        raise ValueError(f"{manifest_csv} lists a file more than once, e.g. {df.path[df.path.duplicated()].iloc[0]}")
    if "group" in df.columns:
        leaking = df.groupby("group").split.nunique()
        leaking = leaking[leaking > 1]
        if len(leaking):
            raise ValueError(f"{manifest_csv}: {len(leaking)} group(s) span more than one split, e.g. {leaking.index[0]}")

    root = Path(dataset_root)
    missing = [rel for rel in df.path if not (root / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(df)} files in {manifest_csv} are missing under {root}, e.g. {missing[0]}. "
            "Is data.data_dir the folder that holds train/, val/ and test/?"
        )
    splits = {}
    for split in SPLITS:
        rows = df[df.split == split]
        splits[split] = [(str(root / rel), int(label)) for rel, label in zip(rows.path, rows.label)]
        if len(rows):
            log.info("%s: %d images %s (from %s)", split, len(rows),
                     {CLASS_DIRS[k][0]: int(v) for k, v in rows.label.value_counts().sort_index().items()},
                     Path(manifest_csv).name)
    return splits


def read_manifest_groups(manifest_csv, dataset_root: Path) -> dict:
    """Absolute path -> group (X-ray) id, for the files of a manifest read with read_split_manifest."""
    df = pd.read_csv(manifest_csv)
    if "group" not in df.columns:
        raise ValueError(f"{manifest_csv} has no group column")
    root = Path(dataset_root)
    return {str(root / rel): int(group) for rel, group in zip(df.path, df.group)}


def least_augmented_per_group(items, groups) -> list:
    """One (path, label) per X-ray: the one closest to the original image.

    The dataset's augmentation chains name each copy after its source ("6-rotated1-rotated2 - Copy.jpg"),
    so fewer "rotated" and "copy" steps in the name mean closer to the original. Some chains no
    longer contain the original. Images missing from groups count as X-rays of their own.
    """
    def steps(path):
        name = Path(path).name.lower()
        return name.count("rotated"), name.count("copy"), len(name), name

    best = {}
    for path, label in items:
        group = groups.get(path, path)
        if group not in best or steps(path) < steps(best[group][0]):
            best[group] = (path, label)
    return list(best.values())


def dataset_items(dataset):
    """(path, label) per image in loader order, or None for datasets without files (fake data)."""
    if isinstance(dataset, Subset):
        items = dataset_items(dataset.dataset)
        return None if items is None else [items[i] for i in dataset.indices]
    return getattr(dataset, "items", None)


class ImageListDataset(Dataset):
    """Images given as (path, label) pairs."""

    def __init__(self, items, transform):
        self.items = list(items)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = np.array(Image.open(path).convert("RGB"))
        return self.transform(image=image)["image"], float(label)


class FolderBinaryDataset(ImageListDataset):
    """Images from <split>/fractured (label 1) and <split>/not fractured (label 0), minus blacklisted files."""

    def __init__(self, root, transform, blacklist_csv=None):
        split_dir = Path(root)
        blacklist = set()
        if blacklist_csv and Path(blacklist_csv).exists():
            blacklist = load_blacklist(blacklist_csv, split_dir.parent)

        items = []
        counts = {}
        for label, names in CLASS_DIRS.items():
            class_dir = find_class_dir(split_dir, names)
            found = [
                (str(path), label)
                for path in sorted(class_dir.rglob("*"))
                if path.suffix.lower() in IMAGE_SUFFIXES
                and str(path) not in blacklist
                and str(path.resolve()) not in blacklist
            ]
            if not found:
                raise ValueError(f"No images found in {class_dir}")
            counts[class_dir.name] = len(found)
            items.extend(found)
        log.info("%s: %d images %s", split_dir.name, len(items), counts)
        super().__init__(items, transform)

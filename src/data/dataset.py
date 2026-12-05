import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Label -> accepted folder names. The Kaggle dataset names the negative class "not fractured" (with a space).
CLASS_DIRS = {0: ("not fractured", "not_fractured"), 1: ("fractured",)}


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


class FolderBinaryDataset(Dataset):
    """Images from <split>/fractured (label 1) and <split>/not fractured (label 0), minus blacklisted files."""

    def __init__(self, root, transform, blacklist_csv=None):
        self.transform = transform
        split_dir = Path(root)
        blacklist = set()
        if blacklist_csv and Path(blacklist_csv).exists():
            blacklist = load_blacklist(blacklist_csv, split_dir.parent)

        self.items = []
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
            self.items.extend(found)
        log.info("%s: %d images %s", split_dir.name, len(self.items), counts)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = np.array(Image.open(path).convert("RGB"))
        return self.transform(image=image)["image"], float(label)

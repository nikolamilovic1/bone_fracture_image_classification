import logging
from pathlib import Path

import lightning as L
import torch
from hydra.utils import to_absolute_path
from torch.utils.data import DataLoader, Subset, TensorDataset

from ..models.timm_backbones import get_model_input_size
from .dataset import FolderBinaryDataset, ImageListDataset, load_blacklist, read_split_manifest
from .transforms import build_transforms

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
BLACKLIST_CSV = REPO_ROOT / "data" / "corrupted_images_blacklist.csv"


def fake_split(n, size):
    return TensorDataset(torch.randn(n, 3, size, size), torch.randint(0, 2, (n,)).float())


def limit(dataset, n, seed):
    """Random subset for quick runs. Images are listed class by class, so the first n would be one class."""
    if not n or n >= len(dataset):
        return dataset
    idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n]
    return Subset(dataset, idx.tolist())


class XrayDataModule(L.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.train = self.val = self.test = None

    def input_size(self) -> int:
        model = self.cfg.get("model")
        if model is not None and model.get("name"):
            return get_model_input_size(model.name)
        return self.cfg.data.img_size

    def setup(self, stage=None):
        size = self.input_size()
        log.info("Input size: %dx%d", size, size)
        data = self.cfg.data

        if data.use_fake:
            n = data.sample_limit or 128
            self.train, self.val, self.test = fake_split(n, size), fake_split(n // 4, size), fake_split(n // 8, size)
            return

        t_train, t_val = build_transforms(size)
        root = Path(to_absolute_path(data.data_dir))
        blacklist = BLACKLIST_CSV if BLACKLIST_CSV.exists() else None
        if blacklist is None:
            log.warning("No corrupted-image blacklist; create one with: python scripts/find_corrupted_images.py")
        seed = self.cfg.get("seed", 42)

        manifest = data.get("split_manifest")
        if manifest:
            # Group-aware split (scripts/make_group_split.py) instead of the published folders
            splits = read_split_manifest(Path(to_absolute_path(manifest)), root)
            skip = load_blacklist(blacklist, root) if blacklist else set()
            splits = {name: [item for item in items if item[0] not in skip] for name, items in splits.items()}
            if not (splits["train"] and splits["val"]):
                raise ValueError(f"{manifest} needs images in both the train and the val split")
            self.train = limit(ImageListDataset(splits["train"], t_train), data.sample_limit, seed)
            self.val = limit(ImageListDataset(splits["val"], t_val), data.sample_limit, seed)
            if splits["test"]:
                self.test = limit(ImageListDataset(splits["test"], t_val), data.sample_limit, seed)
            return

        self.train = limit(FolderBinaryDataset(root / "train", t_train, blacklist), data.sample_limit, seed)
        self.val = limit(FolderBinaryDataset(root / "val", t_val, blacklist), data.sample_limit, seed)
        test_dir = root / "test"
        if test_dir.is_dir():
            self.test = limit(FolderBinaryDataset(test_dir, t_val, blacklist), data.sample_limit, seed)

    def _loader(self, dataset, shuffle):
        workers = self.cfg.data.num_workers
        return DataLoader(
            dataset,
            batch_size=self.cfg.data.batch_size,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
        )

    def train_dataloader(self):
        return self._loader(self.train, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test, shuffle=False) if self.test is not None else None

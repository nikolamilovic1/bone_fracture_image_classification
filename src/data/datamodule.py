import logging
from pathlib import Path

import lightning as L
import torch
from hydra.utils import to_absolute_path
from lightning.fabric.utilities.seed import pl_worker_init_function
from torch.utils.data import DataLoader, Subset, TensorDataset, get_worker_info

from ..models.timm_backbones import get_model_input_size
from .dataset import (FolderBinaryDataset, ImageListDataset, dataset_items, load_blacklist, read_manifest_groups,
                      read_split_manifest)
from .transforms import build_transforms, model_transforms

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


def seed_worker(worker_id):
    """Seed a DataLoader worker, its augmentations included.

    albumentations keeps its own random generators, which Lightning's worker seeding doesn't
    touch. Forked workers would all start from the same copy, so every worker would apply the
    same sequence of random augmentations, and two runs with the same seed would differ.
    """
    pl_worker_init_function(worker_id)  # torch, numpy and random, as Lightning does by default
    info = get_worker_info()
    dataset = info.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    transform = getattr(dataset, "transform", None)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(info.seed % 2**32)  # differs per worker; reproducible from the global seed


class XrayDataModule(L.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.train = self.val = self.test = None
        self.groups = {}  # absolute path -> group (X-ray) id, from the split manifest

    def model_name(self):
        model = self.cfg.get("model")
        return model.name if model is not None and model.get("name") else None

    def input_size(self) -> int:
        name = self.model_name()
        return get_model_input_size(name) if name else self.cfg.data.img_size

    def setup(self, stage=None):
        size = self.input_size()
        log.info("Input size: %dx%d", size, size)
        data = self.cfg.data

        if data.use_fake:
            n = data.sample_limit or 128
            self.train, self.val, self.test = fake_split(n, size), fake_split(n // 4, size), fake_split(n // 8, size)
            return

        seed = self.cfg.get("seed", 42)
        name = self.model_name()
        t_train, t_val = model_transforms(name) if name else build_transforms(size)
        t_train.set_random_seed(seed)  # reproducible augmentation without workers; workers reseed in seed_worker
        root = Path(to_absolute_path(data.data_dir))
        blacklist = BLACKLIST_CSV if BLACKLIST_CSV.exists() else None
        if blacklist is None:
            log.warning("No corrupted-image blacklist; create one with: python scripts/find_corrupted_images.py")

        manifest = data.get("split_manifest")
        if manifest:
            # Group-aware split (scripts/make_group_split.py) instead of the published folders
            manifest = Path(to_absolute_path(manifest))
            splits = read_split_manifest(manifest, root)
            self.groups = read_manifest_groups(manifest, root)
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

    def groups_of(self, dataset):
        """Group (X-ray) id of each image, in loader order. Without a manifest, each image is its own group."""
        items = dataset_items(dataset)
        if items is None or not self.groups:
            return list(range(len(dataset)))
        return [self.groups[path] for path, _ in items]

    @property
    def val_groups(self):
        return None if self.val is None else self.groups_of(self.val)

    def _loader(self, dataset, shuffle):
        workers = self.cfg.data.num_workers
        return DataLoader(
            dataset,
            batch_size=self.cfg.data.batch_size,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
            worker_init_fn=seed_worker if workers > 0 else None,
        )

    def train_dataloader(self):
        return self._loader(self.train, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test, shuffle=False) if self.test is not None else None

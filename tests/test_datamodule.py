import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image

from src.data.datamodule import XrayDataModule

# Published folders: two images per class in every split
LAYOUT = {
    split: {"fractured": [f"{split}_f{i}.png" for i in range(2)], "not fractured": [f"{split}_n{i}.png" for i in range(2)]}
    for split in ("train", "val", "test")
}


@pytest.fixture
def dataset_root(tmp_path):
    root = tmp_path / "data"
    for split, classes in LAYOUT.items():
        for class_dir, names in classes.items():
            (root / split / class_dir).mkdir(parents=True)
            for i, name in enumerate(names):
                Image.fromarray(np.full((40, 30, 3), 20 * i, dtype=np.uint8)).save(root / split / class_dir / name)
    return root


def make_cfg(root, manifest=None):
    return OmegaConf.create({
        "seed": 0,
        "data": {
            "data_dir": str(root), "split_manifest": str(manifest) if manifest else None, "use_fake": False,
            "img_size": 32, "batch_size": 2, "num_workers": 0, "sample_limit": None,
        },
    })


def file_names(dataset):
    return sorted(path.rsplit("/", 1)[-1] for path, _ in dataset.items)


def write_manifest(path, rows):
    pd.DataFrame(rows, columns=["path", "label", "group", "split"]).to_csv(path, index=False)
    return path


def test_without_a_manifest_the_published_folders_are_used(dataset_root):
    dm = XrayDataModule(make_cfg(dataset_root))
    dm.setup()
    for split in ("train", "val", "test"):
        assert file_names(getattr(dm, split)) == sorted(sum(LAYOUT[split].values(), []))


def test_the_manifest_decides_which_split_an_image_is_in(dataset_root, tmp_path):
    manifest = write_manifest(tmp_path / "split.csv", [
        ("train/fractured/train_f0.png", 1, 0, "train"),
        ("train/not fractured/train_n0.png", 0, 1, "train"),
        ("val/fractured/val_f0.png", 1, 2, "train"),       # a published val image moved to train
        ("train/fractured/train_f1.png", 1, 3, "val"),     # a published train image moved to val
        ("test/not fractured/test_n0.png", 0, 4, "val"),
        ("test/fractured/test_f0.png", 1, 5, "test"),
        ("val/not fractured/val_n1.png", 0, 6, "test"),
    ])
    dm = XrayDataModule(make_cfg(dataset_root, manifest))
    dm.setup()

    assert file_names(dm.train) == ["train_f0.png", "train_n0.png", "val_f0.png"]
    assert file_names(dm.val) == ["test_n0.png", "train_f1.png"]
    assert file_names(dm.test) == ["test_f0.png", "val_n1.png"]
    assert dict((path.rsplit("/", 1)[-1], label) for path, label in dm.test.items) == {"test_f0.png": 1, "val_n1.png": 0}
    x, y = dm.test[0]
    assert tuple(x.shape) == (3, 32, 32)
    assert y in (0.0, 1.0)


def test_a_file_missing_from_the_dataset_is_an_error(dataset_root, tmp_path):
    manifest = write_manifest(tmp_path / "split.csv", [
        ("train/fractured/train_f0.png", 1, 0, "train"),
        ("train/fractured/not_there.png", 1, 1, "val"),
    ])
    with pytest.raises(FileNotFoundError, match="not_there.png"):
        XrayDataModule(make_cfg(dataset_root, manifest)).setup()


def test_a_group_in_two_splits_is_an_error(dataset_root, tmp_path):
    # The whole point of the manifest: an image and its copies never end up on both sides
    manifest = write_manifest(tmp_path / "split.csv", [
        ("train/fractured/train_f0.png", 1, 7, "train"),
        ("val/fractured/val_f0.png", 1, 7, "test"),
        ("train/not fractured/train_n0.png", 0, 8, "val"),
    ])
    with pytest.raises(ValueError, match="span more than one split"):
        XrayDataModule(make_cfg(dataset_root, manifest)).setup()


def test_an_unknown_split_name_is_an_error(dataset_root, tmp_path):
    manifest = write_manifest(tmp_path / "split.csv", [("train/fractured/train_f0.png", 1, 0, "validation")])
    with pytest.raises(ValueError, match="unknown split"):
        XrayDataModule(make_cfg(dataset_root, manifest)).setup()


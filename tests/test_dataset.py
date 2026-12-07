import numpy as np
import pytest
from PIL import Image

from src.data.dataset import FolderBinaryDataset, least_augmented_per_group
from src.data.transforms import build_transforms


def write_images(folder, n):
    folder.mkdir(parents=True)
    for i in range(n):
        Image.fromarray(np.full((32, 32, 3), i * 10, dtype=np.uint8)).save(folder / f"img{i}.png")


@pytest.fixture
def transform():
    return build_transforms(32)[1]


@pytest.mark.parametrize("negative_dir", ["not fractured", "not_fractured"])
def test_loads_both_classes(tmp_path, transform, negative_dir):
    write_images(tmp_path / "train" / "fractured", 3)
    write_images(tmp_path / "train" / negative_dir, 2)
    ds = FolderBinaryDataset(tmp_path / "train", transform)
    assert sorted(label for _, label in ds.items) == [0, 0, 1, 1, 1]
    x, y = ds[0]
    assert tuple(x.shape) == (3, 32, 32)
    assert y in (0.0, 1.0)


def test_missing_class_folder_is_an_error(tmp_path, transform):
    # Before the fix, a misnamed folder was skipped silently and the model trained on one class
    write_images(tmp_path / "train" / "fractured", 3)
    with pytest.raises(FileNotFoundError, match="not fractured"):
        FolderBinaryDataset(tmp_path / "train", transform)


def test_blacklisted_images_are_skipped(tmp_path, transform):
    write_images(tmp_path / "train" / "fractured", 3)
    write_images(tmp_path / "train" / "not fractured", 2)
    blacklist = tmp_path / "blacklist.csv"
    blacklist.write_text("relative_path\ntrain/fractured/img0.png\n")
    ds = FolderBinaryDataset(tmp_path / "train", transform, blacklist_csv=blacklist)
    assert len(ds) == 4
    assert str(tmp_path / "train" / "fractured" / "img0.png") not in {path for path, _ in ds.items}


def test_one_image_per_xray_the_closest_to_the_original():
    items = [("test/fractured/6-rotated1 - Copy.jpg", 1), ("test/fractured/6 (2).jpg", 1), ("test/fractured/6.jpg", 1),
             ("test/fractured/6-rotated1.jpg", 1),
             ("test/fractured/4-rotated1-rotated2.jpg", 1), ("test/fractured/4-rotated2.jpg", 1),  # no original left
             ("test/not fractured/9.jpg", 0)]  # not in the manifest: an X-ray of its own
    groups = {path: 16 for path, _ in items[:4]} | {path: 14 for path, _ in items[4:6]}
    picked = least_augmented_per_group(items, groups)
    assert sorted(picked) == [("test/fractured/4-rotated2.jpg", 1), ("test/fractured/6.jpg", 1),
                              ("test/not fractured/9.jpg", 0)]

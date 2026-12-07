import numpy as np
import pandas as pd
from PIL import Image

from demo.app import example_images


def test_examples_come_from_the_test_split_one_per_xray(tmp_path):
    rows = []
    for split, label, group, copies in [("train", 1, 0, 2), ("test", 1, 1, 3), ("test", 1, 2, 1), ("test", 0, 3, 4),
                                        ("test", 0, 4, 1), ("val", 0, 5, 2)]:
        folder = tmp_path / "train" / ("fractured" if label else "not fractured")  # published folders are mixed
        folder.mkdir(parents=True, exist_ok=True)
        for copy in range(copies):
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / f"g{group}_{copy}.png")
            rows.append((f"train/{folder.name}/g{group}_{copy}.png", label, group, split))
    manifest = tmp_path / "split.csv"
    pd.DataFrame(rows, columns=["path", "label", "group", "split"]).to_csv(manifest, index=False)

    examples = example_images(tmp_path, manifest, n_normal=5, n_fractured=5)
    names = sorted(name.rsplit("/", 1)[-1].split("_")[0] for name in examples)
    assert names == ["g1", "g2", "g3", "g4"]  # test X-rays only, each once


def test_no_examples_without_the_dataset(tmp_path):
    assert example_images(tmp_path / "missing", tmp_path / "no_manifest.csv") == []

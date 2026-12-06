from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from hydra import compose, initialize_config_dir

from scripts.train import train
from src.systems.checkpoint import find_best_checkpoint, load_classifier

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def fake_data_cfg(*overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=[
            "model=custom_baseline", "data.use_fake=true", "data.batch_size=8", "data.num_workers=0", *overrides,
        ])


def test_training_saves_a_checkpoint_that_loads_back(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # checkpoints/ and logs/ go to a temporary folder
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg = fake_data_cfg("data.sample_limit=32", "train.max_epochs=1")
    train(cfg)

    best = find_best_checkpoint(tmp_path / "checkpoints")
    assert best.parent == tmp_path / "checkpoints"  # no stray sub-folder from the "/" in val/auroc_xray
    assert best.name.startswith("custom_baseline-epoch=00-val_auroc_xray=")

    module, model_cfg = load_classifier(best)  # rebuilds the architecture from the stored config
    assert model_cfg.name == "custom_baseline"
    assert not module.training


def test_the_kept_checkpoint_is_the_epoch_with_the_highest_val_auroc(tmp_path, monkeypatch):
    # A higher AUROC is better: the checkpoint must not keep the lowest one. Fake data has no
    # groups, so every image is its own X-ray and val/auroc_xray equals the image-level val/auroc.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    train(fake_data_cfg("data.sample_limit=128", "train.max_epochs=4"))

    [csv] = tmp_path.glob("logs/run/version_*/metrics.csv")
    val = pd.read_csv(csv).dropna(subset=["val/auroc_xray"]).reset_index(drop=True)
    assert len(val) == 4  # no early stopping by default: the one-cycle schedule runs to the end
    assert val["val/auroc_xray"].tolist() == pytest.approx(val["val/auroc"].tolist())
    assert val["val/auroc_xray"].idxmax() != val["val/auroc_xray"].idxmin()  # otherwise this test proves nothing
    best = val.loc[val["val/auroc_xray"].idxmax()]
    [kept] = (tmp_path / "checkpoints").glob("*.ckpt")
    assert kept.name == f"custom_baseline-epoch={int(best.epoch):02d}-val_auroc_xray={best['val/auroc_xray']:.3f}.ckpt"


def write_manifest_dataset(root, groups_per_split):
    """Tiny images in the published layout plus a manifest; groups_per_split: split -> [(label, n copies)]."""
    rows, group = [], 0
    rng = np.random.default_rng(0)
    for split, groups in groups_per_split.items():
        for label, copies in groups:
            folder = root / "train" / ("fractured" if label else "not fractured")
            folder.mkdir(parents=True, exist_ok=True)
            base = rng.integers(0, 255, (24, 24, 3), dtype=np.uint8)
            for copy in range(copies):
                name = f"g{group}_{copy}.png"
                Image.fromarray(np.roll(base, copy, axis=0)).save(folder / name)
                rows.append((f"train/{folder.name}/{name}", label, group, split))
            group += 1
    manifest = root / "split.csv"
    pd.DataFrame(rows, columns=["path", "label", "group", "split"]).to_csv(manifest, index=False)
    return manifest


def test_with_a_manifest_the_checkpoint_is_picked_by_auroc_over_xrays(tmp_path, monkeypatch):
    data = tmp_path / "data"
    manifest = write_manifest_dataset(data, {
        "train": [(1, 3), (0, 3), (1, 1), (0, 1)],
        "val": [(1, 6), (0, 1), (1, 1), (0, 5), (1, 2), (0, 1)],  # copies make image and X-ray AUROC differ
    })
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    train(fake_data_cfg("data.use_fake=false", f"data.data_dir={data}", f"data.split_manifest={manifest}",
                        "data.batch_size=4", "train.max_epochs=3"))

    [csv] = tmp_path.glob("logs/run/version_*/metrics.csv")
    val = pd.read_csv(csv).dropna(subset=["val/auroc_xray"]).reset_index(drop=True)
    assert len(val) == 3
    best = val.loc[val["val/auroc_xray"].idxmax()]
    [kept] = (tmp_path / "checkpoints").glob("*.ckpt")
    assert kept.name == f"custom_baseline-epoch={int(best.epoch):02d}-val_auroc_xray={best['val/auroc_xray']:.3f}.ckpt"

import json
from pathlib import Path

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from PIL import Image

from scripts.evaluate import main as evaluate
from scripts.train import train
from src.systems.checkpoint import find_best_checkpoint

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def config(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=overrides)


def test_evaluation_on_a_manifest_split_saves_one_prediction_per_test_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # checkpoints/ and logs/ go to a temporary folder
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    train(config(["model=custom_baseline", "data.use_fake=true", "data.sample_limit=16", "data.batch_size=8",
                  "data.num_workers=0", "train.max_epochs=1"]))
    checkpoint = find_best_checkpoint(tmp_path / "checkpoints")

    root = tmp_path / "dataset"
    rows = []
    for i, (split, class_dir, label) in enumerate([
        ("train", "fractured", 1), ("train", "not fractured", 0), ("val", "fractured", 1),
        ("val", "not fractured", 0), ("test", "fractured", 1), ("test", "not fractured", 0), ("test", "fractured", 1),
    ]):
        folder = root / "train" / class_dir  # all files in one published split; the manifest reassigns them
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((40, 30, 3), 30 * i, dtype=np.uint8)).save(folder / f"{i}.png")
        rows.append((f"train/{class_dir}/{i}.png", label, i, split))
    manifest = tmp_path / "split.csv"
    pd.DataFrame(rows, columns=["path", "label", "group", "split"]).to_csv(manifest, index=False)

    out = tmp_path / "results"
    evaluate(config([
        f"checkpoint_path='{checkpoint}'",  # quoted: the file name contains "="
        f"data.data_dir={root}", f"data.split_manifest={manifest}", "data.num_workers=0", "data.batch_size=2",
        "log_to_wandb=false", f"eval_output_dir={out}",
    ]))

    predictions = pd.read_csv(out / "test_predictions.csv")
    assert predictions.path.tolist() == [path for path, _, _, split in rows if split == "test"]  # manifest order
    assert predictions.label.tolist() == [1, 0, 1]
    assert predictions.prob.between(0, 1).all()
    results = json.loads((out / "test_results.json").read_text())
    assert results["test_images"] == 3
    assert results["model"] == "custom_baseline"
    assert 0 <= results["test/auroc"] <= 1

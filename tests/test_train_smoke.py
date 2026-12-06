from pathlib import Path

import pandas as pd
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
    assert best.parent == tmp_path / "checkpoints"  # no stray sub-folder from the "/" in val/auroc
    assert best.name.startswith("custom_baseline-epoch=00-val_auroc=")

    module, model_cfg = load_classifier(best)  # rebuilds the architecture from the stored config
    assert model_cfg.name == "custom_baseline"
    assert not module.training


def test_the_kept_checkpoint_is_the_epoch_with_the_highest_val_auroc(tmp_path, monkeypatch):
    # A higher val/auroc is better: the checkpoint and early stopping must not keep the lowest one
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    train(fake_data_cfg("data.sample_limit=128", "train.max_epochs=4", "train.early_stop_patience=10"))

    [csv] = tmp_path.glob("logs/run/version_*/metrics.csv")
    val = pd.read_csv(csv).dropna(subset=["val/auroc"]).reset_index(drop=True)
    assert len(val) == 4
    assert val["val/auroc"].idxmax() != val["val/auroc"].idxmin()  # otherwise this test proves nothing
    best = val.loc[val["val/auroc"].idxmax()]
    [kept] = (tmp_path / "checkpoints").glob("*.ckpt")
    assert kept.name == f"custom_baseline-epoch={int(best.epoch):02d}-val_auroc={best['val/auroc']:.3f}.ckpt"

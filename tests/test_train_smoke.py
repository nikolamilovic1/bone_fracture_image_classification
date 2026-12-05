from pathlib import Path

from hydra import compose, initialize_config_dir

from scripts.train import train
from src.systems.checkpoint import find_best_checkpoint, load_classifier

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_training_saves_a_checkpoint_that_loads_back(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # checkpoints/ and logs/ go to a temporary folder
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                "model=custom_baseline",
                "data.use_fake=true",
                "data.sample_limit=32",
                "data.batch_size=8",
                "data.num_workers=0",
                "train.max_epochs=1",
            ],
        )
    train(cfg)

    best = find_best_checkpoint(tmp_path / "checkpoints")
    assert best.parent == tmp_path / "checkpoints"  # no stray sub-folder from the "/" in val/auroc
    assert best.name.startswith("custom_baseline-epoch=00-val_auroc=")

    module, model_cfg = load_classifier(best)  # rebuilds the architecture from the stored config
    assert model_cfg.name == "custom_baseline"
    assert not module.training

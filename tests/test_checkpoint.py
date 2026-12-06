import os

from src.systems.checkpoint import checkpoint_score, find_best_checkpoint


def test_checkpoint_score_is_read_from_the_file_name():
    assert checkpoint_score("resnet50-epoch=07-val_auroc_xray=0.912.ckpt") == 0.912  # per X-ray (current)
    assert checkpoint_score("resnet50-epoch=07-val_auroc=0.952.ckpt") == 0.952  # per image (older runs)
    assert checkpoint_score("last.ckpt") is None


def test_best_checkpoint_is_the_highest_auroc_not_the_newest(tmp_path):
    best = tmp_path / "vit_small_patch16_224-epoch=03-val_auroc=0.961.ckpt"
    newer = tmp_path / "resnet50-epoch=09-val_auroc=0.940.ckpt"
    for i, path in enumerate([best, newer]):
        path.write_bytes(b"")
        os.utime(path, (1_000_000 + i, 1_000_000 + i))  # `newer` gets the later modification time
    assert find_best_checkpoint(tmp_path) == best

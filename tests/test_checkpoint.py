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


def test_per_xray_scores_rank_above_per_image_scores_from_any_sub_folder(tmp_path):
    # checkpoints/legacy/ holds a run on the leaky published split: its per-image val AUROC is inflated
    (tmp_path / "legacy").mkdir()
    (tmp_path / "legacy" / "epoch=0-val_auroc=0.999.ckpt").write_bytes(b"")
    (tmp_path / "colab_run").mkdir()
    current = tmp_path / "colab_run" / "resnet50-epoch=12-val_auroc_xray=0.912.ckpt"
    current.write_bytes(b"")
    assert find_best_checkpoint(tmp_path) == current


def test_a_tie_goes_to_the_smallest_file_with_a_warning(tmp_path, caplog):
    large = tmp_path / "vit_base_patch14_dinov2-epoch=11-val_auroc_xray=0.992.ckpt"  # first by name
    small = tmp_path / "vit_small_patch16_224-epoch=11-val_auroc_xray=0.992.ckpt"
    large.write_bytes(b"x" * 400)
    small.write_bytes(b"x" * 100)
    (tmp_path / "resnet50-epoch=02-val_auroc_xray=0.977.ckpt").write_bytes(b"")
    with caplog.at_level("WARNING"):
        assert find_best_checkpoint(tmp_path) == small
    assert "2 checkpoints share the best validation AUROC" in caplog.text

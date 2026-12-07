import numpy as np
import torch
from torchmetrics.functional.classification import (
    binary_auroc, binary_average_precision, binary_f1_score, binary_matthews_corrcoef, binary_recall,
    binary_specificity,
)

from scripts.summarize_results import all_metrics, group_bootstrap


def test_metrics_match_torchmetrics_also_with_tied_scores():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    scores = np.round(np.clip(labels * 0.3 + rng.normal(0.35, 0.25, 300), 0, 1), 2)  # rounding creates ties
    ours = all_metrics(labels, scores)
    p, y = torch.tensor(scores), torch.tensor(labels)
    reference = {
        "auroc": binary_auroc(p, y), "auprc": binary_average_precision(p, y), "recall": binary_recall(p, y),
        "specificity": binary_specificity(p, y), "f1": binary_f1_score(p, y), "mcc": binary_matthews_corrcoef(p, y),
    }
    for name, value in reference.items():
        assert abs(ours[name] - float(value)) < 1e-6, name


def test_the_bootstrap_resamples_whole_groups():
    # Two groups per class; each group's images all get the same score
    labels = np.array([1] * 6 + [0] * 6)
    groups = np.repeat([0, 1, 2, 3], 3)
    scores = np.repeat([0.9, 0.4, 0.6, 0.1], 3)
    boot = group_bootstrap(labels, scores, groups, n=300)
    # Resampling groups gives only these AUROCs; resampling single images would give others, e.g. 2/3
    assert set(np.round(boot.auroc, 6)) <= {0.0, 0.5, 0.75, 1.0}
    assert boot.auroc.min() < 1.0 == boot.auroc.max()


def test_mcc_is_zero_when_every_prediction_is_one_class(tmp_path):
    # Torchmetrics then returns a tiny nonzero MCC; the table must show the conventional 0
    import json

    import pandas as pd

    from scripts.summarize_results import summarize

    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"path": list("abcd"), "label": [0, 1, 0, 1], "prob": [0.9, 0.8, 0.7, 0.95]}).to_csv(
        run / "test_predictions.csv", index=False)
    (run / "test_results.json").write_text(json.dumps({"test/mcc": 0.0244, "test/recall": 1.0}))
    row = summarize(run, manifest=None, n_bootstrap=10)
    assert row["mcc"] == 0
    assert row["recall"] == 1.0


def write_run(folder, rows, manifest_path=None, val=None):
    """A run folder like the notebook writes; rows: (path, label, prob), val: (val/auroc_xray, val/loss) per epoch."""
    import json

    import pandas as pd

    folder.mkdir(parents=True)
    pd.DataFrame(rows, columns=["path", "label", "prob"]).to_csv(folder / "test_predictions.csv", index=False)
    (folder / "test_results.json").write_text(json.dumps({"split_manifest": manifest_path}))
    if val:
        pd.DataFrame([(epoch, *metrics) for epoch, metrics in enumerate(val)],
                     columns=["epoch", "val/auroc_xray", "val/loss"]).to_csv(folder / "train_metrics.csv", index=False)
    return folder


def test_the_main_table_scores_each_xray_once(tmp_path):
    import pandas as pd

    from scripts.summarize_results import auroc, summarize

    # X-ray 0 (fractured) has 8 copies scored low; the other X-rays are single images
    rows = [(f"x0_{i}.png", 1, 0.2) for i in range(8)] + [
        ("x1.png", 1, 0.9), ("x2.png", 1, 0.7), ("x3.png", 0, 0.3), ("x4.png", 0, 0.6), ("x5.png", 0, 0.1)]
    manifest = pd.DataFrame({"path": [r[0] for r in rows], "group": [0] * 8 + [1, 2, 3, 4, 5]})
    row = summarize(write_run(tmp_path / "run", rows, "split.csv"), manifest, n_bootstrap=200)

    expected = auroc(pd.Series([1, 1, 1, 0, 0, 0]).to_numpy(), pd.Series([0.2, 0.9, 0.7, 0.3, 0.6, 0.1]).to_numpy())
    assert row["X-rays"] == 6 and row["fractured X-rays"] == 3
    assert row["xray auroc"] == expected  # 7/9: the 8 copies count once
    assert row["auroc"] < row["xray auroc"]  # per image, X-ray 0's copies dominate
    assert row["xray auroc low"] <= row["xray auroc"] <= row["xray auroc high"]


def test_paired_differences_use_the_same_resamples(tmp_path):
    import pandas as pd
    import pytest

    from scripts.summarize_results import paired_differences

    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    reference = pd.DataFrame({"label": labels, "prob": [0.9, 0.4, 0.7, 0.3, 0.5, 0.2, 0.6, 0.1]})
    better = reference.assign(prob=[0.9, 0.8, 0.7, 0.6, 0.5, 0.2, 0.3, 0.1])
    diffs = paired_differences({"ref": reference, "copy": reference.copy(), "better": better}, "ref", 300)
    d = diffs.set_index("run")
    assert (d.loc[["ref", "copy"], ["difference", "low", "high"]] == 0).all().all()  # identical scores: exactly 0
    assert d.loc["better", "difference"] > 0 and d.loc["better", "low"] >= 0

    with pytest.raises(ValueError, match="same X-rays"):
        paired_differences({"ref": reference, "other": reference.iloc[:6]}, "ref", 10)


def test_image_size_alone_is_scored_as_a_classifier(tmp_path):
    import numpy as np
    import pandas as pd
    import pytest
    from PIL import Image

    from scripts.summarize_results import confound_checks

    def image(name, size):
        Image.fromarray(np.zeros((size[1], size[0], 3), dtype=np.uint8)).save(tmp_path / name)
        return name

    # Fractured: two originals and one 224-px family. Not fractured: two 224-px families and one original.
    rows = [(image("f1.png", (300, 200)), 1, 0.9, 1), (image("f2.png", (500, 400)), 1, 0.6, 2),
            (image("f3a.png", (224, 224)), 1, 0.4, 3), (image("f3b.png", (224, 224)), 1, 0.6, 3),
            (image("n1a.png", (224, 224)), 0, 0.2, 4), (image("n1b.png", (224, 224)), 0, 0.4, 4),
            (image("n2.png", (224, 224)), 0, 0.7, 5), (image("n3.png", (640, 480)), 0, 0.8, 6)]
    pred = pd.DataFrame(rows, columns=["path", "label", "prob", "group"])
    out = confound_checks(pred, tmp_path)
    assert out["size-only auroc"] == pytest.approx(6 / 9)  # originals score 1, 224-px copies 0, ties count half
    assert out["original X-rays"] == "2 fractured / 1 not"
    assert out["auroc per X-ray, original only"] == 0.5  # 0.9 and 0.6 against 0.8
    assert out["auroc per X-ray, 224 px only"] == 0.5  # 0.5 against 0.3 and 0.7


def test_main_pairs_only_the_runs_on_the_split_manifest(tmp_path, monkeypatch, capsys):
    import sys

    import pandas as pd

    from scripts import summarize_results

    rows = [("a0.png", 1, 0.8), ("a1.png", 1, 0.7), ("b.png", 1, 0.4), ("c.png", 0, 0.3), ("d0.png", 0, 0.6), ("d1.png", 0, 0.5)]
    groups = {"a0.png": 0, "a1.png": 0, "b.png": 1, "c.png": 2, "d0.png": 3, "d1.png": 3}
    results = tmp_path / "results"
    write_run(results / "model_a", rows, "split.csv")
    write_run(results / "model_b", [(p, y, 1 - s) for p, y, s in rows], "split.csv")
    write_run(results / "leaky", [("e.png", 1, 0.9), ("f.png", 0, 0.1)])  # published split: other images
    pd.DataFrame({"path": list(groups) + ["e.png", "f.png"], "group": list(groups.values()) + [4, 5]}).to_csv(
        tmp_path / "split.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(results), "--manifest", str(tmp_path / "split.csv"),
                                      "--data-dir", str(tmp_path / "no_data"), "--bootstrap", "50"])
    assert summarize_results.main() == 0

    out = capsys.readouterr().out
    assert "Difference in test AUROC per X-ray to model_a" in out  # neither run logged val AUROC: picked on test
    assert "| model_b |" in out and "| leaky | 2 (1 fractured)" in out
    paired = out.split("## Difference in test AUROC per X-ray")[1]
    assert "| model_b | " in paired and "| model_a |" not in paired  # the reference isn't compared with itself
    summary = pd.read_csv(results / "summary_with_ci.csv").set_index("run")
    assert pd.isna(summary.loc["leaky", "vs model_a: difference"])  # tested on other X-rays: not paired


def test_a_tie_on_validation_goes_to_the_lower_validation_loss(tmp_path, monkeypatch, capsys):
    import sys

    import pandas as pd

    from scripts import summarize_results

    rows = [("a.png", 1, 0.9), ("b.png", 1, 0.6), ("c.png", 0, 0.3), ("d.png", 0, 0.7)]
    results = tmp_path / "results"
    # Tied on val AUROC per X-ray. The kept checkpoint is the first best epoch, so a_large's loss is 0.9, not 0.7
    write_run(results / "a_large", rows, "split.csv", val=[(0.99, 0.9), (0.99, 0.7)])
    write_run(results / "b_small", [(p, y, 1 - s) for p, y, s in rows], "split.csv", val=[(0.95, 0.5), (0.99, 0.8)])
    write_run(results / "c_other", rows, "split.csv", val=[(0.98, 0.1)])
    pd.DataFrame({"path": [r[0] for r in rows], "group": range(len(rows))}).to_csv(tmp_path / "split.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(results), "--manifest", str(tmp_path / "split.csv"),
                                      "--data-dir", str(tmp_path / "no_data"), "--bootstrap", "20"])
    assert summarize_results.main() == 0

    out = capsys.readouterr().out
    assert ("Difference in test AUROC per X-ray to b_small (picked by best validation AUROC per X-ray; tied with "
            "a_large, so the lower validation loss decided)") in out
    summary = pd.read_csv(results / "summary_with_ci.csv").set_index("run")
    assert summary.loc["a_large", "val loss at that epoch"] == 0.9


def test_reference_runs_can_be_given(tmp_path, monkeypatch, capsys):
    import sys

    import pandas as pd
    import pytest

    from scripts import summarize_results

    rows = [("a.png", 1, 0.9), ("b.png", 1, 0.6), ("c.png", 0, 0.3), ("d.png", 0, 0.7)]
    results = tmp_path / "results"
    write_run(results / "picked", rows, "split.csv", val=[(0.99, 0.5)])
    write_run(results / "baseline", [(p, y, 1 - s) for p, y, s in rows], "split.csv", val=[(0.90, 0.5)])
    pd.DataFrame({"path": [r[0] for r in rows], "group": range(len(rows))}).to_csv(tmp_path / "split.csv", index=False)
    argv = ["summarize_results.py", str(results), "--manifest", str(tmp_path / "split.csv"),
            "--data-dir", str(tmp_path / "no_data"), "--bootstrap", "20", "--reference"]

    monkeypatch.setattr(sys, "argv", argv + ["picked", "baseline"])
    assert summarize_results.main() == 0
    out = capsys.readouterr().out
    assert "to picked (picked by best validation AUROC per X-ray)" in out
    assert "to baseline (given with --reference)" in out
    summary = pd.read_csv(results / "summary_with_ci.csv").set_index("run")
    assert summary.loc["picked", "vs baseline: difference"] == -summary.loc["baseline", "vs picked: difference"]

    monkeypatch.setattr(sys, "argv", argv + ["missing"])
    with pytest.raises(SystemExit, match="--reference missing: no such run"):
        summarize_results.main()

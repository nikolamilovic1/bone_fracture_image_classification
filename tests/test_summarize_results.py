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

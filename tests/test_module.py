import numpy as np
import pandas as pd
import pytest
import torch

from scripts.summarize_results import auroc
from src.systems.module import xray_auroc


def test_xray_auroc_counts_each_xray_once():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(12), [50, 1, 1, 30, 2, 1, 1, 1, 40, 3, 1, 2])
    labels = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1])[groups]
    probs = rng.random(len(groups))
    per_xray = pd.DataFrame({"g": groups, "y": labels, "p": probs}).groupby("g").agg(y=("y", "first"), p=("p", "mean"))

    got = float(xray_auroc(torch.tensor(probs, dtype=torch.float32), torch.tensor(labels), torch.tensor(groups)))
    assert got == pytest.approx(auroc(per_xray.y.to_numpy(), per_xray.p.to_numpy()), abs=1e-6)
    assert got != pytest.approx(auroc(labels, probs), abs=1e-3)  # per image, the three big groups dominate


def test_xray_auroc_rejects_a_group_with_both_labels():
    with pytest.raises(ValueError, match="both labels"):
        xray_auroc(torch.tensor([0.2, 0.8, 0.5]), torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1]))

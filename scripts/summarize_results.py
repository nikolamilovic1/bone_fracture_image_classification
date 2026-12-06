#!/usr/bin/env python3
"""Results table with confidence intervals, from the outputs of scripts/evaluate.py.

    python scripts/summarize_results.py path/to/results [--manifest data/split_groups.csv]

Expects one folder per run, each with test_results.json and test_predictions.csv (what
notebooks/train_all_models.ipynb produces). Most test images are augmented copies of a few dozen
X-rays, so images are not independent samples: the 95% intervals come from a bootstrap that
resamples whole groups (distinct X-rays) from the split manifest, not single images.
Also reports AUROC per X-ray: the mean probability over a group's images, one score per group.
Prints a Markdown table and writes summary_with_ci.csv next to the runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS = ["auroc", "auprc", "recall", "specificity", "mcc", "f1"]


def auroc(labels, scores):
    """Probability that a random positive scores above a random negative (ties count half)."""
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # average rank of tied scores
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auprc(labels, scores):
    """Average precision: precision at each distinct threshold, weighted by the recall gained there."""
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    last = np.r_[np.nonzero(np.diff(scores))[0], len(scores) - 1]  # last index of each distinct score
    tp = np.cumsum(labels)[last]
    precision = tp / (last + 1)
    recall_gain = np.diff(np.r_[0, tp]) / labels.sum()
    return float((precision * recall_gain).sum())


def threshold_metrics(labels, scores, threshold=0.5):
    pred = scores > threshold  # strictly greater, as in torchmetrics (and so in scripts/evaluate.py)
    tp, fp = np.sum(pred & (labels == 1)), np.sum(pred & (labels == 0))
    fn, tn = np.sum(~pred & (labels == 1)), np.sum(~pred & (labels == 0))
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {
        "recall": recall,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
    }


def all_metrics(labels, scores):
    return {"auroc": auroc(labels, scores), "auprc": auprc(labels, scores), **threshold_metrics(labels, scores)}


def group_bootstrap(labels, scores, groups, n=2000, seed=0):
    """Metrics on `n` resamples of whole groups, drawn separately per class so both classes stay present."""
    rng = np.random.default_rng(seed)
    members = pd.Series(np.arange(len(groups))).groupby(groups).apply(np.array)
    group_label = pd.Series(labels).groupby(groups).first()
    by_class = [group_label.index[group_label == lab].to_numpy() for lab in (0, 1)]
    samples = []
    for _ in range(n):
        picked = np.concatenate([rng.choice(ids, len(ids)) for ids in by_class])
        idx = np.concatenate(members.loc[picked].to_numpy())
        samples.append(all_metrics(labels[idx], scores[idx]))
    return pd.DataFrame(samples)


def summarize(run_dir, manifest, n_bootstrap):
    result = json.loads((run_dir / "test_results.json").read_text())
    pred = pd.read_csv(run_dir / "test_predictions.csv")
    labels, scores = pred.label.to_numpy(), pred.prob.to_numpy()
    row = {"run": run_dir.name, "model": result.get("model"), "test images": len(pred)}
    computed = all_metrics(labels, scores)
    one_class = len(np.unique(scores > 0.5)) == 1  # MCC is undefined; torchmetrics then returns a tiny value
    for name in METRICS:
        logged = result.get(f"test/{name}")
        if logged is not None and abs(logged - computed[name]) > 2e-3 and not (name == "mcc" and one_class):
            raise ValueError(f"{run_dir.name}: {name} from predictions ({computed[name]:.4f}) "
                             f"differs from the logged value ({logged:.4f})")
        # Torchmetrics returns a tiny nonzero MCC when every prediction is one class; MCC is then 0 by convention
        row[name] = computed[name] if logged is None or (name == "mcc" and one_class) else logged

    if result.get("split_manifest") and manifest is not None:
        groups = pred.path.map(manifest.set_index("path").group)
        if groups.isna().any():
            raise ValueError(f"{run_dir.name}: {groups.isna().sum()} predicted images are not in the manifest")
        groups = groups.astype(int).to_numpy()
        row["X-rays"] = len(np.unique(groups))
        boot = group_bootstrap(labels, scores, groups, n_bootstrap)
        for name in METRICS:
            row[f"{name} low"], row[f"{name} high"] = boot[name].quantile([0.025, 0.975])
        per_xray = pred.assign(group=groups).groupby("group").agg(label=("label", "first"), prob=("prob", "mean"))
        row["auroc per X-ray"] = auroc(per_xray.label.to_numpy(), per_xray.prob.to_numpy())
    return row


def markdown(df):
    def cell(row, name):
        value = f"{row[name]:.3f}"
        if f"{name} low" in row and pd.notna(row[f"{name} low"]):
            value += f" ({row[f'{name} low']:.2f}–{row[f'{name} high']:.2f})"
        return value

    titles = {"auroc": "AUROC", "auprc": "AUPRC", "recall": "Recall", "specificity": "Specificity", "mcc": "MCC", "f1": "F1"}
    header = ["Run", "Test images (X-rays)"] + [titles[name] for name in METRICS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, row in df.iterrows():
        xrays = f" ({int(row['X-rays'])})" if "X-rays" in row and pd.notna(row["X-rays"]) else ""
        lines.append("| " + " | ".join([row["run"], f"{row['test images']}{xrays}"] + [cell(row, m) for m in METRICS]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="folder with one sub-folder per run")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "split_groups.csv")
    parser.add_argument("--bootstrap", type=int, default=2000, help="number of bootstrap resamples")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest) if args.manifest.exists() else None
    runs = sorted(p.parent for p in args.results.glob("*/test_predictions.csv"))
    if not runs:
        raise SystemExit(f"No runs with test_predictions.csv in {args.results}")
    df = pd.DataFrame([summarize(run, manifest, args.bootstrap) for run in runs])
    df.to_csv(args.results / "summary_with_ci.csv", index=False)
    print(markdown(df))
    if "auroc per X-ray" in df:
        print("\nAUROC per X-ray (mean probability over each group's images):")
        for _, row in df.dropna(subset=["auroc per X-ray"]).iterrows():
            print(f"  {row['run']:28s} {row['auroc per X-ray']:.3f}  ({int(row['X-rays'])} X-rays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

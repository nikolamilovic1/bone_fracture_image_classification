#!/usr/bin/env python3
"""Results tables with confidence intervals, from the outputs of scripts/evaluate.py.

    python scripts/summarize_results.py path/to/results [--manifest data/split_groups.csv] [--data-dir DIR]
        [--reference RUN [RUN ...]]

Expects one folder per run, each with test_results.json and test_predictions.csv (what
notebooks/train_all_models.ipynb produces).

Most test images are augmented copies of a few X-rays: 90% of the group-aware test images come
from 10 of its 63 X-rays. So the main table scores X-rays, not images. An X-ray's score is the
mean probability over its images, and the 95% intervals come from a bootstrap over X-rays, drawn
separately per class. The second table has the image-level metrics, with intervals from a
bootstrap that resamples whole X-rays (groups in the split manifest), never single images.
Runs on the same test split share the bootstrap resamples, so the differences between models
get paired intervals too: against the run picked on validation (best validation AUROC per
X-ray, ties to the lower validation loss), or against the runs given with --reference.

With the dataset at --data-dir, two checks of a confound follow. 90% of the images are 224x224
augmentation copies, and those families are mostly not fractured, while most fractured X-rays
are single files at their original resolution. So image size alone is scored as a classifier,
and each model is also scored on the original-resolution X-rays only.

Prints Markdown tables and writes summary_with_ci.csv next to the runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "Bone_Fracture_Binary_Classification" / "Bone_Fracture_Binary_Classification"
METRICS = ["auroc", "auprc", "recall", "specificity", "mcc", "f1"]
TITLES = {"auroc": "AUROC", "auprc": "AUPRC", "recall": "Recall", "specificity": "Specificity", "mcc": "MCC", "f1": "F1"}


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


def class_resamples(labels, n, seed=0):
    """`n` bootstrap resamples of the positions 0..len(labels)-1, drawn separately per class."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(labels == lab) for lab in (0, 1)]
    return [np.concatenate([rng.choice(ids, len(ids)) for ids in by_class]) for _ in range(n)]


def group_bootstrap(labels, scores, groups, n=2000, seed=0):
    """Image-level metrics on `n` resamples of whole groups, drawn separately per class."""
    members = pd.Series(np.arange(len(groups))).groupby(groups).apply(np.array)
    group_labels = pd.Series(labels).groupby(groups).first()
    samples = []
    for picked in class_resamples(group_labels.to_numpy(), n, seed):
        idx = np.concatenate(members.iloc[picked].to_numpy())
        samples.append(all_metrics(labels[idx], scores[idx]))
    return pd.DataFrame(samples)


def xray_scores(pred):
    """One row per X-ray (group): its label and the mean probability over its images."""
    xrays = pred.groupby("group").agg(label=("label", "first"), n_labels=("label", "nunique"), prob=("prob", "mean"))
    if (xrays.n_labels > 1).any():
        raise ValueError("an X-ray (group) has images with both labels")
    return xrays.drop(columns="n_labels")


def load_predictions(run_dir, manifest):
    """test_predictions.csv with the X-ray (group) of each image, when the manifest lists them all."""
    pred = pd.read_csv(run_dir / "test_predictions.csv")
    if manifest is not None:
        groups = pred.path.map(manifest.set_index("path").group)
        if groups.notna().all():
            pred["group"] = groups.astype(int)
    return pred


def add_intervals(row, prefix, boot):
    for name in METRICS:
        row[f"{prefix}{name} low"], row[f"{prefix}{name} high"] = boot[name].quantile([0.025, 0.975])


def summarize(run_dir, manifest, n_bootstrap, seed=0):
    result = json.loads((run_dir / "test_results.json").read_text())
    pred = load_predictions(run_dir, manifest)
    labels, scores = pred.label.to_numpy(), pred.prob.to_numpy()
    row = {"run": run_dir.name, "model": result.get("model"), "split manifest": result.get("split_manifest"),
           "test images": len(pred)}
    computed = all_metrics(labels, scores)
    one_class = len(np.unique(scores > 0.5)) == 1  # MCC is undefined; torchmetrics then returns a tiny value
    for name in METRICS:
        logged = result.get(f"test/{name}")
        if logged is not None and abs(logged - computed[name]) > 2e-3 and not (name == "mcc" and one_class):
            raise ValueError(f"{run_dir.name}: {name} from predictions ({computed[name]:.4f}) "
                             f"differs from the logged value ({logged:.4f})")
        # Torchmetrics returns a tiny nonzero MCC when every prediction is one class; MCC is then 0 by convention
        row[name] = computed[name] if logged is None or (name == "mcc" and one_class) else logged

    if "group" in pred:
        add_intervals(row, "", group_bootstrap(labels, scores, pred.group.to_numpy(), n_bootstrap, seed))
        xrays = xray_scores(pred)
        y, p = xrays.label.to_numpy(), xrays.prob.to_numpy()
        row["X-rays"], row["fractured X-rays"] = len(xrays), int(y.sum())
        row.update({f"xray {name}": value for name, value in all_metrics(y, p).items()})
        boot = pd.DataFrame([all_metrics(y[i], p[i]) for i in class_resamples(y, n_bootstrap, seed)])
        add_intervals(row, "xray ", boot)
    return row


def best_val_epoch(run_dir):
    """(best validation AUROC per X-ray, validation loss in that epoch), or NaNs for runs that didn't log them.

    The epoch is the first one with the best AUROC: the one whose checkpoint ModelCheckpoint keeps.
    """
    curves = Path(run_dir) / "train_metrics.csv"
    val = pd.read_csv(curves) if curves.exists() else pd.DataFrame()
    if "val/auroc_xray" not in val or val["val/auroc_xray"].isna().all():
        return float("nan"), float("nan")
    best = val.loc[val["val/auroc_xray"].idxmax()]
    return best["val/auroc_xray"], best.get("val/loss", float("nan"))


def pick_on_validation(df):
    """The run with the best validation AUROC per X-ray, and the runs it tied with.

    Ties are common: with n fractured and m normal validation X-rays the AUROC moves in steps of
    1/(n*m). They go to the lower validation loss in that epoch. The test split is never used.
    """
    ranked = df.sort_values(["best val AUROC per X-ray", "val loss at that epoch"], ascending=[False, True])
    best = ranked.iloc[0]
    tied = ranked.index[1:][ranked["best val AUROC per X-ray"].iloc[1:] == best["best val AUROC per X-ray"]]
    return ranked.index[0], list(tied)


def paired_differences(xray_tables, reference, n_bootstrap, seed=0):
    """Per-X-ray AUROC of each run minus the reference run's, on the same bootstrap resamples of X-rays."""
    ref = xray_tables[reference]
    y = ref.label.to_numpy()
    resamples = class_resamples(y, n_bootstrap, seed)
    ref_auroc = np.array([auroc(y[i], ref.prob.to_numpy()[i]) for i in resamples])
    rows = []
    for run, xrays in xray_tables.items():
        if not (xrays.index.equals(ref.index) and np.array_equal(xrays.label.to_numpy(), y)):
            raise ValueError(f"{run} was not tested on the same X-rays as {reference}")
        p = xrays.prob.to_numpy()
        diffs = np.array([auroc(y[i], p[i]) for i in resamples]) - ref_auroc
        low, high = np.quantile(diffs, [0.025, 0.975])
        rows.append({"run": run, "difference": auroc(y, p) - auroc(y, ref.prob.to_numpy()), "low": low, "high": high,
                     "share of resamples better": float(np.mean(diffs > 0))})
    return pd.DataFrame(rows)


def original_resolution(paths, data_dir):
    """True for each file that is not 224x224, i.e. an original rather than one of the 224-px copies."""
    return np.array([Image.open(Path(data_dir) / path).size != (224, 224) for path in paths])


def confound_checks(pred, data_dir):
    """Image size alone as a per-X-ray score, and the model's per-X-ray AUROC within each size class."""
    pred = pred.assign(original=original_resolution(pred.path, data_dir))
    xrays = xray_scores(pred).join(pred.groupby("group").original.any())
    y, original = xrays.label.to_numpy(), xrays.original.to_numpy()
    out = {"size-only auroc": auroc(y, original.astype(float))}
    for name, mask in (("original", original), ("224 px", ~original)):
        part = xrays[mask]
        n_pos, n_neg = int(part.label.sum()), int((part.label == 0).sum())
        out[f"{name} X-rays"] = f"{n_pos} fractured / {n_neg} not"
        out[f"auroc per X-ray, {name} only"] = auroc(part.label.to_numpy(), part.prob.to_numpy()) if n_pos and n_neg else float("nan")
    return out


def cell(row, name):
    value = f"{row[name]:.3f}"
    if f"{name} low" in row and pd.notna(row[f"{name} low"]):
        value += f" ({row[f'{name} low']:.2f}–{row[f'{name} high']:.2f})"
    return value


def markdown(df, prefix=""):
    """Table of the image-level metrics (prefix "") or the per-X-ray ones (prefix "xray ")."""
    count = "Test X-rays" if prefix else "Test images (X-rays)"
    header = ["Run", count] + [TITLES[name] for name in METRICS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, row in df.iterrows():
        if prefix and pd.isna(row.get(f"{prefix}auroc")):
            continue
        if prefix:
            n = f"{int(row['X-rays'])} ({int(row['fractured X-rays'])} fractured)"
        else:
            n = f"{row['test images']}" + (f" ({int(row['X-rays'])})" if pd.notna(row.get("X-rays")) else "")
        lines.append("| " + " | ".join([row["run"], n] + [cell(row, f"{prefix}{m}") for m in METRICS]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="folder with one sub-folder per run")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "split_groups.csv")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="dataset root, for the image-size checks (skipped when it doesn't exist)")
    parser.add_argument("--bootstrap", type=int, default=2000, help="number of bootstrap resamples")
    parser.add_argument("--reference", nargs="+", metavar="RUN",
                        help="runs to compare the others with (default: the run picked on validation)")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest) if args.manifest.exists() else None
    runs = sorted(p.parent for p in args.results.glob("*/test_predictions.csv"))
    if not runs:
        raise SystemExit(f"No runs with test_predictions.csv in {args.results}")
    df = pd.DataFrame([summarize(run, manifest, args.bootstrap) for run in runs])
    df["best val AUROC per X-ray"], df["val loss at that epoch"] = zip(*[best_val_epoch(run) for run in runs])

    print("## Per X-ray (one score per X-ray: the mean probability over its images)\n")
    print(markdown(df, "xray "))
    print("\n## Per image (intervals from resampling whole X-rays)\n")
    print(markdown(df))

    # Paired comparison on the group-aware test split, against the model picked on validation
    on_manifest = df["split manifest"].map(lambda value: isinstance(value, str) and bool(value))  # None became NaN
    paired = [run for run, used in zip(runs, on_manifest) if used and manifest is not None]
    if len(paired) > 1:
        tables = {run.name: xray_scores(load_predictions(run, manifest)) for run in paired}
        candidates = df.set_index("run").loc[[run.name for run in paired]]
        if candidates["best val AUROC per X-ray"].notna().all():
            picked, tied = pick_on_validation(candidates)
            rule = "best validation AUROC per X-ray"
            if tied:
                rule += f"; tied with {', '.join(tied)}, so the lower validation loss decided"
        else:  # runs from before val/auroc_xray was logged
            picked, rule = candidates["xray auroc"].idxmax(), "best test AUROC per X-ray"
        unknown = sorted(set(args.reference or []) - set(tables))
        if unknown:
            raise SystemExit(f"--reference {', '.join(unknown)}: no such run on the split manifest; "
                             f"choose from {', '.join(tables)}")
        for reference in args.reference or [picked]:
            why = f"picked by {rule}" if reference == picked else "given with --reference"
            diffs = paired_differences(tables, reference, args.bootstrap)
            print(f"\n## Difference in test AUROC per X-ray to {reference} ({why}), paired bootstrap\n")
            print("| Run | Difference (95% CI) | Resamples where the run is better |\n|---|---|---|")
            for _, d in diffs[diffs.run != reference].iterrows():  # the reference itself would be +0.000
                print(f"| {d.run} | {d.difference:+.3f} ({d.low:+.2f} to {d.high:+.2f}) | "
                      f"{d['share of resamples better']:.0%} |")
            df = df.merge(diffs.rename(columns=lambda c: c if c == "run" else f"vs {reference}: {c}"), on="run",
                          how="left")

    if args.data_dir.exists() and paired:
        checks = pd.DataFrame([{"run": run.name, **confound_checks(load_predictions(run, manifest), args.data_dir)}
                               for run in paired])
        first = checks.iloc[0]
        print(f"\n## Image size as a confound\n\nImage size alone (original resolution scores 1, 224-px copies 0) "
              f"reaches a test AUROC per X-ray of {first['size-only auroc']:.3f}. Original-resolution X-rays: "
              f"{first['original X-rays']}; 224-px X-rays: {first['224 px X-rays']}.\n")
        print("| Run | AUROC per X-ray, original-resolution X-rays only | 224-px X-rays only |\n|---|---|---|")
        for _, c in checks.iterrows():
            print(f"| {c.run} | {c['auroc per X-ray, original only']:.3f} | {c['auroc per X-ray, 224 px only']:.3f} |")
        df = df.merge(checks, on="run", how="left")

    df.to_csv(args.results / "summary_with_ci.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

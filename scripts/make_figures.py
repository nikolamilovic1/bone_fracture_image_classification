#!/usr/bin/env python3
"""Make the README figures from the dataset, the duplicate report and a trained checkpoint.

    python scripts/find_duplicates.py      # writes data/duplicates.csv
    python scripts/make_figures.py --checkpoint path/to/model.ckpt [--model vit_base_patch14_dinov2]
    python scripts/make_figures.py --checkpoint model.ckpt --split-manifest data/split_groups.csv \
        [--predictions results/<run>/test_predictions.csv]

Writes docs/dataset_samples.png, docs/data_leakage.png, docs/duplicate_pairs.png and
docs/gradcam_examples.png. The Grad-CAM examples come from the published test folder, or with
--split-manifest from that split's test images, which a model trained on it has never seen, one
image per X-ray.
--predictions reuses the probabilities scripts/evaluate.py saved; otherwise test-set predictions
are computed and cached in evaluation_results/.
"""
import argparse
import logging
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `src` importable without installing

from src.data.dataset import FolderBinaryDataset, least_augmented_per_group, read_manifest_groups, read_split_manifest
from src.data.transforms import model_transforms
from src.explain.heatmaps import gradcam_overlay
from src.systems.checkpoint import load_classifier

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "Bone_Fracture_Binary_Classification" / "Bone_Fracture_Binary_Classification"
BLACKLIST_CSV = REPO_ROOT / "data" / "corrupted_images_blacklist.csv"
DOCS = REPO_ROOT / "docs"
LABELS = {0: "Not fractured", 1: "Fractured"}

# Colors: text inks and an ordinal blue ramp (darker = stronger leak), gray for "not in train"
TEXT, TEXT_2, AXIS = "#191919", "#666666", "#d0d0d0"
EXACT, NEAR, UNIQUE = "#1757ac", "#84b9f3", "#9c9c9c"
plt.rcParams.update({
    "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.edgecolor": AXIS, "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 110, "savefig.bbox": "tight",
})
log = logging.getLogger("make_figures")


def square(path, size=256):
    """Center-cropped square thumbnail, so the grids line up."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        return np.asarray(img.crop((left, top, left + side, top + side)).resize((size, size)))


def dataset_samples(items, out, n=6, seed=7):
    rng = random.Random(seed)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for row, label in enumerate([1, 0]):
        paths = rng.sample([p for p, l in items if l == label], n)
        for ax, path in zip(axes[row], paths):
            ax.imshow(square(path))
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(LABELS[label], fontsize=12, color=TEXT)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    fig.savefig(out)
    plt.close(fig)


def data_leakage(dups, totals, out):
    rows = []
    for split, name in [("val", "Validation"), ("test", "Test")]:
        leaked = dups[(dups.split == split) & (dups.match_split == "train")]
        exact = leaked[leaked.exact].path.nunique()
        near = leaked.path.nunique() - exact
        total = totals[split]
        rows.append((f"{name}\n({total} images)", exact / total, near / total, (total - exact - near) / total))

    fig, ax = plt.subplots(figsize=(9, 2.6))
    for y, (label, exact, near, unique) in enumerate(rows):
        left = 0.0
        for share, color, ink in [(exact, EXACT, "white"), (near, NEAR, TEXT), (unique, UNIQUE, TEXT)]:
            ax.barh(y, share, left=left, height=0.55, color=color, edgecolor="white", linewidth=2)
            if share >= 0.06:
                ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", color=ink, fontsize=11)
            left += share
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.invert_yaxis()
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (EXACT, NEAR, UNIQUE)]
    ax.legend(handles, ["Identical file in train", "Near-copy in train", "Not in train"],
              ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=10)
    fig.savefig(out)
    plt.close(fig)


def duplicate_pairs(dups, data_dir, out, seed=3):
    """Test images next to their copy in the training set: three identical files and one near-copy."""
    leaked = dups[(dups.split == "test") & (dups.match_split == "train")]
    exact, near = leaked[leaked.exact], leaked[~leaked.exact]
    pairs = [(r, "identical file") for r in exact.sample(3, random_state=seed).itertuples()]
    pairs += [(r, "rotated or flipped copy") for r in near.sample(min(1, len(near)), random_state=seed).itertuples()]

    widths = []
    for i in range(len(pairs)):
        widths += [1, 1] + ([0.18] if i < len(pairs) - 1 else [])
    fig, axes = plt.subplots(1, len(widths), figsize=(2.05 * len(pairs) * 2, 2.9), gridspec_kw={"width_ratios": widths})
    col = 0
    for row, kind in pairs:
        for path in (row.path, row.match_path):
            ax = axes[col]
            ax.imshow(square(data_dir / path, 220))
            split, label_dir = Path(path).parts[0], Path(path).parts[1]
            ax.set_title(f"{split} · {label_dir}", fontsize=9.5, color=TEXT)
            ax.axis("off")
            col += 1
        axes[col - 2].text(1.02, -0.09, kind, transform=axes[col - 2].transAxes, ha="center", va="top",
                           fontsize=9.5, color=TEXT_2)
        if col < len(axes):
            axes[col].axis("off")
            col += 1
    fig.subplots_adjust(wspace=0.05)
    fig.savefig(out)
    plt.close(fig)


def predict(model, items, transform, device, cache, batch_size=16):
    if cache.exists():
        df = pd.read_csv(cache)
        if len(df) == len(items):
            return df
    probs = []
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = [transform(image=np.asarray(Image.open(p).convert("RGB")))["image"] for p, _ in items[start:start + batch_size]]
            probs += torch.sigmoid(model(torch.stack(batch).to(device))).flatten().tolist()
            log.info("predicted %d / %d", min(start + batch_size, len(items)), len(items))
    df = pd.DataFrame({"path": [str(p) for p, _ in items], "label": [l for _, l in items], "prob": probs})
    cache.parent.mkdir(exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def gradcam_examples(model, model_name, preds, transform, device, out, seed=11):
    """Confident correct predictions of both classes, plus the most confident mistake if there is one."""
    preds = preds.assign(pred=(preds.prob >= 0.5).astype(int))
    correct = preds[preds.pred == preds.label]
    wrong = preds[preds.pred != preds.label]
    confident_fracture = correct[(correct.label == 1) & (correct.prob > 0.9)]
    confident_normal = correct[(correct.label == 0) & (correct.prob < 0.1)]
    picks = pd.concat([
        confident_fracture.sample(min(3, len(confident_fracture)), random_state=seed),
        confident_normal.sample(min(2, len(confident_normal)), random_state=seed),
        wrong.assign(conf=(wrong.prob - 0.5).abs()).nlargest(1, "conf"),
    ]).head(6)

    fig, axes = plt.subplots(len(picks) // 2 + len(picks) % 2, 4, figsize=(11, 2.9 * ((len(picks) + 1) // 2)))
    axes = axes.reshape(-1, 4)
    for i, row in enumerate(picks.itertuples()):
        rgb = np.asarray(Image.open(row.path).convert("RGB"))
        x = transform(image=rgb)["image"].unsqueeze(0).to(device)
        overlay, _ = gradcam_overlay(model, x, rgb, model_name, target_class=int(row.prob >= 0.5), aug_smooth=True)
        verdict = "correct" if (row.prob >= 0.5) == row.label else "wrong"
        ax_img, ax_cam = axes[i // 2, (i % 2) * 2], axes[i // 2, (i % 2) * 2 + 1]
        ax_img.imshow(rgb)
        ax_img.set_title(f"{LABELS[row.label]}", fontsize=10, color=TEXT)
        ax_cam.imshow(overlay)
        ax_cam.set_title(f"p(fracture) = {row.prob:.2f} · {verdict}", fontsize=10, color=TEXT)
        for ax in (ax_img, ax_cam):
            ax.axis("off")
    for ax in axes.flat[len(picks) * 2:]:
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04, hspace=0.18)
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", help="model name for checkpoints that don't store it")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-manifest", type=Path, help="take the Grad-CAM test images from this split")
    parser.add_argument("--predictions", type=Path, help="test_predictions.csv from scripts/evaluate.py")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    DOCS.mkdir(exist_ok=True)

    blacklist = BLACKLIST_CSV if BLACKLIST_CSV.exists() else None
    test_items = FolderBinaryDataset(args.data_dir / "test", None, blacklist).items
    totals = {s: len(FolderBinaryDataset(args.data_dir / s, None, blacklist)) for s in ["val", "test"]}

    dataset_samples(test_items, DOCS / "dataset_samples.png")
    dups = pd.read_csv(REPO_ROOT / "data" / "duplicates.csv")
    data_leakage(dups, totals, DOCS / "data_leakage.png")
    duplicate_pairs(dups, args.data_dir, DOCS / "duplicate_pairs.png")
    log.info("Data figures written")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module, model_cfg = load_classifier(args.checkpoint, fallback_model_name=args.model)
    model = module.model.to(device).eval()
    _, transform = model_transforms(model_cfg.name)
    if args.split_manifest:
        test_items = read_split_manifest(args.split_manifest, args.data_dir)["test"]
    if args.predictions:  # probabilities saved by scripts/evaluate.py, paths relative to the dataset root
        preds = pd.read_csv(args.predictions)
        preds["path"] = [str(args.data_dir / rel) for rel in preds.path]
        unknown = set(preds.path) - {path for path, _ in test_items}
        if unknown:
            raise ValueError(f"{len(unknown)} predicted images are not in the test split, e.g. {sorted(unknown)[0]}")
    else:
        split = f"_{args.split_manifest.stem}" if args.split_manifest else ""
        cache = REPO_ROOT / "evaluation_results" / f"test_predictions_{Path(args.checkpoint).stem}{split}.csv"
        preds = predict(model, test_items, transform, device, cache)
    if args.split_manifest:  # one image per X-ray: augmentation chains repeat a few X-rays hundreds of times
        groups = read_manifest_groups(args.split_manifest, args.data_dir)
        preds = preds[preds.path.isin({path for path, _ in least_augmented_per_group(test_items, groups)})]
    gradcam_examples(model, model_cfg.name, preds, transform, device, DOCS / "gradcam_examples.png")
    log.info("Figures written to %s", DOCS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

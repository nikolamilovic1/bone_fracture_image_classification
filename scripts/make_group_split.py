#!/usr/bin/env python3
"""Group-aware train/val/test split: an X-ray and all its copies always land in the same split.

    python scripts/make_group_split.py [--data-dir PATH] [--seed 42]

The published dataset was made by augmenting a few hundred X-rays (rotations, crops) and copying
files, and its split scatters copies of the same X-ray over train, val and test. Two images belong
to the same group when any of these links them, directly or through other images:

  1. identical files (MD5)
  2. flipped copies and copies rotated by 90 degrees (perceptual hash confirmed by pixel
     correlation, the same check as scripts/find_duplicates.py)
  3. augmentation chains named in the file names: "12-rotated1-rotated3.jpg" is an augmented
     copy of X-ray 12 of the same class
  4. copies under other names: nearest neighbours in DINOv2 feature space, each confirmed by
     SIFT keypoint matching (a rotation, scale and shift fitted with RANSAC) and by pixel
     correlation after aligning the two images

The groups are then assigned to train/val/test so that each class keeps 80/10/10 of its images
and of its groups.
Writes data/split_groups.csv with the columns path, label, group and split.
"""
import argparse
import logging
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `src` and `scripts` importable

from scripts.find_duplicates import (
    BLACKLIST_CSV, DEFAULT_DATA_DIR, REPO_ROOT, TRANSFORMS, correlation, describe_split, find_copies, list_split,
    load_blacklist, transform,
)
from src.data.dataset import SPLITS

FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
EMBEDDING_MODEL = "vit_small_patch14_dinov2.lvd142m"
KEYPOINT_SIDE = 256  # images are matched at this size (longer side)
cv2.setNumThreads(1)  # parallelism comes from worker processes

log = logging.getLogger("make_group_split")


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def groups(self):
        return np.array([self.find(i) for i in range(len(self.parent))])


def near_copy_pairs(described, max_distance, min_correlation, chunk=16):
    """All pairs of flipped/rotated-by-90 copies within one set of images (find_copies keeps only the nearest).

    Each image, as stored, is compared with the 8 variants of every other image, so a pair is found
    if it matches in either direction.
    """
    md5, thumbs, hashes = described
    pairs = set()
    for start in range(0, len(md5), chunk):
        q = hashes[start:start + chunk, 0, None, None, :]
        dist = np.bitwise_count(q ^ hashes[None]).sum(axis=-1)  # (chunk, N, 8 variants)
        variant, dist = dist.argmin(axis=2), dist.min(axis=2)
        for a, j in zip(*np.nonzero(dist <= max_distance)):
            i = start + a
            if i != j and md5[i] != md5[j] and (min(i, j), max(i, j)) not in pairs:
                aligned = transform(thumbs[j], *TRANSFORMS[variant[a, j]])
                if correlation(thumbs[i], aligned) >= min_correlation:
                    pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def chain_key(path: Path):
    """(class folder, X-ray id) for augmentation chains such as "12-rotated1-rotated3 (1).jpg", else None."""
    if "-rotated" not in path.name:
        return None
    return path.parent.name, path.name.split("-rotated")[0]


def embed(paths, batch_size=32):
    """L2-normalized DINOv2 ViT-S/14 features at 224 px."""
    import timm
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(EMBEDDING_MODEL, pretrained=True, num_classes=0, img_size=224).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    features = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as img:
                    batch.append(np.asarray(img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)))
            x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255
            features.append(torch.nn.functional.normalize(model((x - mean) / std), dim=1).cpu().numpy())
            if (start // batch_size) % 50 == 0:
                log.info("  embedded %d / %d", start + len(batch), len(paths))
    return np.concatenate(features)


def candidate_pairs(features, groups, k, min_similarity, chunk=512):
    """Each image's k most similar images from other groups, if at least min_similarity (cosine)."""
    pairs = set()
    for start in range(0, len(features), chunk):
        sim = features[start:start + chunk] @ features.T
        sim[groups[start:start + chunk, None] == groups[None, :]] = -1  # already in the same group
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        for a, row in enumerate(top):
            for j in row:
                if sim[a, j] >= min_similarity:
                    i = start + a
                    pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def load_gray(path, side=KEYPOINT_SIDE):
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"))
    scale = side / max(gray.shape)
    size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def keypoints(gray, max_features=500):
    """SIFT keypoints on a contrast-equalized copy (CLAHE helps on washed-out X-rays)."""
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    kps, desc = cv2.SIFT_create(nfeatures=max_features).detectAndCompute(equalized, None)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    return np.float32([kp.pt for kp in kps]), desc.astype(np.uint8)  # SIFT values fit in a byte


def is_copy(gray_a, kp_a, gray_b, kp_b, min_inliers=15, min_correlation=0.9, min_overlap=0.1):
    """Does image b, rotated, scaled and shifted onto image a, show the same X-ray?"""
    (pts_a, desc_a), (pts_b, desc_b) = kp_a, kp_b
    if len(desc_a) < min_inliers or len(desc_b) < min_inliers:
        return False
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_b, desc_a, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]  # Lowe's ratio test
    if len(good) < min_inliers:
        return False
    src = pts_b[[m.queryIdx for m in good]]
    dst = pts_a[[m.trainIdx for m in good]]
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if matrix is None or inliers.sum() < min_inliers:
        return False
    size = (gray_a.shape[1], gray_a.shape[0])
    warped = cv2.warpAffine(gray_b, matrix, size)
    overlap = cv2.warpAffine(np.ones_like(gray_b), matrix, size)
    overlap = cv2.erode(overlap, np.ones((5, 5), np.uint8)) > 0  # drop interpolated border pixels
    if overlap.mean() < min_overlap:
        return False
    a, b = gray_a[overlap].astype(np.float64), warped[overlap].astype(np.float64)
    return a.std() > 0 and b.std() > 0 and np.corrcoef(a, b)[0, 1] >= min_correlation


# Worker state for the keypoint check. Filled before the worker processes fork, so they share it.
_PATHS = []
_IMAGES = {}  # index -> (grayscale image, keypoints)


def _prepare(i):
    gray = load_gray(_PATHS[i])
    return i, (gray, keypoints(gray))


def _check(pair):
    i, j = pair
    return is_copy(*_IMAGES[i], *_IMAGES[j])


def run_parallel(fn, items, workers):
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            return list(pool.map(fn, items, chunksize=64))
    return [fn(item) for item in items]


def confirmed_copies(paths, pairs, workers):
    global _PATHS, _IMAGES
    _PATHS = [str(p) for p in paths]
    _IMAGES = dict(run_parallel(_prepare, sorted({i for pair in pairs for i in pair}), workers))
    confirmed = run_parallel(_check, pairs, workers)
    _IMAGES = {}
    return [pair for pair, ok in zip(pairs, confirmed) if ok]


def split_groups(groups, labels, fractions=FRACTIONS, seed=42, trials=500, force_train=()):
    """Assign whole groups to splits so that, for each label, both the images and the groups follow
    `fractions` as closely as possible. Balancing the groups too keeps a split from getting a few
    large augmentation families instead of many distinct X-rays.

    Greedy: groups in random order, each into the split furthest below its targets for that label.
    Of `trials` random orders, the one with the smallest deviations wins.
    Groups in force_train (e.g. those mixing both labels) go to train.
    """
    groups, labels = np.asarray(groups), np.asarray(labels)
    names = list(fractions)
    size = Counter(groups.tolist())
    label_of = {g: int(labels[groups == g][0]) for g in size}
    forced = set(force_train)
    free = sorted(g for g in size if g not in forced)
    images = {lab: int((labels == lab).sum()) for lab in (0, 1)}
    n_groups = {lab: max(1, sum(label_of[g] == lab for g in free)) for lab in (0, 1)}
    rng = np.random.default_rng(seed)

    best, best_dev = None, np.inf
    for _ in range(trials):
        filled = {lab: dict.fromkeys(names, 0) for lab in (0, 1)}  # images per split
        counted = {lab: dict.fromkeys(names, 0) for lab in (0, 1)}  # groups per split (forced ones aside)
        assignment = dict.fromkeys(forced, "train")
        for g in forced:
            for lab in (0, 1):
                filled[lab]["train"] += int(((groups == g) & (labels == lab)).sum())

        def shortfall(lab, s):
            return (1 - filled[lab][s] / (fractions[s] * images[lab])) + (1 - counted[lab][s] / (fractions[s] * n_groups[lab]))

        for g in rng.permutation(free):
            lab = label_of[g]
            split = max(names, key=lambda s: shortfall(lab, s))
            assignment[g] = split
            filled[lab][split] += size[g]
            counted[lab][split] += 1
        dev = (max(abs(filled[lab][s] / images[lab] - fractions[s]) for lab in (0, 1) for s in names)
               + max(abs(counted[lab][s] / n_groups[lab] - fractions[s]) for lab in (0, 1) for s in names))
        if dev < best_dev:
            best, best_dev = assignment, dev
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "split_groups.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neighbours", type=int, default=10, help="candidates per image for the keypoint check")
    parser.add_argument("--min-similarity", type=float, default=0.85, help="cosine similarity of candidates")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    blacklist = load_blacklist(BLACKLIST_CSV, args.data_dir) if BLACKLIST_CSV.exists() else set()
    items = [item for split in SPLITS for item in list_split(args.data_dir, split, blacklist)]
    paths = [path for path, _ in items]
    labels = np.array([label for _, label in items])
    log.info("%d images in the published train/val/test folders", len(items))

    log.info("Hashing...")
    described = describe_split(items)
    md5 = described[0]
    uf = UnionFind(len(items))
    first = {}
    for i, digest in enumerate(md5):
        uf.union(first.setdefault(digest, i), i)
    counts = [("identical files", len(set(uf.groups())))]

    for i, j in near_copy_pairs(described, max_distance=12, min_correlation=0.95):
        uf.union(i, j)
    counts.append(("+ flipped and rotated copies", len(set(uf.groups()))))

    chains = {}
    for i, path in enumerate(paths):
        key = chain_key(path)
        if key:
            uf.union(chains.setdefault(key, i), i)
    counts.append(("+ augmentation chains in file names", len(set(uf.groups()))))

    log.info("Embedding with %s...", EMBEDDING_MODEL)
    features = embed(paths)
    pairs = candidate_pairs(features, uf.groups(), args.neighbours, args.min_similarity)
    log.info("Checking %d candidate pairs with SIFT keypoints...", len(pairs))
    copies = confirmed_copies(paths, pairs, args.workers)
    for i, j in copies:
        uf.union(i, j)
    counts.append(("+ copies under other names", len(set(uf.groups()))))
    log.info("Confirmed %d of %d candidate pairs as copies", len(copies), len(pairs))

    roots = uf.groups()
    # Number the groups by their first file, so the ids don't depend on processing order
    order = sorted(range(len(paths)), key=lambda i: str(paths[i]))
    group_id = {}
    for i in order:
        group_id.setdefault(roots[i], len(group_id))
    groups = np.array([group_id[r] for r in roots])
    mixed = sorted(g for g in set(groups.tolist()) if len(set(labels[groups == g].tolist())) > 1)
    assignment = split_groups(groups, labels, seed=args.seed, force_train=mixed)
    new_split = np.array([assignment[g] for g in groups])

    df = pd.DataFrame({
        "path": [path.relative_to(args.data_dir).as_posix() for path in paths],
        "label": labels,
        "group": groups,
        "split": new_split,
    }).sort_values("path", ignore_index=True)
    df.to_csv(args.out, index=False)

    for name, n in counts:
        log.info("%-38s %5d groups", name, n)
    sizes = Counter(groups.tolist())
    log.info("%d images form %d groups (largest: %d images); %d group(s) mix both labels and stay in train",
             len(df), len(sizes), max(sizes.values()), len(mixed))
    for split in SPLITS:
        part = df[df.split == split]
        log.info("%-5s %5d images (%d fractured, %d not fractured) in %4d groups", split, len(part),
                 (part.label == 1).sum(), (part.label == 0).sum(), part.group.nunique())

    # The same audit that found the leak in the published split, now on the new one
    subset = {s: tuple(np.asarray(part)[new_split == s] for part in described) for s in SPLITS}
    for query, reference in [("val", "train"), ("test", "train"), ("test", "val")]:
        found = find_copies(subset[query], subset[reference], max_distance=12, min_correlation=0.95)
        log.info("Audit: %d %s images have a copy in %s", len(found), query, reference)
    log.info("Written to %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Find images that appear in more than one split (train / val / test).

    python scripts/find_duplicates.py [--data-dir PATH]

Exact copies: identical file bytes (MD5). Near-copies (re-encoded, resized, flipped or rotated
by 90 degrees): a 256-bit difference hash (dHash) compared under all eight flips and rotations,
and every candidate confirmed by pixel correlation, so unrelated images that happen to share
a coarse hash are not reported. Writes data/duplicates.csv: one row per val/test image with a
copy in an earlier split.
"""
import argparse
import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `src` importable without installing

from src.data.dataset import CLASS_DIRS, IMAGE_SUFFIXES, find_class_dir, load_blacklist

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "Bone_Fracture_Binary_Classification" / "Bone_Fracture_Binary_Classification"
BLACKLIST_CSV = REPO_ROOT / "data" / "corrupted_images_blacklist.csv"
SPLIT_PAIRS = [("val", "train"), ("test", "train"), ("test", "val")]  # (query, reference)
HASH_SIZE = 16  # 16 x 16 = 256-bit hash
TRANSFORMS = [(k, flip) for k in range(4) for flip in (False, True)]  # the 8 flips/rotations

log = logging.getLogger("find_duplicates")


def transform(gray: np.ndarray, k: int, flip: bool) -> np.ndarray:
    rotated = np.rot90(gray, k)
    return np.ascontiguousarray(np.fliplr(rotated) if flip else rotated)


def dhash(gray: np.ndarray, size: int = HASH_SIZE) -> np.ndarray:
    """Difference hash: is each pixel brighter than its left neighbour in a (size+1) x size thumbnail?
    Returned as size*size/64 uint64 words."""
    small = np.asarray(Image.fromarray(gray).resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).view(">u8").astype(np.uint64)


def dihedral_hashes(gray: np.ndarray) -> np.ndarray:
    """Hashes of the image under its 8 flips/rotations, shape (8, words); row 0 is the image as stored."""
    return np.stack([dhash(transform(gray, k, flip)) for k, flip in TRANSFORMS])


def load_thumbnail(path: Path) -> np.ndarray:
    # A square thumbnail first: rotating it by 90 degrees then equals rotating the original
    with Image.open(path) as img:
        return np.asarray(img.convert("L").resize((64, 64), Image.Resampling.LANCZOS))


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel().astype(np.float64), b.ravel().astype(np.float64))[0, 1])


def nearest(query: np.ndarray, reference: np.ndarray, chunk: int = 32):
    """Closest reference image for each query hash, under any of the reference's 8 variants.

    query: (Q, words), reference: (R, 8, words). Returns indices, Hamming distances and variant indices.
    """
    n = len(query)
    best_idx, best_dist, best_var = (np.empty(n, dtype=np.int64) for _ in range(3))
    for start in range(0, n, chunk):
        q = query[start:start + chunk, None, None, :]
        dist = np.bitwise_count(q ^ reference[None]).sum(axis=-1)  # (chunk, R, 8)
        variant = dist.argmin(axis=2)
        dist = dist.min(axis=2)
        idx = dist.argmin(axis=1)
        rows = np.arange(len(idx))
        best_idx[start:start + chunk] = idx
        best_dist[start:start + chunk] = dist[rows, idx]
        best_var[start:start + chunk] = variant[rows, idx]
    return best_idx, best_dist, best_var


def list_split(data_dir: Path, split: str, blacklist=frozenset()):
    """Images of one split, minus the corrupted ones that training skips too."""
    items = []
    for label, names in CLASS_DIRS.items():
        class_dir = find_class_dir(data_dir / split, names)
        items += [
            (p, label) for p in sorted(class_dir.rglob("*"))
            if p.suffix.lower() in IMAGE_SUFFIXES and str(p) not in blacklist and str(p.resolve()) not in blacklist
        ]
    return items


def describe_split(items):
    md5 = [hashlib.md5(path.read_bytes()).hexdigest() for path, _ in items]
    thumbs = np.stack([load_thumbnail(path) for path, _ in items])
    hashes = np.stack([dihedral_hashes(t) for t in thumbs])  # (N, 8, words)
    return md5, thumbs, hashes


def find_copies(query, reference, max_distance, min_correlation):
    """(query index, reference index, Hamming distance, exact) for every query image with a copy."""
    q_md5, q_thumbs, q_hashes = query
    r_md5, r_thumbs, r_hashes = reference
    first_by_md5 = {}
    for j, m in enumerate(r_md5):
        first_by_md5.setdefault(m, j)
    idx, dist, var = nearest(q_hashes[:, 0], r_hashes)
    copies = []
    for i, m in enumerate(q_md5):
        if m in first_by_md5:
            copies.append((i, first_by_md5[m], 0, True))
        elif dist[i] <= max_distance:
            aligned = transform(r_thumbs[idx[i]], *TRANSFORMS[var[i]])
            if correlation(q_thumbs[i], aligned) >= min_correlation:
                copies.append((i, idx[i], int(dist[i]), False))
    return copies


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-distance", type=int, default=12, help="max Hamming distance of 256 hash bits")
    parser.add_argument("--min-correlation", type=float, default=0.95, help="pixel correlation to confirm a copy")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "duplicates.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    blacklist = load_blacklist(BLACKLIST_CSV, args.data_dir) if BLACKLIST_CSV.exists() else set()
    splits = {name: list_split(args.data_dir, name, blacklist) for name in ["train", "val", "test"]}
    described = {}
    for name, items in splits.items():
        log.info("Hashing %s (%d images)...", name, len(items))
        described[name] = describe_split(items)

    rows = []
    for query, reference in SPLIT_PAIRS:
        copies = find_copies(described[query], described[reference], args.max_distance, args.min_correlation)
        exact = sum(c[3] for c in copies)
        log.info("%-5s vs %-5s: %4d of %4d %s images are in %s (%d identical files, %d near-copies)",
                 query, reference, len(copies), len(splits[query]), query, reference, exact, len(copies) - exact)
        for i, j, distance, is_exact in copies:
            (q_path, q_label), (r_path, r_label) = splits[query][i], splits[reference][j]
            rows.append({
                "split": query,
                "path": str(q_path.relative_to(args.data_dir)),
                "match_split": reference,
                "match_path": str(r_path.relative_to(args.data_dir)),
                "distance": distance,
                "exact": is_exact,
                "same_label": q_label == r_label,
            })

    df = pd.DataFrame(rows, columns=["split", "path", "match_split", "match_path", "distance", "exact", "same_label"])
    df.to_csv(args.out, index=False)
    if len(df) and not df.same_label.all():
        log.info("Copies whose labels disagree: %d", (~df.same_label).sum())
    log.info("Details written to %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

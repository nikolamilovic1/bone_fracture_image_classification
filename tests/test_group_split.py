from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scripts.find_duplicates import dihedral_hashes, transform
from scripts.make_group_split import (
    UnionFind, chain_key, is_copy, keypoints, near_copy_pairs, split_groups,
)


def xray_like(seed, size=64):
    """A random smooth grayscale image, distinct per seed."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (size, size)).cumsum(axis=0).cumsum(axis=1)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    return (noise * 255).astype(np.uint8)


def textured(seed, size=256):
    """An image with blobs and edges at several scales, like bones, so SIFT finds keypoints."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (size, size)).astype(np.uint8), (0, 0), 3)
    for _ in range(25):
        center = tuple(int(c) for c in rng.integers(20, size - 20, 2))
        axes = tuple(int(a) for a in rng.integers(4, 30, 2))
        cv2.ellipse(img, center, axes, float(rng.uniform(0, 180)), 0, 360, int(rng.integers(0, 255)), -1)
    return cv2.GaussianBlur(img, (0, 0), 1)


def test_all_copies_in_a_set_are_paired_not_only_the_nearest():
    base = xray_like(1)
    images = [
        base,
        transform(base, 0, True),                                                # flipped
        np.clip(transform(base, 1, False).astype(np.int16) + 6, 0, 255).astype(np.uint8),  # rotated 90, brighter
        xray_like(2),
        xray_like(3),
    ]
    md5 = [f"m{i}" for i in range(len(images))]
    described = (md5, np.stack(images), np.stack([dihedral_hashes(img) for img in images]))
    assert sorted(near_copy_pairs(described, max_distance=12, min_correlation=0.95)) == [(0, 1), (0, 2), (1, 2)]


def test_augmentation_chains_are_keyed_by_class_and_xray_id():
    assert chain_key(Path("train/fractured/12-rotated1-rotated3 (1).jpg")) == ("fractured", "12")
    assert chain_key(Path("val/not fractured/12-rotated2.jpg")) == ("not fractured", "12")
    assert chain_key(Path("train/fractured/12.jpg")) is None


def test_a_rotated_and_cropped_copy_is_confirmed_and_another_image_is_not():
    original = textured(0)
    # Rotate by 17 degrees, zoom in by 15% and crop: what the dataset's augmentation did
    matrix = cv2.getRotationMatrix2D((128, 128), 17, 1.15)
    augmented = cv2.warpAffine(original, matrix, (256, 256))[16:240, 16:240]
    other = textured(1)
    kp = {name: keypoints(img) for name, img in [("original", original), ("augmented", augmented), ("other", other)]}

    assert is_copy(original, kp["original"], augmented, kp["augmented"])
    assert is_copy(augmented, kp["augmented"], original, kp["original"])
    assert not is_copy(original, kp["original"], other, kp["other"])


def test_union_find_merges_transitively():
    uf = UnionFind(5)
    uf.union(0, 3)
    uf.union(3, 4)
    groups = uf.groups()
    assert groups[0] == groups[3] == groups[4]
    assert len(set(groups.tolist())) == 3


def test_groups_stay_whole_and_each_class_is_split_80_10_10():
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 40, 300)  # a few large augmentation families among small groups
    groups = np.repeat(np.arange(300), sizes)
    labels = np.repeat(rng.integers(0, 2, 300), sizes)
    labels[groups == 7] = [0] + [1] * (sizes[7] - 1)  # a group whose copies disagree on the label

    assignment = split_groups(groups, labels, seed=1, force_train=[7])
    assert set(assignment) == set(groups.tolist())
    assert assignment[7] == "train"
    split = np.array([assignment[g] for g in groups])
    group_label = {g: labels[groups == g][-1] for g in assignment}
    for label in (0, 1):
        images = Counter(split[labels == label].tolist())
        whole_groups = Counter(assignment[g] for g in assignment if g != 7 and group_label[g] == label)
        for name, share in [("train", 0.8), ("val", 0.1), ("test", 0.1)]:
            assert abs(images[name] / (labels == label).sum() - share) < 0.015
            assert abs(whole_groups[name] / sum(whole_groups.values()) - share) < 0.03  # distinct X-rays, too
    assert split_groups(groups, labels, seed=1, force_train=[7]) == assignment  # reproducible


def test_the_committed_manifest_keeps_groups_whole_and_classes_balanced():
    """data/split_groups.csv: every group in one split, both classes in every split, close to 80/10/10."""
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "split_groups.csv")
    assert (df.groupby("group").split.nunique() == 1).all()
    assert (df.groupby("group").label.nunique() == 1).all()
    assert not df.path.duplicated().any()
    for split, share in [("train", 0.8), ("val", 0.1), ("test", 0.1)]:
        part = df[df.split == split]
        for label in (0, 1):
            assert abs((part.label == label).sum() / (df.label == label).sum() - share) < 0.02

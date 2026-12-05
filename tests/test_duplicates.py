import numpy as np

from scripts.find_duplicates import dihedral_hashes, find_copies, transform


def xray_like(seed):
    """A random smooth grayscale image, distinct per seed."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (64, 64)).cumsum(axis=0).cumsum(axis=1)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    return (noise * 255).astype(np.uint8)


def describe(images, md5s):
    images = np.stack(images)
    return md5s, images, np.stack([dihedral_hashes(img) for img in images])


def test_every_flip_and_rotation_has_its_own_hash_row():
    image = xray_like(0)
    hashes = dihedral_hashes(image)
    assert hashes.shape == (8, 4)  # 8 variants of a 256-bit hash
    assert (dihedral_hashes(transform(image, 1, True))[0] == hashes).all(axis=1).any()


def test_exact_and_near_copies_are_found_and_unrelated_images_are_not():
    reference = describe([xray_like(s) for s in range(6)], [f"r{s}" for s in range(6)])
    exact_copy = xray_like(2)
    near_copy = np.clip(transform(xray_like(4), 2, False).astype(np.int16) + 4, 0, 255).astype(np.uint8)
    unrelated = xray_like(99)
    query = describe([exact_copy, near_copy, unrelated], ["r2", "q-near", "q-other"])

    copies = find_copies(query, reference, max_distance=12, min_correlation=0.95)
    assert [(i, j, exact) for i, j, _, exact in copies] == [(0, 2, True), (1, 4, False)]

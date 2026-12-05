#!/usr/bin/env python3
"""Find corrupted images in the dataset and write a blacklist the data loader skips.

    python scripts/find_corrupted_images.py [--data-dir PATH]

Writes data/corrupted_images_blacklist.csv and data/remove_corrupted_images.sh
(the script is optional: training already skips blacklisted files).
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = False  # truncated files must fail to load, so they get caught

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "Bone_Fracture_Binary_Classification" / "Bone_Fracture_Binary_Classification"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = ["fractured", "not fractured", "not_fractured"]
MIN_FILE_SIZE = 100  # bytes; anything smaller is not a real X-ray

log = logging.getLogger("find_corrupted_images")


def find_corrupted_images(data_root: Path):
    corrupted, total = [], 0
    for split in ["train", "val", "test"]:
        for class_name in CLASS_NAMES:
            class_dir = data_root / split / class_name
            if not class_dir.is_dir():
                continue
            images = [p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
            total += len(images)
            for path in tqdm(images, desc=f"{split}/{class_name}"):
                error = None
                try:
                    with Image.open(path) as img:
                        img.load()
                        img.convert("RGB")
                    if path.stat().st_size < MIN_FILE_SIZE:
                        error = f"File too small: {path.stat().st_size} bytes"
                except Exception as exc:
                    error = str(exc)
                if error:
                    corrupted.append({
                        "relative_path": str(path.relative_to(data_root)),
                        "error": error,
                        "split": split,
                        "class": class_name,
                    })
    return corrupted, total


def write_removal_script(relative_paths, script_path: Path):
    """Shell script that deletes the listed files; takes the dataset root as its first argument."""
    lines = [
        "#!/bin/bash",
        "# Deletes the corrupted images listed in corrupted_images_blacklist.csv.",
        "# Usage: data/remove_corrupted_images.sh [DATASET_ROOT]",
        "set -euo pipefail",
        'DATA_DIR="${1:-data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification}"',
        f"echo 'Removing {len(relative_paths)} corrupted images from '\"$DATA_DIR\"",
        *[f'rm -f "$DATA_DIR/{rel}"' for rel in relative_paths],
        "echo 'Done.'",
    ]
    script_path.write_text("\n".join(lines) + "\n")
    script_path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset root with train/val/test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.data_dir.is_dir():
        log.error("Dataset not found at %s (see data/README.dataset.txt)", args.data_dir)
        return 1

    log.info("Scanning %s", args.data_dir)
    corrupted, total = find_corrupted_images(args.data_dir)
    log.info("Scanned %d images, %d corrupted", total, len(corrupted))
    for item in corrupted:
        log.info("  %s: %s", item["relative_path"], item["error"])

    blacklist = REPO_ROOT / "data" / "corrupted_images_blacklist.csv"
    pd.DataFrame(corrupted, columns=["relative_path", "error", "split", "class"]).to_csv(blacklist, index=False)
    log.info("Blacklist saved to %s", blacklist)
    if corrupted:
        script = REPO_ROOT / "data" / "remove_corrupted_images.sh"
        write_removal_script([item["relative_path"] for item in corrupted], script)
        log.info("Optional removal script: %s", script)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

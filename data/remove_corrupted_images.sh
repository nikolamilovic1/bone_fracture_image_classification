#!/bin/bash
# Deletes the corrupted images listed in corrupted_images_blacklist.csv.
# Usage: data/remove_corrupted_images.sh [DATASET_ROOT]
set -euo pipefail
DATA_DIR="${1:-data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification}"
echo 'Removing 18 corrupted images from '"$DATA_DIR"
rm -f "$DATA_DIR/train/not fractured/IMG0004143.jpg"
rm -f "$DATA_DIR/train/not fractured/IMG0004148.jpg"
rm -f "$DATA_DIR/train/not fractured/IMG0004134.jpg"
rm -f "$DATA_DIR/train/not fractured/IMG0004347.jpg"
rm -f "$DATA_DIR/train/not fractured/IMG0004308.jpg"
rm -f "$DATA_DIR/train/not fractured/IMG0004149.jpg"
rm -f "$DATA_DIR/val/not fractured/IMG0004143.jpg"
rm -f "$DATA_DIR/val/not fractured/IMG0004148.jpg"
rm -f "$DATA_DIR/val/not fractured/IMG0004134.jpg"
rm -f "$DATA_DIR/val/not fractured/IMG0004347.jpg"
rm -f "$DATA_DIR/val/not fractured/IMG0004308.jpg"
rm -f "$DATA_DIR/val/not fractured/IMG0004149.jpg"
rm -f "$DATA_DIR/test/not fractured/IMG0004143.jpg"
rm -f "$DATA_DIR/test/not fractured/IMG0004148.jpg"
rm -f "$DATA_DIR/test/not fractured/IMG0004134.jpg"
rm -f "$DATA_DIR/test/not fractured/IMG0004347.jpg"
rm -f "$DATA_DIR/test/not fractured/IMG0004308.jpg"
rm -f "$DATA_DIR/test/not fractured/IMG0004149.jpg"
echo 'Done.'

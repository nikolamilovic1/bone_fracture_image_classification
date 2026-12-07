#!/usr/bin/env python3
"""Gradio demo: upload an X-ray, get the fracture probability and a Grad-CAM heatmap.

    python demo/app.py                                   # best checkpoint in checkpoints/, then W&B
    python demo/app.py --checkpoint path/to/model.ckpt
    python demo/app.py --checkpoint old.ckpt --model resnet50   # old checkpoints without a stored config
"""
import argparse
import logging
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage telemetry; must be set before the import

import gradio as gr
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # makes `src` importable without installing

from src.data.dataset import FolderBinaryDataset, least_augmented_per_group, read_manifest_groups, read_split_manifest
from src.data.transforms import model_transforms
from src.explain.heatmaps import gradcam_overlay
from src.systems.checkpoint import find_best_checkpoint, load_classifier

log = logging.getLogger("demo")

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "Bone_Fracture_Binary_Classification" / "Bone_Fracture_Binary_Classification"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "split_groups.csv"


def download_best_wandb_checkpoint(project, dest=REPO_ROOT / "wandb_models"):
    """Checkpoint of the finished W&B run with the highest val/auroc, or None."""
    if not os.getenv("WANDB_API_KEY"):
        return None
    import wandb

    try:
        runs = [run for run in wandb.Api().runs(project) if run.state == "finished"]
    except Exception as exc:
        log.warning("Could not read W&B project %s: %s", project, exc)
        return None
    scored = [(dict(run.summary.items()).get("val/auroc"), run) for run in runs]
    scored = [(score, run) for score, run in scored if isinstance(score, (int, float))]
    for _, run in sorted(scored, key=lambda item: item[0], reverse=True):
        files = [f for f in run.files() if f.name.endswith(".ckpt")]
        if files:
            files[0].download(root=str(dest / run.id), replace=True)
            return dest / run.id / files[0].name
    return None


def resolve_checkpoint(project):
    try:
        return find_best_checkpoint(REPO_ROOT / "checkpoints")
    except FileNotFoundError:
        return download_best_wandb_checkpoint(project)


def example_images(data_dir, manifest=DEFAULT_MANIFEST, n_normal=2, n_fractured=3, seed=42):
    """A few test images to click on, each from a different X-ray; empty when the dataset isn't downloaded.

    With the split manifest they come from its test split, which a model trained on that split has
    never seen. The published folders share copies of the same X-rays across train, val and test.
    """
    data_dir = Path(data_dir)
    try:
        if Path(manifest).exists():
            items = read_split_manifest(manifest, data_dir)["test"]
            groups = read_manifest_groups(manifest, data_dir)
        else:
            items, groups = FolderBinaryDataset(data_dir / "test", transform=None).items, {}
    except (FileNotFoundError, ValueError):
        return []
    one_per_xray = least_augmented_per_group(items, groups)
    rng = random.Random(seed)
    normal = [path for path, label in one_per_xray if label == 0]
    fractured = [path for path, label in one_per_xray if label == 1]
    return rng.sample(normal, min(n_normal, len(normal))) + rng.sample(fractured, min(n_fractured, len(fractured)))


class FractureClassifier:
    def __init__(self, checkpoint, fallback_model=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        module, model_cfg = load_classifier(checkpoint, fallback_model_name=fallback_model)
        self.model = module.model.to(self.device).eval()
        self.model_name = model_cfg.name
        _, self.transform = model_transforms(self.model_name)
        log.info("Loaded %s (%s) on %s", Path(checkpoint).name, self.model_name, self.device)

    def predict(self, image):
        if image is None:
            return "", None
        rgb = np.array(image.convert("RGB"))
        x = self.transform(image=rgb)["image"].unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob = torch.sigmoid(self.model(x)).item()
        fractured = prob >= 0.5
        overlay, _ = gradcam_overlay(self.model, x, rgb, self.model_name, target_class=int(fractured))
        verdict = "Fracture detected" if fractured else "No fracture detected"
        text = (
            f"### {verdict}\n\n"
            f"Fracture probability: **{prob:.3f}**\n\n"
            f"The heatmap shows the regions that drove this prediction (model: {self.model_name})."
        )
        return text, Image.fromarray(overlay)


def build_demo(classifier, examples):
    with gr.Blocks(title="X-ray fracture detection") as demo:
        gr.Markdown("# X-ray fracture detection\nUpload an X-ray to get the fracture probability and a Grad-CAM heatmap.")
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="X-ray", type="pil", height=400)
                if examples:
                    gr.Examples(examples=examples, inputs=image_input, label="Validation images")
            with gr.Column():
                result = gr.Markdown()
                heatmap = gr.Image(label="Grad-CAM", type="pil", height=400)
        image_input.change(classifier.predict, inputs=image_input, outputs=[result, heatmap])
        gr.Markdown("Research demo only. Not a medical device and not for clinical use.")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="Path to a .ckpt file (default: best in checkpoints/, then W&B)")
    parser.add_argument("--model", help="Model name for old checkpoints that don't store it, e.g. resnet50")
    parser.add_argument("--project", default="fracture-xray", help="W&B project to fall back to")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Dataset root, used for example images")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    checkpoint = args.checkpoint or resolve_checkpoint(args.project)
    if checkpoint is None:
        sys.exit("No trained checkpoint found. Train one with `python scripts/train.py` or pass --checkpoint.")
    demo = build_demo(FractureClassifier(checkpoint, args.model), example_images(args.data_dir))
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

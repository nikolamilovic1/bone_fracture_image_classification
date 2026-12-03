#!/usr/bin/env python3
"""
Minimal Bone Fracture Detection Demo
- W&B best model loading (with local fallback)
- Validation dataset selection
- Simple prediction interface
"""

import gradio as gr
import torch
import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np
import argparse

# Disable Gradio analytics
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"


# Monkey patch to fix gradio_client utils bug
def fixed_get_type(schema):
    """Fixed version of get_type that handles boolean schema values"""
    if isinstance(schema, bool):
        return "any" if schema else "never"
    if "const" in schema:
        return f'"{schema["const"]}"'
    if "enum" in schema:
        return f"Literal{schema['enum']}"
    return schema.get("type", "any")


def fixed_json_schema_to_python_type(schema, defs=None):
    """Fixed version that handles problematic schemas"""
    try:
        # Handle anyOf cases like {'anyOf': [{'type': 'string'}, {'type': 'null'}]}
        if isinstance(schema, dict) and "anyOf" in schema:
            # Simplify to just return "any" for complex anyOf schemas
            return "any"

        # Handle boolean schemas
        if isinstance(schema, bool):
            return "any" if schema else "never"

        # Fall back to simple type
        if isinstance(schema, dict):
            return schema.get("type", "any")

        return "any"
    except Exception:
        return "any"


# Apply the patches before importing gradio
try:
    from gradio_client import utils

    utils.get_type = fixed_get_type
    utils.json_schema_to_python_type = fixed_json_schema_to_python_type
    utils._json_schema_to_python_type = fixed_json_schema_to_python_type
except ImportError:
    pass

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    import wandb
    from src.models.factory import make_model
    from src.data.transforms import build_transforms
    from src.data.dataset import FolderBinaryDataset
    from src.systems.module import ClassifierModule
    from omegaconf import OmegaConf
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)


class XrayClassifier:
    def __init__(self, project_name="fracture-xray"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = None
        self.project_name = project_name
        self.val_images = []

        self.load_model()
        self.load_val_images()

    def load_model(self):
        """Load best model: W&B first, then local, then fallback"""
        print("🔍 Loading model...")

        if self._load_from_wandb():
            print("✅ Loaded model from W&B")
            return

        if self._load_local_checkpoint():
            print("✅ Loaded from local checkpoint")
            return

        print("⚠️ Using untrained model for demo")
        self._load_fallback_model()

    def _load_from_wandb(self) -> bool:
        """Load best model from W&B"""
        try:
            api = wandb.Api()
            runs = api.runs(self.project_name)

            best_run = None
            best_auroc = 0

            for run in runs:
                if run.state == "finished":
                    for key, value in run.summary.items():
                        if "val" in key.lower() and (
                            "auroc" in key.lower() or "auc" in key.lower()
                        ):
                            if value > best_auroc:
                                best_auroc = value
                                best_run = run
                            break

            if not best_run:
                return False

            checkpoint_files = [f for f in best_run.files() if f.name.endswith(".ckpt")]

            if not checkpoint_files:
                return self._load_from_wandb_config(best_run, best_auroc)

            os.makedirs("wandb_models", exist_ok=True)
            local_path = f"wandb_models/{best_run.id}_{checkpoint_files[0].name}"

            if not os.path.exists(local_path):
                checkpoint_files[0].download(root="wandb_models", replace=True)
                original_path = f"wandb_models/{checkpoint_files[0].name}"
                if os.path.exists(original_path):
                    os.rename(original_path, local_path)

            self._load_checkpoint(local_path)
            return True

        except Exception as e:
            print(f"❌ W&B loading failed: {e}")
            return False

    def _load_from_wandb_config(self, run, auroc: float) -> bool:
        """Load model architecture from W&B config (when no checkpoint available)"""
        try:
            config = run.config
            model_cfg = OmegaConf.create(
                {
                    "model": {
                        "name": config.get("model", {}).get("name", "resnet50"),
                        "pretrained": config.get("model", {}).get("pretrained", True),
                    },
                    "data": {"img_size": config.get("data", {}).get("img_size", 224)},
                    "loss": {"name": "bce_with_logits"},
                    "optimizer": {"name": "adamw"},
                    "scheduler": {"name": "none"},
                }
            )

            backbone = make_model(model_cfg)
            lit_module = ClassifierModule(backbone, model_cfg)

            self.model = lit_module.model
            self.model.eval()
            self.model.to(self.device)
            self.model_name = model_cfg.model.name
            _, self.transform = build_transforms(model_cfg.data.img_size)

            print(
                f"⚠️ Using untrained model architecture (AUROC was {auroc:.3f} during training)"
            )
            return True

        except Exception as e:
            print(f"❌ Failed to recreate model from W&B config: {e}")
            return False

    def _load_local_checkpoint(self) -> bool:
        """Load from local checkpoints directory"""
        try:
            checkpoints = list(Path("checkpoints").rglob("*.ckpt"))
            if not checkpoints:
                return False

            latest_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
            self._load_checkpoint(str(latest_checkpoint))
            print(f"✅ Loaded local checkpoint: {latest_checkpoint.name}")
            return True

        except Exception as e:
            print(f"❌ Local checkpoint loading failed: {e}")
            return False

    def _load_checkpoint(self, path: str):
        """Load model from checkpoint file"""
        default_cfg = OmegaConf.create(
            {
                "model": {"name": "resnet50", "pretrained": True},
                "data": {"img_size": 224},
                "loss": {"name": "bce_with_logits"},
                "optimizer": {"name": "adamw"},
                "scheduler": {"name": "none"},
            }
        )

        backbone = make_model(default_cfg)
        lit_module = ClassifierModule(backbone, default_cfg)
        checkpoint = torch.load(path, map_location="cpu")
        lit_module.load_state_dict(checkpoint["state_dict"])

        self.model = lit_module.model
        self.model.eval()
        self.model.to(self.device)
        self.model_name = default_cfg.model.name  # Store for GradCAM
        _, self.transform = build_transforms(224)

    def _load_fallback_model(self):
        """Load untrained model as fallback"""
        try:
            default_cfg = OmegaConf.create(
                {
                    "model": {"name": "resnet50", "pretrained": True},
                    "data": {"img_size": 224},
                }
            )
            self.model = make_model(default_cfg)
            self.model.eval()
            self.model.to(self.device)
            self.model_name = default_cfg.model.name  # Store for GradCAM
            _, self.transform = build_transforms(224)
            print("⚠️ Using untrained fallback model")
        except Exception as e:
            print(f"❌ Fallback model failed: {e}")

    def load_val_images(self):
        """Load a small subset of validation images for demo"""
        try:
            val_path = "data/val"
            if not os.path.exists(val_path):
                alt_paths = [
                    "data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification/val",
                    "./data/val",
                    "../data/val",
                ]
                for alt_path in alt_paths:
                    if os.path.exists(alt_path):
                        val_path = alt_path
                        break
                else:
                    print("⚠️ No validation dataset found")
                    return

            _, val_transform = build_transforms(224)
            blacklist_csv = Path("data/corrupted_images_blacklist.csv")

            if blacklist_csv.exists():
                dataset = FolderBinaryDataset(val_path, val_transform, blacklist_csv)
            else:
                dataset = FolderBinaryDataset(val_path, val_transform)

            # Collect images by category
            normal_images = []
            fracture_images = []

            for idx in range(len(dataset)):
                try:
                    if hasattr(dataset, "items"):
                        path, label = dataset.items[idx]
                    elif hasattr(dataset, "samples"):
                        path, label = dataset.samples[idx]
                    elif hasattr(dataset, "imgs"):
                        path, label = dataset.imgs[idx]
                    else:
                        continue

                    if os.path.exists(path):
                        if label == 1:  # Fracture
                            fracture_images.append((path, int(label)))
                        else:  # Normal
                            normal_images.append((path, int(label)))

                except Exception:
                    continue

            # Randomly select subset: 2 normal + 3 fractured
            import random

            random.seed(42)  # For reproducible demo

            selected_normal = random.sample(normal_images, min(2, len(normal_images)))
            selected_fracture = random.sample(
                fracture_images, min(3, len(fracture_images))
            )

            self.val_images = selected_normal + selected_fracture
            print(
                f"📊 Demo validation set: {len(selected_normal)} normal, {len(selected_fracture)} fractured images"
            )

        except Exception as e:
            print(f"❌ Failed to load validation images: {e}")

    def predict(self, image):
        """Predict fracture probability with GradCAM visualization"""
        if self.model is None or image is None:
            return "Model not available", None

        try:
            # Preprocess
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            img_array = np.array(image)
            transformed = self.transform(image=img_array)["image"]

            # Prediction
            with torch.no_grad():
                x = transformed.unsqueeze(0).to(self.device)
                logits = self.model(x)
                prob = torch.sigmoid(logits).item()

            # Generate GradCAM
            try:
                from src.explain.heatmaps import gradcam_on_image

                overlay = gradcam_on_image(
                    model=self.model,
                    input_tensor=x,
                    rgb_image=img_array,
                    model_name=getattr(self, "model_name", "resnet50"),
                    use_pp=True,
                )

                if overlay is not None and isinstance(overlay, np.ndarray):
                    if overlay.max() <= 1.0:
                        overlay = (overlay * 255).astype(np.uint8)
                    overlay_img = Image.fromarray(overlay)
                else:
                    overlay_img = image

            except Exception:
                overlay_img = image

            # Format result
            if prob > 0.5:
                result = f"🚨 FRACTURE DETECTED (confidence: {prob:.1%})"
            else:
                result = f"✅ No fracture detected (confidence: {1-prob:.1%})"

            details = f"""
**Fracture Probability:** {prob:.3f}
**Normal Probability:** {1-prob:.3f}

🔥 **Red/yellow areas** show regions the AI focuses on for its decision.
"""
            return result + "\n\n" + details, overlay_img

        except Exception as e:
            return f"❌ Error: {str(e)}", None


def create_demo():
    """Create minimal Gradio interface"""
    classifier = XrayClassifier()

    def load_val_image(choice):
        if not choice or not classifier.val_images:
            return None

        filename = choice.split(" (")[0]
        for path, _ in classifier.val_images:
            if os.path.basename(str(path)) == filename:
                return Image.open(path)
        return None

    def predict_wrapper(image):
        """Wrapper that ensures we always return 2 values"""
        try:
            result = classifier.predict(image)
            if isinstance(result, tuple) and len(result) == 2:
                return result
            else:
                return str(result), None
        except Exception as e:
            return f"❌ Error: {str(e)}", None

    with gr.Blocks(title="🩻 X-ray Fracture Detection") as demo:
        gr.Markdown("# 🩻 X-ray Bone Fracture Detection")
        gr.Markdown("Upload an X-ray image or select from validation dataset")

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="X-ray Image", type="pil", height=400)

                if classifier.val_images:
                    gr.Markdown("### Select validation image:")
                    choices = [
                        f"{os.path.basename(path)} ({'FRACTURE' if label else 'NORMAL'})"
                        for path, label in classifier.val_images
                    ]
                    val_selector = gr.Dropdown(
                        choices=choices, label="Validation Images", filterable=True
                    )
                    load_btn = gr.Button("Load Image")

            with gr.Column():
                result_output = gr.Markdown(label="Diagnosis Result")
                gradcam_output = gr.Image(
                    label="🔥 GradCAM Heatmap Overlay", type="pil", height=400
                )

        # Event handlers
        image_input.change(
            fn=predict_wrapper,
            inputs=image_input,
            outputs=[result_output, gradcam_output],
        )

        if classifier.val_images:
            load_btn.click(fn=load_val_image, inputs=val_selector, outputs=image_input)

        gr.Markdown("**⚠️ For educational/research purposes only**")

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="fracture-xray", help="W&B project name")
    parser.add_argument("--host", default="0.0.0.0", help="Host address")
    parser.add_argument("--port", type=int, default=7860, help="Port")
    parser.add_argument("--share", action="store_true", help="Create public URL")

    args = parser.parse_args()

    demo = create_demo()
    print(f"🚀 Starting demo on http://{args.host}:{args.port}")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
import numpy as np
import cv2
from PIL import Image

def find_target_layer(model, model_name: str):
    """Find the appropriate target layer for GradCAM based on model architecture"""
    name = (model_name or "").lower()

    # Get all named modules for debugging
    named_modules = dict(model.named_modules())

    if "resnet" in name:
        # For ResNet models, use the last convolutional layer
        if "layer4" in named_modules:
            return named_modules["layer4"]
        elif "0.layer4" in named_modules:  # Sequential wrapper
            return named_modules["0.layer4"]

    if "efficientnet" in name:
        # For EfficientNet, find the last feature block
        for name, module in reversed(list(named_modules.items())):
            if "features" in name and len(list(module.children())) == 0:
                return module
        # Fallback to last conv layer
        return list(model.modules())[-3]

    if "vit" in name or "swin" in name:
        # For Vision Transformers, use the last attention block
        for name, module in reversed(list(named_modules.items())):
            if "norm" in name or "ln" in name:
                return module
        return None

    # Generic fallback: find the last convolutional layer
    conv_layers = []
    for name, module in named_modules.items():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            conv_layers.append(module)

    return conv_layers[-1] if conv_layers else None

def create_beautiful_overlay(rgb_image, grayscale_cam, alpha=0.6, colormap=cv2.COLORMAP_JET):
    """Create a beautiful GradCAM overlay with enhanced visualization"""

    # Ensure rgb_image is in the right format
    if isinstance(rgb_image, torch.Tensor):
        rgb_image = rgb_image.cpu().numpy()
    if rgb_image.max() <= 1.0:
        rgb_image = (rgb_image * 255).astype(np.uint8)

    # Get target dimensions from rgb_image
    target_height, target_width = rgb_image.shape[:2]

    # Resize grayscale_cam to match rgb_image dimensions
    if grayscale_cam.shape != (target_height, target_width):
        grayscale_cam = cv2.resize(grayscale_cam, (target_width, target_height))

    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * grayscale_cam), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = heatmap.astype(np.float32) / 255.0

    # Ensure heatmap matches rgb_image dimensions exactly
    if heatmap.shape != rgb_image.shape:
        heatmap = cv2.resize(heatmap, (target_width, target_height))
        if len(rgb_image.shape) == 3 and heatmap.ndim == 2:
            heatmap = np.stack([heatmap] * 3, axis=-1)

    # Normalize rgb_image
    rgb_image_norm = rgb_image.astype(np.float32) / 255.0

    # Ensure both arrays have the same shape before blending
    if rgb_image_norm.shape != heatmap.shape:
        print(f"Shape mismatch: rgb_image_norm {rgb_image_norm.shape}, heatmap {heatmap.shape}")
        # Resize heatmap to match rgb_image_norm
        heatmap = cv2.resize(heatmap, (rgb_image_norm.shape[1], rgb_image_norm.shape[0]))
        if len(rgb_image_norm.shape) == 3 and len(heatmap.shape) == 2:
            heatmap = np.stack([heatmap] * 3, axis=-1)

    # Create overlay with better blending
    overlay = alpha * heatmap + (1 - alpha) * rgb_image_norm
    overlay = np.clip(overlay, 0, 1)

    # Enhance contrast for medical images
    overlay = enhance_medical_image(overlay)

    return overlay

def enhance_medical_image(image):
    """Enhance contrast and brightness for medical X-ray images"""
    # Convert to grayscale for processing
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
    else:
        gray = image.astype(np.float32)

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced_gray = clahe.apply((gray * 255).astype(np.uint8))

    # Convert back to color if needed
    if len(image.shape) == 3:
        enhanced = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        enhanced = enhanced.astype(np.float32) / 255.0

        # Blend with original color information
        enhanced = 0.7 * enhanced + 0.3 * image
    else:
        enhanced = enhanced_gray.astype(np.float32) / 255.0

    return np.clip(enhanced, 0, 1)

def simple_gradcam_fallback(model, input_tensor, rgb_image):
    """Simple GradCAM fallback using vanilla approach"""
    try:
        # Get the last convolutional layer
        conv_layers = []
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layers.append(module)

        if not conv_layers:
            print("No conv layers found for simple GradCAM")
            return rgb_image

        # Simple gradient computation
        model.eval()
        input_tensor.requires_grad_(True)

        # Forward pass
        output = model(input_tensor)

        # Backward pass
        model.zero_grad()
        if output.dim() > 1:
            output = output.mean()  # Reduce to scalar for backward
        output.backward(retain_graph=True)

        # Get gradients and activations
        gradients = input_tensor.grad.data

        # Create simple heatmap from gradients
        heatmap = torch.mean(torch.abs(gradients), dim=1, keepdim=True)

        # Get target dimensions
        target_height, target_width = rgb_image.shape[:2]

        # Resize heatmap to match image dimensions
        heatmap = torch.nn.functional.interpolate(
            heatmap, size=(target_height, target_width), mode='bilinear', align_corners=False
        )
        heatmap = heatmap.squeeze().cpu().numpy()

        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        return create_beautiful_overlay(rgb_image, heatmap)

    except Exception as e:
        print(f"Simple GradCAM fallback failed: {e}")
        import traceback
        print(f"Fallback traceback: {traceback.format_exc()}")
        return rgb_image

def gradcam_on_image(model, input_tensor, rgb_image, model_name, use_pp=False, return_cam=False):
    """Generate GradCAM visualization with beautiful overlay"""
    try:
        target_layer = find_target_layer(model, model_name)

        if target_layer is None:
            print(f"Warning: Could not find target layer for {model_name}, using default")
            # Fallback to the last feature layer
            modules = list(model.modules())
            for module in reversed(modules):
                if isinstance(module, (torch.nn.Conv2d, torch.nn.BatchNorm2d)):
                    target_layer = module
                    break

        if target_layer is None:
            print("Using simple GradCAM fallback")
            return simple_gradcam_fallback(model, input_tensor, rgb_image)

        cam_cls = GradCAMPlusPlus if use_pp else GradCAM

        try:
            # Try new API first
            cam = cam_cls(model=model, target_layers=[target_layer])
        except TypeError:
            # Try old API with use_cuda parameter
            cam = cam_cls(model=model, target_layers=[target_layer], use_cuda=input_tensor.is_cuda)

        # Generate GradCAM
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)

        # Handle different return formats
        if isinstance(grayscale_cam, list):
            grayscale_cam = grayscale_cam[0]
        elif isinstance(grayscale_cam, np.ndarray) and len(grayscale_cam.shape) > 2:
            grayscale_cam = grayscale_cam[0]  # Take first batch item

        # Ensure grayscale_cam is 2D
        if isinstance(grayscale_cam, np.ndarray) and len(grayscale_cam.shape) > 2:
            grayscale_cam = np.mean(grayscale_cam, axis=-1)  # Average across channels if needed

        # Validate dimensions
        if not isinstance(grayscale_cam, np.ndarray):
            print(f"Warning: grayscale_cam is not numpy array: {type(grayscale_cam)}")
            return simple_gradcam_fallback(model, input_tensor, rgb_image)

        if len(grayscale_cam.shape) != 2:
            print(f"Warning: grayscale_cam has wrong dimensions: {grayscale_cam.shape}")
            return simple_gradcam_fallback(model, input_tensor, rgb_image)

        # Create beautiful overlay
        overlay = create_beautiful_overlay(rgb_image, grayscale_cam)

        if return_cam:
            return overlay, grayscale_cam
        return overlay

    except Exception as e:
        print(f"GradCAM failed, using simple fallback: {e}")
        return simple_gradcam_fallback(model, input_tensor, rgb_image)

def gradcam_explain_prediction(model, input_tensor, rgb_image, model_name="unknown", threshold=0.5):
    """Generate GradCAM explanation with prediction details"""

    # Get prediction
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        prob = torch.sigmoid(logits).item()

    # Generate GradCAM
    overlay, raw_cam = gradcam_on_image(
        model, input_tensor, rgb_image, model_name,
        use_pp=True, return_cam=True
    )

    # Create explanation text
    prediction = "FRACTURE" if prob > threshold else "NORMAL"
    confidence = prob if prob > threshold else (1 - prob)

    explanation = {
        "prediction": prediction,
        "confidence": confidence,
        "probability": prob,
        "overlay": overlay,
        "heatmap": raw_cam,
        "threshold": threshold
    }

    return explanation

"""Grad-CAM primitives for the fixed three-network research ensemble."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms

from preprocess_dataset import MEAN, STD

LAYER_NAMES = {
    "resnet50": "layer4.2",
    "densenet121": "features.norm5",
    "efficientnet_b0": "features.8",
}
SIZE = (224, 224)

def image_tensor(image):
    transform = transforms.Compose([
        transforms.Resize(SIZE, antialias=True),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    return transform(image.convert("RGB")).unsqueeze(0)

def target_layer(model, name):
    return model.get_submodule(LAYER_NAMES[name])

def normalize_cam(cam):
    """Normalize each resized map; constant/empty maps remain all zero."""
    if not torch.isfinite(cam).all():
        raise ValueError("Non-finite Grad-CAM activation")
    cam = cam - cam.min()
    high = cam.max()
    if high.item() <= 1e-12:
        return torch.zeros_like(cam)
    return cam / high

def gradcam(model, name, x, class_index):
    """Return class-logit Grad-CAM and glaucoma softmax score from one forward.

    Capture the final spatial feature tensor. Returning an identity clone from
    the forward hook prevents DenseNet's subsequent in-place ReLU from mutating
    the saved activation, while preserving logits and gradient connectivity.
    Model mode and parameters are not changed by this procedure.
    """
    if class_index not in (0, 1) or x.shape != (1, 3, *SIZE):
        raise ValueError("Expected one 224x224 RGB tensor and binary target class")
    if model.training:
        raise ValueError("Use model.eval() before Grad-CAM")
    saved = []
    def capture(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise RuntimeError("Expected a final spatial feature tensor")
        saved.append(output)
        return output.clone()
    handle = target_layer(model, name).register_forward_hook(capture)
    try:
        with torch.enable_grad():
            inp = x.detach().requires_grad_(True)
            logits = model(inp)
            if logits.shape != (1, 2) or len(saved) != 1 or not torch.isfinite(logits).all():
                raise RuntimeError("Unexpected Grad-CAM forward pass")
            feature = saved[0]
            gradient, = torch.autograd.grad(logits[0, class_index], feature)
            if not torch.isfinite(gradient).all():
                raise ValueError("Non-finite Grad-CAM gradient")
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feature).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=SIZE, mode="bilinear", align_corners=False)[0, 0]
            cam = normalize_cam(cam.detach())
            score = float(logits.detach().float().softmax(1)[0, 1])
            return cam.cpu().numpy().astype(np.float32), score
    finally:
        handle.remove()

def load_trained(name, weights_path, expected_sha):
    from train import create_model
    from workflow import sha256
    if sha256(weights_path) != expected_sha:
        raise RuntimeError(f"Weight digest mismatch: {name}")
    model = create_model(name, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model

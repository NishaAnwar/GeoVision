"""Grad-CAM (Selvaraju et al., 2017), written from scratch with PyTorch hooks."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, layer, x: torch.Tensor, class_idx: int | None = None):
    """x has shape (1, 3, H, W). Returns (heatmap in [0, 1], class probabilities)."""
    store = {}

    def hook(_module, _inputs, output):
        store["act"] = output
        output.register_hook(lambda g: store.update(grad=g))

    handle = layer.register_forward_hook(hook)
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(x.clone().requires_grad_(True))
            if class_idx is None:
                class_idx = int(logits.argmax(1))
            model.zero_grad()
            logits[0, class_idx].backward()
    finally:
        handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)  # channel importance
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam, logits.softmax(1)[0].detach().cpu().numpy()


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend the heatmap onto an RGB uint8 image of the same size."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(heat, alpha, img, 1 - alpha, 0)

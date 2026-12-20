"""Grad-CAM spatial explainability utilities for EfficientNet + Transformer deepfake detector."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Resolve the final spatial convolutional feature layer in the EfficientNet backbone."""
    backbone_wrapper = getattr(model, "backbone", model)
    inner_backbone = getattr(backbone_wrapper, "backbone", backbone_wrapper)

    for attr in ("bn2", "conv_head"):
        layer = getattr(inner_backbone, attr, None)
        if isinstance(layer, nn.Module):
            return layer

    last_conv: nn.Module | None = None
    for module in inner_backbone.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No convolutional layer found for Grad-CAM.")
    return last_conv


def compute_clip_gradcam(
    model: nn.Module,
    clip_tensor: torch.Tensor,
    target_class: str = "fake",
) -> List[np.ndarray]:
    """
    Compute per-frame Grad-CAM heatmaps for a single video clip.

    Args:
        model: DeepfakeDetector instance in eval mode.
        clip_tensor: Input tensor of shape [1, T, C, H, W].
        target_class: "fake" (positive logit) or "real" (negative logit).

    Returns:
        List of T 2D float32 numpy arrays in [0.0, 1.0].
    """
    if clip_tensor.ndim != 5 or clip_tensor.shape[0] != 1:
        raise ValueError("clip_tensor must have shape [1, T, C, H, W].")

    target_layer = resolve_gradcam_target_layer(model)
    captured: dict[str, torch.Tensor] = {}

    def _forward_hook(_module: nn.Module, _inputs, output: torch.Tensor) -> None:
        captured["activations"] = output

    handle = target_layer.register_forward_hook(_forward_hook)
    try:
        with torch.enable_grad():
            clip_input = clip_tensor.detach().clone().requires_grad_(True)
            logits = model(clip_input).view(-1)
            score = logits[0] if target_class.lower() == "fake" else -logits[0]

            activations = captured.get("activations")
            if activations is None or activations.ndim != 4:
                raise RuntimeError("Failed to capture 4D spatial activations for Grad-CAM.")

            grads = torch.autograd.grad(
                outputs=score,
                inputs=activations,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )[0]

            weights = grads.mean(dim=(2, 3), keepdim=True)
            raw_cams = F.relu((weights * activations).sum(dim=1))  # [T, h, w]
            cams_np = raw_cams.detach().float().cpu().numpy()
    finally:
        handle.remove()

    normalized: List[np.ndarray] = []
    for cam in cams_np:
        cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        normalized.append(cam.astype(np.float32))
    return normalized


def render_gradcam_overlay(
    face_bgr: np.ndarray,
    cam_2d: np.ndarray,
    max_alpha: float = 0.58,
) -> np.ndarray:
    """
    Blend a normalized [0, 1] Grad-CAM heatmap onto a BGR face crop using
    intensity-weighted blending so low-attention areas stay crisp.
    """
    height, width = face_bgr.shape[:2]
    cam_resized = cv2.resize(
        cam_2d.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    ksize = max(5, int(round(min(height, width) * 0.06)) | 1)
    cam_smooth = cv2.GaussianBlur(cam_resized, (ksize, ksize), 0)
    c_max = float(cam_smooth.max())
    if c_max > 1e-8:
        cam_smooth = cam_smooth / c_max

    heatmap_uint8 = np.uint8(np.clip(cam_smooth * 255.0, 0, 255))
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)

    alpha = (np.clip(cam_smooth, 0.0, 1.0) ** 0.85) * float(max_alpha)
    alpha_3ch = alpha[:, :, np.newaxis]

    blended = (
        face_bgr.astype(np.float32) * (1.0 - alpha_3ch)
        + heatmap_bgr.astype(np.float32) * alpha_3ch
    )
    return np.clip(blended, 0, 255).astype(np.uint8)

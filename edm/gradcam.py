"""
edm/gradcam.py
~~~~~~~~~~~~~~
Grad-CAM++ implementation for the Plant Disease Detector.

Critical design constraint (Bug 1 fix):
  - generate() backprops from logits[0, class_idx] — the RAW pre-softmax score
    for the target class.
  - Softmax is NEVER called inside this module.
  - This avoids the gradient saturation problem caused by backpropping through
    the softmax denominator (which couples all classes and distorts the heatmap).

References:
  - Grad-CAM++: Chattopadhay et al., WACV 2018
  - Localization evaluation: Selvaraju et al. (original Grad-CAM, ICCV 2017)
"""

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))


class GradCAMPlusPlus:
    """
    Grad-CAM++ visualisation for a CNN classifier.

    Usage:
        model = build_model(num_classes=38)
        target_layer = model.get_last_conv_layer()
        gradcam = GradCAMPlusPlus(model, target_layer)

        image_tensor = ...   # [1, 3, 224, 224]
        heatmap = gradcam.generate(image_tensor, class_idx=5)
        regions = gradcam.get_hot_regions(heatmap, threshold=0.20)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Call this when the GradCAMPlusPlus object is no longer needed."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def generate(self, image_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Compute the Grad-CAM++ heatmap for *class_idx*.

        Args:
            image_tensor: Preprocessed image tensor, shape [1, 3, H, W].
            class_idx:    Target class index (integer, from model output).

        Returns:
            heatmap: Float32 ndarray of shape [H', W'] (same spatial size as
                     target_layer output), values in [0, 1].

        Design note:
            We backprop the gradient of ``logits[0, class_idx]`` — the raw
            pre-softmax score for the target class — NOT through softmax.
            Softmax saturates gradients by coupling all classes through the
            normalisation denominator, producing weaker and less localised
            activation maps. Raw logit gradients are sharper and better
            localised (standard practice in Grad-CAM literature).
        """
        self.model.eval()
        image_tensor = image_tensor.requires_grad_(False)

        # Forward pass — returns raw logits
        self.model.zero_grad()
        logits = self.model(image_tensor)  # shape: [1, num_classes]

        # Backprop from the raw logit score for the target class ONLY
        # (not through softmax — avoids denominator coupling)
        target_score = logits[0, class_idx]
        target_score.backward()

        # Grad-CAM++ weight computation
        # activations: [1, C, h, w]  gradients: [1, C, h, w]
        activations = self._activations  # [1, C, h, w]
        gradients = self._gradients      # [1, C, h, w]

        if activations is None or gradients is None:
            raise RuntimeError("Hooks did not fire. Ensure target_layer is in the forward path.")

        # Grad-CAM++ alpha weights (Chattopadhay et al. eq. 19)
        grads_sq = gradients ** 2
        grads_cu = gradients ** 3
        # Denominator: 2 * grad^2 + activations * grad^3 summed over spatial dims
        denom = 2.0 * grads_sq + activations * grads_cu
        denom = denom.sum(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = grads_sq / denom  # [1, C, h, w]

        # Weights: ReLU(sum of alpha * gradient) over spatial dims
        weights = (alpha * torch.relu(gradients)).sum(dim=(2, 3))  # [1, C]

        # Weighted combination of activation maps
        cam = (weights[:, :, None, None] * activations).sum(dim=1)  # [1, h, w]
        cam = torch.relu(cam).squeeze(0)  # [h, w]

        # Normalise to [0, 1]
        cam_np = cam.cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np.astype(np.float32)

    def get_hot_regions(
        self,
        heatmap: np.ndarray,
        original_size: tuple[int, int],
        threshold: float = 0.20,
        min_area: int = 100,
    ) -> list[dict]:
        """
        Threshold the heatmap and extract discrete hot-region bounding boxes.

        Args:
            heatmap:       Float32 ndarray [h, w], values in [0, 1].
            original_size: (width, height) of the original input image for
                           scaling the bounding boxes back.
            threshold:     Activation percentile threshold (top N% = hot).
            min_area:      Minimum contour area in pixels (after upsampling) to
                           be counted as a hot region.

        Returns:
            List of dicts, each containing:
                bbox:            [x, y, w, h] in original image coordinates
                centroid:        [cx, cy] in original image coordinates
                mean_activation: mean activation value in this region
        """
        orig_w, orig_h = original_size

        # Upsample to original image resolution
        heatmap_up = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Binary mask: pixels above the threshold value
        thresh_value = heatmap_up.max() * threshold
        binary = (heatmap_up >= thresh_value).astype(np.uint8) * 255

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w // 2
            cy = y + h // 2

            mask = np.zeros_like(heatmap_up, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mean_act = float(heatmap_up[mask == 255].mean())

            regions.append({
                "bbox": [int(x), int(y), int(w), int(h)],
                "centroid": [int(cx), int(cy)],
                "mean_activation": round(mean_act, 4),
                "area_px": int(area),
            })

        # Sort by mean activation descending
        regions.sort(key=lambda r: r["mean_activation"], reverse=True)
        return regions

    def overlay_on_image(
        self,
        image_np: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Blend heatmap onto the original image as a coloured overlay.

        Args:
            image_np: BGR image ndarray [H, W, 3], uint8.
            heatmap:  Float32 ndarray [h, w], values in [0, 1].
            alpha:    Blend weight for the heatmap layer.
            colormap: OpenCV colormap (default JET; use COLORMAP_SUMMER for green).

        Returns:
            Blended BGR image ndarray [H, W, 3], uint8.
        """
        h, w = image_np.shape[:2]
        heatmap_up = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        heatmap_uint8 = (heatmap_up * 255).astype(np.uint8)
        coloured = cv2.applyColorMap(heatmap_uint8, colormap)
        overlay = cv2.addWeighted(image_np, 1 - alpha, coloured, alpha, 0)
        return overlay

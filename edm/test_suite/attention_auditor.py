"""
edm/test_suite/attention_auditor.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Computes the Attention Auditor metrics — IoU and Pointing Game — for a
single (heatmap, ground-truth bounding box) pair.

Both metrics are reported per image:
  - IoU (primary):        Intersection-over-Union between the binarised
                          Grad-CAM hot-region mask and the PlantDoc gt bbox.
  - Pointing Game (secondary): whether the peak heatmap activation falls
                          inside the gt bbox.

See Section 13.1 of the spec for why both are needed:
  - IoU is the field-standard metric (directly comparable to Grad-CAM paper).
  - Pointing Game is more tolerant of irregular/diffuse lesion shapes.
  - Low IoU but Pointing Game hit → attention is roughly right, just diffuse.
  - Both miss → strong shortcut-learning signal.
"""

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class AttentionAuditor:
    """
    Computes per-image Grad-CAM localisation quality metrics.

    Args:
        gradcam_threshold: Top-N fraction of heatmap treated as the hot-region
                           mask for IoU computation. Default 0.20.
    """

    def __init__(self, gradcam_threshold: float = 0.20):
        self._threshold = gradcam_threshold

    def _binarise_heatmap(
        self, heatmap: np.ndarray, image_size: tuple[int, int]
    ) -> np.ndarray:
        """
        Upsample heatmap to image_size and apply threshold to produce
        a binary mask (uint8, values 0 or 255).

        Args:
            heatmap:    Float32 [h, w] array, values in [0, 1].
            image_size: (width, height) of the original image.

        Returns:
            Binary mask uint8 [H, W].
        """
        w, h = image_size
        upsampled = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        thresh_value = upsampled.max() * self._threshold
        binary = (upsampled >= thresh_value).astype(np.uint8) * 255
        return binary

    def compute_iou(
        self,
        heatmap: np.ndarray,
        gt_bbox: list[int],
        image_size: tuple[int, int],
    ) -> float:
        """
        Compute IoU between the binarised Grad-CAM mask and the gt bounding box.

        Args:
            heatmap:    Float32 [h, w] heatmap from GradCAMPlusPlus.generate().
            gt_bbox:    [xmin, ymin, xmax, ymax] ground-truth bbox in image coords.
            image_size: (width, height) of the original image.

        Returns:
            IoU score in [0, 1].
        """
        w, h = image_size
        binary_mask = self._binarise_heatmap(heatmap, image_size)

        # GT bbox mask
        xmin, ymin, xmax, ymax = [max(0, int(v)) for v in gt_bbox]
        xmax = min(xmax, w)
        ymax = min(ymax, h)
        gt_mask = np.zeros((h, w), dtype=np.uint8)
        gt_mask[ymin:ymax, xmin:xmax] = 255

        # IoU
        intersection = np.logical_and(binary_mask > 0, gt_mask > 0).sum()
        union = np.logical_or(binary_mask > 0, gt_mask > 0).sum()

        if union == 0:
            return 0.0
        return float(intersection) / float(union)

    def compute_pointing_game(
        self,
        heatmap: np.ndarray,
        gt_bbox: list[int],
        image_size: tuple[int, int],
    ) -> bool:
        """
        Pointing Game metric: True if the peak heatmap activation falls
        inside the ground-truth bounding box.

        Args:
            heatmap:    Float32 [h, w] heatmap from GradCAMPlusPlus.generate().
            gt_bbox:    [xmin, ymin, xmax, ymax] ground-truth bbox in image coords.
            image_size: (width, height) of the original image.

        Returns:
            True if the heatmap peak is inside the gt bbox.
        """
        w, h = image_size
        upsampled = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

        # Find peak location
        peak_idx = np.unravel_index(upsampled.argmax(), upsampled.shape)
        peak_y, peak_x = int(peak_idx[0]), int(peak_idx[1])

        xmin, ymin, xmax, ymax = [int(v) for v in gt_bbox]
        return (xmin <= peak_x <= xmax) and (ymin <= peak_y <= ymax)

    def score(
        self,
        heatmap: np.ndarray,
        gt_bbox: list[int],
        image_size: tuple[int, int],
    ) -> dict:
        """
        Compute both IoU and Pointing Game for a single image.

        Args:
            heatmap:    Float32 [h, w] heatmap.
            gt_bbox:    [xmin, ymin, xmax, ymax].
            image_size: (width, height) of original image.

        Returns:
            {"iou": float, "pointing_game_hit": bool}
        """
        iou = self.compute_iou(heatmap, gt_bbox, image_size)
        pg_hit = self.compute_pointing_game(heatmap, gt_bbox, image_size)
        return {
            "iou": round(iou, 4),
            "pointing_game_hit": bool(pg_hit),
        }

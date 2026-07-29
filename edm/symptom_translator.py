"""
edm/symptom_translator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
Rule-based Symptom Translator.

Converts Grad-CAM hot regions into plain-language symptom descriptions.

Two-step process (Minor Fix 3 — leaf-relative location is explicit):

  Step 1 — Leaf body segmentation:
    Convert the image crop to HSV. Threshold on the green+yellow hue band
    (H: 25–95°) plus minimum saturation to exclude white/grey background.
    Dilate the mask and find the largest connected component — this becomes
    the "leaf body" bounding box used for all positional calculations.

  Step 2 — Leaf-relative position:
    Express the hot region centroid as a fraction of the leaf body bounding
    box, not the image frame. This produces meaningful location labels
    ("margin_edge", "interveinal", "margin_top", "central", "margin_bottom")
    even when the leaf does not fill the image.

The (location, color_signature, shape_signature) tuple is then looked up in
data/disease_vocab.json to produce a plain-language description string.
"""

import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


class SymptomTranslator:
    """
    Translates Grad-CAM hot regions into plain-language symptom descriptions.

    Args:
        vocab_path: Path to data/disease_vocab.json.
    """

    def __init__(self, vocab_path: str = "data/disease_vocab.json"):
        with open(vocab_path, "r") as f:
            self._vocab: dict = json.load(f)
        # Remove meta-comment key
        self._vocab.pop("_comment", None)

    # ------------------------------------------------------------------
    # Step 1: Leaf body segmentation
    # ------------------------------------------------------------------

    def _segment_leaf_body(self, image_bgr: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """
        Segment the leaf from the background using HSV green/yellow thresholding.

        Returns (x, y, w, h) bounding box of the largest green component,
        or None if no green region is found (non-leaf image, or very diseased).
        """
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        # Green + yellow hue band (OpenCV H range: 0-179, so 25°→85° = 12→43 in OpenCV)
        # We use a slightly wider band to catch yellowed diseased leaves
        lower = np.array([10, 40, 25], dtype=np.uint8)   # H=20°, S=40/255, V=25/255
        upper = np.array([90, 255, 255], dtype=np.uint8)  # H=180°
        mask = cv2.inRange(hsv, lower, upper)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 500:
            return None

        x, y, w, h = cv2.boundingRect(largest)
        return (x, y, w, h)

    # ------------------------------------------------------------------
    # Step 2: Leaf-relative location of hot region
    # ------------------------------------------------------------------

    def _leaf_relative_location(
        self,
        centroid: list[int],
        leaf_bbox: tuple[int, int, int, int],
    ) -> str:
        """
        Express centroid position as a leaf-relative location label.

        Vertical zones (thirds of leaf bbox height):
            top third    → "margin_top"
            middle third → "central"
            bottom third → "margin_bottom"

        Horizontal zones:
            outer 20% of leaf bbox width on either side → "margin_edge"
            inner 60%                                   → "interveinal"

        Returns one of: "margin_top", "central", "margin_bottom",
                        "margin_edge" (overrides vertical if at edge).
        """
        lx, ly, lw, lh = leaf_bbox
        cx, cy = centroid

        # Clamp centroid to leaf bbox
        cx_rel = max(lx, min(cx, lx + lw))
        cy_rel = max(ly, min(cy, ly + lh))

        # Horizontal: edge detection
        edge_band = 0.20
        h_frac = (cx_rel - lx) / max(lw, 1)
        if h_frac < edge_band or h_frac > (1 - edge_band):
            return "margin_edge"

        # Vertical: thirds
        v_frac = (cy_rel - ly) / max(lh, 1)
        if v_frac < 0.33:
            return "margin_top"
        elif v_frac < 0.67:
            return "central"
        else:
            return "margin_bottom"

    # ------------------------------------------------------------------
    # Color signature
    # ------------------------------------------------------------------

    def _color_signature(self, image_bgr: np.ndarray, bbox: list[int]) -> str:
        """
        Classify the dominant colour in the hot region using HSV clustering.

        Returns one of: brown_black, yellow_halo, dark_brown, water_soaked,
                        orange_red, tan_grey, olive_green, yellow_patch,
                        mosaic_green, pale_green, bronze_stippling, uniform_green.
        """
        x, y, w, h = bbox
        h_img = image_bgr.shape[0]
        w_img = image_bgr.shape[1]

        # Clip to image bounds
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img, x + w), min(h_img, y + h)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return "brown_black"

        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        h_vals = hsv_crop[:, 0]   # 0–179 in OpenCV
        s_vals = hsv_crop[:, 1]   # 0–255
        v_vals = hsv_crop[:, 2]   # 0–255

        mean_h = float(h_vals.mean())
        mean_s = float(s_vals.mean())
        mean_v = float(v_vals.mean())

        # Low saturation, dark → brown/black necrosis
        if mean_s < 60 and mean_v < 100:
            return "brown_black"
        # Low saturation, medium value → tan/grey
        if mean_s < 80 and 80 < mean_v < 180:
            return "tan_grey"
        # Low saturation, bright → grey/white centre (Septoria)
        if mean_s < 60 and mean_v > 150:
            return "grey_white_centre"
        # Orange-red hues → rust pustules
        if 0 <= mean_h <= 15 or 165 <= mean_h <= 179:
            return "orange_red"
        # Yellow-orange hue band
        if 15 < mean_h <= 35:
            if mean_s > 120:
                return "yellow_halo"
            return "yellow_patch"
        # Green hue
        if 35 < mean_h <= 90:
            if mean_v < 120:
                return "olive_green"
            if mean_s < 80:
                return "pale_green"
            return "uniform_green"
        # Blue-green → water soaked
        if 90 < mean_h <= 130:
            return "water_soaked"
        # Dark, moderately saturated → dark brown
        if mean_v < 80 and mean_s > 60:
            return "dark_brown"

        return "brown_black"

    # ------------------------------------------------------------------
    # Shape signature
    # ------------------------------------------------------------------

    def _shape_signature(self, image_bgr: np.ndarray, bbox: list[int]) -> str:
        """
        Classify lesion shape using contour statistics in the hot region.

        Returns one of: concentric_ring, circular, irregular, elongated,
                        rectangular, angular, diffuse, small_spot, large_blotch,
                        pustule, stippled.
        """
        x, y, w, h = bbox

        # Aspect ratio
        aspect = w / max(h, 1)
        area = w * h

        # Very elongated → elongated or rectangular
        if aspect > 2.5 or aspect < 0.4:
            # Check if margins are angular (rectangular for GLS)
            if 1.5 < aspect < 4.0:
                return "elongated"
            return "rectangular"

        if area < 1500:
            return "small_spot"

        # For larger regions, look for ring structure by analysing the crop
        crop_gray = cv2.cvtColor(
            image_bgr[max(0, y):y+h, max(0, x):x+w],
            cv2.COLOR_BGR2GRAY
        )
        if crop_gray.size == 0:
            return "irregular"

        # Check for concentric structure: radial variance in pixel values
        cy_c, cx_c = crop_gray.shape[0] // 2, crop_gray.shape[1] // 2
        radii = np.sqrt(
            (np.arange(crop_gray.shape[0])[:, None] - cy_c) ** 2 +
            (np.arange(crop_gray.shape[1])[None, :] - cx_c) ** 2
        ).astype(int)
        max_r = min(cx_c, cy_c)
        if max_r > 5:
            ring_means = []
            for r in range(0, max_r, max(1, max_r // 6)):
                ring_mask = (radii >= r) & (radii < r + max(1, max_r // 6))
                if ring_mask.sum() > 0:
                    ring_means.append(float(crop_gray[ring_mask].mean()))
            if len(ring_means) > 3:
                ring_var = float(np.var(ring_means))
                if ring_var > 200:
                    return "concentric_ring"

        if area > 8000:
            return "large_blotch"

        # Circularity from contour
        crop_thresh = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        cnts, _ = cv2.findContours(crop_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            perimeter = cv2.arcLength(cnt, True)
            cnt_area = cv2.contourArea(cnt)
            if perimeter > 0:
                circularity = 4 * np.pi * cnt_area / (perimeter ** 2)
                if circularity > 0.65:
                    return "circular"

        return "irregular"

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze_region(
        self,
        image_bgr: np.ndarray,
        bbox: list[int],
    ) -> dict:
        """
        Analyse a single hot region and return its feature tuple.

        Args:
            image_bgr: Full original image in BGR format [H, W, 3].
            bbox:      [x, y, w, h] bounding box of the hot region in image coords.

        Returns:
            dict with keys: location, color_signature, shape_signature.
        """
        # Step 1: Leaf body segmentation for leaf-relative position
        leaf_bbox = self._segment_leaf_body(image_bgr)
        cx = bbox[0] + bbox[2] // 2
        cy = bbox[1] + bbox[3] // 2

        if leaf_bbox is not None:
            location = self._leaf_relative_location([cx, cy], leaf_bbox)
        else:
            # Fallback: use image-frame thirds when leaf segmentation fails
            h, w = image_bgr.shape[:2]
            v_frac = cy / max(h, 1)
            h_frac = cx / max(w, 1)
            if h_frac < 0.15 or h_frac > 0.85:
                location = "margin_edge"
            elif v_frac < 0.33:
                location = "margin_top"
            elif v_frac < 0.67:
                location = "central"
            else:
                location = "margin_bottom"

        color = self._color_signature(image_bgr, bbox)
        shape = self._shape_signature(image_bgr, bbox)

        return {
            "location": location,
            "color_signature": color,
            "shape_signature": shape,
        }

    def translate(self, disease_id: str, region_features: dict) -> str:
        """
        Look up the plain-language description for a disease and region feature set.

        Args:
            disease_id:      Canonical disease id (e.g. "tomato_early_blight").
            region_features: Dict from analyze_region() with location, color_signature,
                             shape_signature keys.

        Returns:
            Plain-language description string.
        """
        if disease_id not in self._vocab:
            return (
                f"Activation detected in the {region_features.get('location', 'unknown')} "
                f"region — no vocabulary entry found for disease class '{disease_id}'."
            )

        vocab_entry = self._vocab[disease_id]
        vocab_map = vocab_entry.get("vocabulary", {})

        loc = region_features.get("location", "central")
        col = region_features.get("color_signature", "brown_black")
        shp = region_features.get("shape_signature", "irregular")

        # Try progressively less-specific keys
        for key in [
            f"{loc}|{col}|{shp}",
            f"{loc}|{col}",
            f"{loc}|{shp}",
            f"{col}|{shp}",
        ]:
            if key in vocab_map:
                return vocab_map[key]

        return vocab_map.get("default", vocab_entry.get("description", "Lesion detected."))

    def describe_all_regions(
        self,
        image_bgr: np.ndarray,
        hot_regions: list[dict],
        disease_id: str,
    ) -> str:
        """
        Produce a combined symptom description for all hot regions.

        Returns a single plain-language paragraph.
        """
        if not hot_regions:
            return "No significant lesion regions detected above the activation threshold."

        descriptions = []
        for i, region in enumerate(hot_regions[:3]):  # cap at 3 regions for readability
            features = self.analyze_region(image_bgr, region["bbox"])
            desc = self.translate(disease_id, features)
            descriptions.append(desc)

        # De-duplicate identical descriptions
        seen = set()
        unique = []
        for d in descriptions:
            if d not in seen:
                unique.append(d)
                seen.add(d)

        return " ".join(unique)

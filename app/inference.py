"""
app/inference.py
~~~~~~~~~~~~~~~~
Single-image inference entry point.

Includes:
  - LeafGate: HSV greenness check that runs BEFORE the classifier.
    Non-leaf images get confidence_flag="non_leaf_input" immediately — the
    classifier is never called, preventing fabricated confident diagnoses on
    OOD inputs.
  - Predictor: singleton-safe class that loads model weights once and reuses
    them across Flask requests.

Bug 1 fix: get_confidence(logits) is called here for display, NOT inside the
model or Grad-CAM. The Grad-CAM module receives the raw logits and backprops
from them directly.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.architecture import build_model, load_checkpoint, get_confidence, WeightsNotFoundError
from edm.gradcam import GradCAMPlusPlus
from edm.symptom_translator import SymptomTranslator
from edm.differential_reasoner import DifferentialReasoner
from edm.explanation import ExplanationBuilder


# ---------------------------------------------------------------------------
# LeafGate — OOD heuristic (Gap 2 fix)
# ---------------------------------------------------------------------------

class LeafGate:
    """
    Cheap HSV-based greenness heuristic that gates the classifier.

    Not a robust segmentation model — intentionally simple and fast.
    Purpose: prevent the softmax classifier from outputting a confident
    (but meaningless) prediction on clearly non-leaf images (chairs, hands,
    soil, etc.).

    Known limitation: will not catch all OOD images (e.g. green packaging).
    Disclosed in README.

    Bug fix (found via test_leaf_gate.py): hue_low/hue_high are OpenCV
    H-channel units (0-179), matching SymptomTranslator's own leaf
    segmentation band in edm/symptom_translator.py (lower=10, upper=90) --
    NOT true 0-360 degrees. Previously this constructor divided the config
    values by 2 under the assumption they were true degrees, which with the
    old config defaults (35/85) produced an effective OpenCV band of
    [17, 42] -- too far toward yellow, excluding genuinely healthy
    dark-green leaves (a saturated green pixel sits at H≈56 in OpenCV
    scale). Config defaults were updated to 25/95 to match this corrected,
    non-converted interpretation.
    """

    def __init__(
        self,
        green_ratio_threshold: float = 0.08,
        hue_low: int = 25,
        hue_high: int = 95,
        sat_min: float = 0.20,
        val_min: float = 0.10,
    ):
        self._threshold = green_ratio_threshold
        # hue_low/hue_high are ALREADY in OpenCV H-channel units (0-179) --
        # no /2 conversion here (see class docstring for the bug this fixes).
        self._h_low = int(hue_low)
        self._h_high = int(hue_high)
        self._s_min = int(sat_min * 255)
        self._v_min = int(val_min * 255)

    def check(self, image_bgr: np.ndarray) -> bool:
        """
        Returns True if the image passes the leaf gate (enough green pixels).
        Returns False if the image appears to be non-leaf.
        """
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        lower = np.array([self._h_low, self._s_min, self._v_min], dtype=np.uint8)
        upper = np.array([self._h_high, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        green_ratio = mask.sum() / 255.0 / max(image_bgr.shape[0] * image_bgr.shape[1], 1)
        return float(green_ratio) >= self._threshold


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class Predictor:
    """
    Singleton-safe inference wrapper.

    Loads model weights once on first use, then reuses across requests.
    Runs the full inference + EDM pipeline for a single image.

    Usage:
        predictor = Predictor(config)
        result = predictor.predict(image_path)
    """

    _instance: Optional["Predictor"] = None

    def __init__(self, config: dict):
        self._config = config
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._gradcam = None
        self._idx_to_disease: dict[int, str] = {}
        self._transform = None
        self._leaf_gate = LeafGate(
            green_ratio_threshold=config.get("inference", {}).get("leaf_gate_threshold", 0.08),
            hue_low=config.get("inference", {}).get("leaf_gate_hue_low", 25),
            hue_high=config.get("inference", {}).get("leaf_gate_hue_high", 95),
            sat_min=config.get("inference", {}).get("leaf_gate_sat_min", 0.20),
            val_min=config.get("inference", {}).get("leaf_gate_val_min", 0.10),
        )
        self._symptom_translator = SymptomTranslator(config["paths"]["disease_vocab"])
        self._differential_reasoner = DifferentialReasoner(
            confusion_pairs_path=config["paths"]["confusion_pairs"],
            confidence_gap_threshold=config.get("inference", {}).get("confidence_gap_threshold", 0.15),
        )
        self._explanation_builder = ExplanationBuilder(
            treatment_lookup_path=config["paths"]["treatment_lookup"],
            low_confidence_threshold=config.get("inference", {}).get("low_confidence_threshold", 0.50),
        )
        self._image_size = config["dataset"]["image_size"]
        self._top_k = config.get("inference", {}).get("top_k", 3)
        self._gradcam_threshold = config.get("gradcam", {}).get("threshold", 0.20)
        self._min_area = config.get("gradcam", {}).get("min_area", 100)

    def _load_model_if_needed(self):
        if self._model is not None:
            return  # Already loaded

        checkpoint_path = self._config["paths"]["checkpoint_best"]
        idx_map_path = Path(self._config["paths"]["checkpoint_dir"]) / "idx_to_class.json"

        # Load idx_to_class mapping
        if idx_map_path.exists():
            with open(idx_map_path) as f:
                raw = json.load(f)
            # raw is {str(idx): raw_label_string}
            # Load class_map to convert raw labels to disease_ids
            with open(self._config["paths"]["class_map"]) as f:
                class_map_raw = json.load(f)
            class_map = {k: v for k, v in class_map_raw.items() if not k.startswith("_")}
            self._idx_to_disease = {
                int(k): class_map.get(v, v) for k, v in raw.items()
            }
            num_classes = len(raw)
        else:
            # Fallback: infer from merged dir
            merged = Path(self._config["paths"]["data_merged"])
            num_classes = len([d for d in merged.iterdir() if d.is_dir()]) if merged.exists() else 38
            self._idx_to_disease = {}

        model = build_model(
            num_classes=num_classes,
            dropout=self._config["model"]["dropout"],
            pretrained=False,
        ).to(self._device)
        load_checkpoint(model, checkpoint_path, device=str(self._device))
        model.eval()

        self._model = model
        self._gradcam = GradCAMPlusPlus(model, model.get_last_conv_layer())
        self._transform = transforms.Compose([
            transforms.Resize(int(self._image_size * 1.15)),
            transforms.CenterCrop(self._image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, image_path: str) -> dict:
        """
        Run the full inference + EDM pipeline for a single image.

        Args:
            image_path: Path to the input image file.

        Returns:
            ExplanationJSON dict.
        """
        # --- Load image ---
        pil_img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = pil_img.size
        image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # --- LeafGate (Gap 2 fix) ---
        if not self._leaf_gate.check(image_bgr):
            return self._explanation_builder.build(
                top_k_classes=["non_leaf"],
                top_k_confidences=[1.0],
                symptom_description="",
                differential_reasoning="",
                hot_regions=[],
                heatmap_path=None,
                confidence_flag="non_leaf_input",
            )

        # --- Load model on demand ---
        self._load_model_if_needed()

        # --- Preprocess ---
        image_tensor = self._transform(pil_img).unsqueeze(0).to(self._device)

        # --- Forward pass (raw logits) ---
        with torch.no_grad():
            logits = self._model(image_tensor)

        # --- Softmax ONLY here, not inside model ---
        probs = get_confidence(logits).squeeze(0)
        k = min(self._top_k, probs.shape[0])
        top_k_result = torch.topk(probs, k)
        top_k_indices = top_k_result.indices.tolist()
        top_k_confs = [float(probs[i]) for i in top_k_indices]
        top_k_classes = [
            self._idx_to_disease.get(i, f"class_{i}") for i in top_k_indices
        ]

        predicted_class = top_k_classes[0]
        predicted_idx = top_k_indices[0]

        # --- Grad-CAM++ (backprops from raw logit — Bug 1 fix) ---
        heatmap = self._gradcam.generate(image_tensor, class_idx=predicted_idx)
        hot_regions = self._gradcam.get_hot_regions(
            heatmap,
            original_size=(orig_w, orig_h),
            threshold=self._gradcam_threshold,
            min_area=self._min_area,
        )

        # Save heatmap overlay
        heatmap_path = self._save_heatmap(image_bgr, heatmap)

        # --- Symptom Translator ---
        symptom_desc = self._symptom_translator.describe_all_regions(
            image_bgr, hot_regions, predicted_class
        )

        # --- Differential Reasoner ---
        diff_text = self._differential_reasoner.reason(top_k_classes, top_k_confs)

        # --- Assemble ExplanationJSON ---
        explanation = self._explanation_builder.build(
            top_k_classes=top_k_classes,
            top_k_confidences=top_k_confs,
            symptom_description=symptom_desc,
            differential_reasoning=diff_text,
            hot_regions=hot_regions,
            heatmap_path=heatmap_path,
            confidence_flag=None,  # ExplanationBuilder sets this from confidence
        )
        return explanation

    def _save_heatmap(self, image_bgr: np.ndarray, heatmap: np.ndarray) -> str:
        """Save heatmap overlay to a temp file; return its path."""
        import cv2
        overlay = self._gradcam.overlay_on_image(
            image_bgr, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET
        )
        upload_dir = Path(self._config["paths"].get("upload_tmp", "app/uploads"))
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"heatmap_{int(time.time()*1000)}.jpg"
        out_path = upload_dir / filename
        cv2.imwrite(str(out_path), overlay)
        return str(out_path)


def get_predictor(config: dict) -> Predictor:
    """Return a process-level singleton Predictor."""
    if Predictor._instance is None:
        Predictor._instance = Predictor(config)
    return Predictor._instance

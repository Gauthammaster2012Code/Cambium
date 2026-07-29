"""
edm/explanation.py
~~~~~~~~~~~~~~~~~~
Assembles the full ExplanationJSON from all EDM sub-components.

ExplanationJSON schema:
{
  "predicted_class":      str,        # canonical disease_id
  "display_name":         str,        # human-readable name
  "confidence":           float,      # softmax probability for top-1 [0,1]
  "top_k": [
    {"disease_id": str, "confidence": float}, ...
  ],
  "heatmap_path":         str | null, # path to saved heatmap overlay image
  "hot_regions":          list[dict], # from GradCAMPlusPlus.get_hot_regions()
  "symptom_description":  str,        # from SymptomTranslator
  "differential_reasoning": str,      # from DifferentialReasoner
  "treatment":            dict,       # from treatment_lookup.json
  "confidence_flag":      str | null  # null | "low_confidence" | "non_leaf_input"
}
"""

import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))


class ExplanationBuilder:
    """
    Assembles ExplanationJSON from inference outputs and EDM sub-modules.

    Args:
        treatment_lookup_path: Path to data/treatment_lookup.json.
        low_confidence_threshold: Below this probability → flag "low_confidence".
    """

    def __init__(
        self,
        treatment_lookup_path: str = "data/treatment_lookup.json",
        low_confidence_threshold: float = 0.50,
    ):
        with open(treatment_lookup_path, "r") as f:
            raw = json.load(f)
        raw.pop("_comment", None)
        self._treatments: dict = raw
        self._low_conf_threshold = low_confidence_threshold

    def build(
        self,
        top_k_classes: list[str],
        top_k_confidences: list[float],
        symptom_description: str,
        differential_reasoning: str,
        hot_regions: list[dict],
        heatmap_path: Optional[str] = None,
        confidence_flag: Optional[str] = None,
    ) -> dict:
        """
        Build and return the full ExplanationJSON dict.

        Args:
            top_k_classes:          Ordered list of disease_id strings, rank-1 first.
            top_k_confidences:      Corresponding softmax probabilities.
            symptom_description:    Output from SymptomTranslator.describe_all_regions().
            differential_reasoning: Output from DifferentialReasoner.reason().
            hot_regions:            Output from GradCAMPlusPlus.get_hot_regions().
            heatmap_path:           Path where heatmap overlay was saved (or None).
            confidence_flag:        Pre-set flag (e.g. "non_leaf_input") — if None,
                                    determined automatically from confidence.

        Returns:
            ExplanationJSON dict.
        """
        predicted_class = top_k_classes[0] if top_k_classes else "unknown"
        confidence = float(top_k_confidences[0]) if top_k_confidences else 0.0

        # Auto-set confidence_flag if not already set externally
        if confidence_flag is None:
            if confidence < self._low_conf_threshold:
                confidence_flag = "low_confidence"

        # Treatment lookup
        treatment = self._treatments.get(
            predicted_class,
            {
                "display_name": predicted_class.replace("_", " ").title(),
                "treatment": "No treatment data available for this class.",
                "cultural_practice": "",
                "notes": "",
            },
        )
        display_name = treatment.get("display_name", predicted_class.replace("_", " ").title())

        explanation = {
            "predicted_class": predicted_class,
            "display_name": display_name,
            "confidence": round(confidence, 4),
            "top_k": [
                {"disease_id": cls, "confidence": round(float(conf), 4)}
                for cls, conf in zip(top_k_classes, top_k_confidences)
            ],
            "heatmap_path": heatmap_path,
            "hot_regions": hot_regions,
            "symptom_description": symptom_description,
            "differential_reasoning": differential_reasoning,
            "treatment": treatment,
            "confidence_flag": confidence_flag,
            "evidence_summary": (
                f"The model highlighted {len(hot_regions)} region(s) on the image as evidence."
                if hot_regions else "No high-activation evidence regions were identified."
            ),
            "visual_signature": symptom_description or "No visual signature was identified.",
            "why_not_runner_up": differential_reasoning or "No runner-up comparison was available.",
        }

        return explanation

    def to_json(self, explanation: dict, indent: int = 2) -> str:
        """Serialise ExplanationJSON to a JSON string."""
        return json.dumps(explanation, indent=indent, default=str)

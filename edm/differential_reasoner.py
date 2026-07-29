"""
edm/differential_reasoner.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Table-driven Differential Reasoner.

Compares top-K predicted classes and produces a plain-language sentence
explaining what visual feature separated the top prediction from its closest
runner-up.

Logic:
  - If confidence gap (rank1 - rank2) < threshold (e.g. 15 pp):
    → find the confusion pair entry for (rank1, rank2) and cite the
      distinguishing visual feature that tipped the decision.
  - If gap >= threshold:
    → state what ruled out rank-2 with high confidence.

All reasoning is table-driven from data/confusion_pairs.json — no second
neural network, fully transparent and inspectable.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class DifferentialReasoner:
    """
    Produces differential reasoning text from top-K predictions.

    Args:
        confusion_pairs_path: Path to data/confusion_pairs.json.
        confidence_gap_threshold: Confidence difference (0-1) below which the
            close-call differential fires. Default 0.15 (15 percentage points).
    """

    def __init__(
        self,
        confusion_pairs_path: str = "data/confusion_pairs.json",
        confidence_gap_threshold: float = 0.15,
    ):
        with open(confusion_pairs_path, "r") as f:
            raw = json.load(f)
        raw.pop("_comment", None)
        self._pairs: dict = raw
        self._gap_threshold = confidence_gap_threshold

        # Build a fast lookup: frozenset({class_a, class_b}) → entry
        self._lookup: dict = {}
        for key, entry in self._pairs.items():
            pair_key = frozenset({entry["class_a"], entry["class_b"]})
            self._lookup[pair_key] = entry

    def _find_pair(self, class_a: str, class_b: str) -> dict | None:
        return self._lookup.get(frozenset({class_a, class_b}), None)

    def reason(
        self,
        top_k_classes: list[str],
        top_k_confidences: list[float],
    ) -> str:
        """
        Produce a differential reasoning sentence.

        Args:
            top_k_classes:      Ordered list of disease_id strings, rank-1 first.
            top_k_confidences:  Corresponding softmax probabilities (0-1).

        Returns:
            Plain-language differential reasoning string.
        """
        if not top_k_classes:
            return "No prediction available."

        rank1 = top_k_classes[0]
        conf1 = top_k_confidences[0]

        if len(top_k_classes) < 2:
            return (
                f"The model assigned {conf1*100:.1f}% confidence to this class "
                f"with no close runner-up."
            )

        rank2 = top_k_classes[1]
        conf2 = top_k_confidences[1]
        gap = conf1 - conf2

        pair = self._find_pair(rank1, rank2)

        if gap < self._gap_threshold:
            # Close call — cite the distinguishing feature
            if pair:
                feature = pair["distinguishing_feature"]
                low_conf_text = pair.get("low_confidence", "")
                return (
                    f"Close call ({conf1*100:.1f}% vs {conf2*100:.1f}% for "
                    f"{self._display(rank2)}): {low_conf_text} "
                    f"The key distinguishing feature is the {feature}."
                ).strip()
            else:
                return (
                    f"Close call ({conf1*100:.1f}% vs {conf2*100:.1f}% for "
                    f"{self._display(rank2)}): both classes are visually similar "
                    f"in this region. A field inspection is recommended."
                )
        else:
            # Clear winner — explain what ruled out rank-2
            if pair:
                # Which description applies to the predicted class?
                if pair["class_a"] == rank1:
                    ruling_out = pair.get("high_confidence_a", "")
                else:
                    ruling_out = pair.get("high_confidence_b", "")
                return (
                    f"{self._display(rank2)} was the runner-up "
                    f"({conf2*100:.1f}%). {ruling_out}"
                )
            else:
                return (
                    f"The runner-up was {self._display(rank2)} "
                    f"({conf2*100:.1f}%). The confidence gap of "
                    f"{gap*100:.1f} percentage points indicates the model "
                    f"clearly differentiated the two classes on this image."
                )

    @staticmethod
    def _display(disease_id: str) -> str:
        """Convert disease_id to a readable display name."""
        return disease_id.replace("_", " ").title()

"""
edm/test_suite/mistake_detector.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Classifies each misprediction by root cause.

Bug 2 fix — explicit priority order (mutually exclusive, reproducible):
  1. undertrained   (corpus-level fact, image-independent — checked first)
  2. shortcut_learning  (wrong prediction AND model looked at the wrong region)
  3. genuinely_hard     (wrong prediction AND model attended the correct region)

Bug 3 fix — Pointing Game is wired as a tie-breaker:
  When IoU sits within ±iou_boundary of iou_threshold, pointing_game_hit
  upgrades the classification from shortcut_learning to genuinely_hard.

The full signature passes both iou AND pointing_game_hit from AttentionAuditor.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class MistakeDetector:
    """
    Classifies mispredictions by root cause.

    Args:
        iou_threshold:          IoU below this → candidate for shortcut_learning.
        iou_boundary:           ±boundary around iou_threshold → Pointing Game
                                tie-break zone.
        undertrained_threshold: Training count for true_label below this → undertrained.
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        iou_boundary: float = 0.05,
        undertrained_threshold: int = 50,
    ):
        self._iou_threshold = iou_threshold
        self._iou_boundary = iou_boundary
        self._undertrained_threshold = undertrained_threshold

    def detect(
        self,
        predicted: str,
        true_label: str,
        iou: float,
        pointing_game_hit: bool,
        training_counts: dict,
    ) -> dict:
        """
        Classify a single prediction as correct or a typed mistake.

        Args:
            predicted:       Canonical disease_id predicted by the model.
            true_label:      Canonical disease_id from PlantDoc ground truth.
            iou:             IoU score from AttentionAuditor.
            pointing_game_hit: Pointing Game result from AttentionAuditor.
            training_counts: Dict mapping disease_id → int (number of training images).

        Returns:
            dict with keys:
                is_mistake: bool
                cause:      "correct" | "undertrained" | "shortcut_learning" | "genuinely_hard"
                iou:        float (echoed)
                pointing_game_hit: bool (echoed)
                true_label: str
                predicted:  str
        """
        is_mistake = (predicted != true_label)

        if not is_mistake:
            return {
                "is_mistake": False,
                "cause": "correct",
                "iou": iou,
                "pointing_game_hit": pointing_game_hit,
                "true_label": true_label,
                "predicted": predicted,
            }

        # ----------------------------------------------------------------
        # Priority 1 — undertrained
        # Checked first because it is a corpus-level fact independent of
        # this image's visual content. A model that has seen fewer than
        # undertrained_threshold examples of a class cannot be blamed for
        # shortcut learning on that class specifically.
        # ----------------------------------------------------------------
        true_count = training_counts.get(true_label, 0)
        if true_count < self._undertrained_threshold:
            return {
                "is_mistake": True,
                "cause": "undertrained",
                "iou": iou,
                "pointing_game_hit": pointing_game_hit,
                "true_label": true_label,
                "predicted": predicted,
                "training_count": true_count,
            }

        # ----------------------------------------------------------------
        # Priority 2 / 3 — shortcut_learning vs genuinely_hard
        # Split by IoU, with Pointing Game as tie-breaker in the boundary zone.
        # ----------------------------------------------------------------
        near_boundary = abs(iou - self._iou_threshold) < self._iou_boundary

        if near_boundary:
            # Tie-break: Pointing Game hit → model's peak attention was inside
            # the lesion, so attention is roughly correct → genuinely_hard.
            if pointing_game_hit:
                cause = "genuinely_hard"
            else:
                cause = "shortcut_learning"
        elif iou < self._iou_threshold:
            cause = "shortcut_learning"
        else:
            cause = "genuinely_hard"

        return {
            "is_mistake": True,
            "cause": cause,
            "iou": iou,
            "pointing_game_hit": pointing_game_hit,
            "true_label": true_label,
            "predicted": predicted,
            "training_count": true_count,
        }

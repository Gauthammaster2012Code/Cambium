"""
edm/test_suite/pattern_clusterer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Groups misprediction records into patterns by (predicted, true_label, cause, crop).

A "pattern" is a recurring mistake type — the same model confusing the same
pair of classes for the same root-cause reason. Each pattern aggregates:
  - frequency:         fraction of all PlantDoc test images affected
  - avg_iou:           mean IoU across all mistakes in this pattern
  - avg_training_count: mean training count for the true_label (for undertrained)
  - example_images:    up to 5 representative image filenames
"""

import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def _crop_from_disease_id(disease_id: str) -> str:
    """Extract crop name from disease_id (first segment before first underscore pair)."""
    parts = disease_id.split("_")
    return parts[0] if parts else "unknown"


class PatternClusterer:
    """
    Clusters mistake records into recurring patterns.

    Args:
        total_images: Total number of images in the PlantDoc test set,
                      used to compute frequency as a fraction.
    """

    def __init__(self, total_images: int):
        self._total = max(total_images, 1)

    def cluster(self, mistake_records: list[dict]) -> list[dict]:
        """
        Group mistake records into patterns.

        Args:
            mistake_records: List of dicts from MistakeDetector.detect(),
                             each with at least:
                             is_mistake, cause, predicted, true_label,
                             iou, pointing_game_hit, filename (optional).

        Returns:
            List of pattern dicts, unsorted. Pass to WeaknessProfiler for ranking.
        """
        # Group by (predicted, true_label, cause)
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for rec in mistake_records:
            if not rec.get("is_mistake"):
                continue
            key = (rec["predicted"], rec["true_label"], rec["cause"])
            groups[key].append(rec)

        patterns = []
        for (predicted, true_label, cause), recs in groups.items():
            n = len(recs)
            frequency = n / self._total
            avg_iou = sum(r["iou"] for r in recs) / n
            avg_training_count = (
                sum(r.get("training_count", 0) for r in recs) / n
            )
            example_images = [
                r["filename"] for r in recs[:5] if "filename" in r
            ]
            crop = _crop_from_disease_id(true_label)

            pattern_id = f"{crop}_{true_label}_predicted_as_{predicted}_{cause}"

            patterns.append({
                "pattern_id": pattern_id,
                "predicted": predicted,
                "true_label": true_label,
                "cause": cause,
                "crop": crop,
                "count": n,
                "frequency": round(frequency, 4),
                "avg_iou": round(avg_iou, 4),
                "avg_overlap_score": round(avg_iou, 4),  # alias for report compatibility
                "avg_training_count": round(avg_training_count, 1),
                "example_images": example_images,
            })

        return patterns

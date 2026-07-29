"""
tests/test_differential_reasoner.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for edm/differential_reasoner.py, using the real
data/confusion_pairs.json.
"""

import pytest

from edm.differential_reasoner import DifferentialReasoner


@pytest.fixture
def reasoner(project_root):
    return DifferentialReasoner(
        confusion_pairs_path=str(project_root / "data" / "confusion_pairs.json"),
        confidence_gap_threshold=0.15,
    )


def test_close_call_cites_distinguishing_feature(reasoner):
    text = reasoner.reason(
        top_k_classes=["tomato_early_blight", "tomato_late_blight", "tomato_healthy"],
        top_k_confidences=[0.52, 0.45, 0.03],  # gap = 0.07, below 0.15 threshold
    )
    assert "Close call" in text
    assert "ring" in text.lower()  # distinguishing_feature for this pair


def test_clear_winner_cites_ruling_out_reasoning(reasoner):
    text = reasoner.reason(
        top_k_classes=["tomato_early_blight", "tomato_late_blight", "tomato_healthy"],
        top_k_confidences=[0.90, 0.05, 0.05],  # gap = 0.85, well above threshold
    )
    assert "Close call" not in text
    assert "runner-up" in text.lower()


def test_no_confusion_pair_entry_falls_back_gracefully(reasoner):
    """
    A pair with no entry in confusion_pairs.json should still produce a
    coherent sentence rather than crashing or returning an empty string.
    """
    text = reasoner.reason(
        top_k_classes=["grape_black_rot", "strawberry_leaf_scorch"],
        top_k_confidences=[0.6, 0.5],  # gap = 0.1, close call, no known pair
    )
    assert text
    assert "grape black rot" in text.lower() or "strawberry leaf scorch" in text.lower()


def test_single_class_prediction_has_no_runner_up(reasoner):
    text = reasoner.reason(top_k_classes=["tomato_healthy"], top_k_confidences=[0.99])
    assert "no close runner-up" in text.lower()


def test_empty_prediction_returns_placeholder(reasoner):
    text = reasoner.reason(top_k_classes=[], top_k_confidences=[])
    assert "no prediction available" in text.lower()


def test_display_name_formatting():
    assert DifferentialReasoner._display("tomato_early_blight") == "Tomato Early Blight"

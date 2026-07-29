"""
tests/test_mistake_detector.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for edm/test_suite/mistake_detector.py.

Covers Bug 2 fix (priority order: undertrained > shortcut_learning >
genuinely_hard, checked in that order and mutually exclusive) and
Bug 3 fix (Pointing Game as tie-breaker within the IoU boundary zone).
"""

import pytest

from edm.test_suite.mistake_detector import MistakeDetector


@pytest.fixture
def detector():
    return MistakeDetector(iou_threshold=0.30, iou_boundary=0.05, undertrained_threshold=50)


def test_correct_prediction_is_not_a_mistake(detector):
    result = detector.detect(
        predicted="tomato_early_blight",
        true_label="tomato_early_blight",
        iou=0.9,
        pointing_game_hit=True,
        training_counts={"tomato_early_blight": 1000},
    )
    assert result["is_mistake"] is False
    assert result["cause"] == "correct"


def test_undertrained_takes_priority_over_shortcut(detector):
    """
    Bug 2 fix: undertrained must be checked FIRST, even when IoU is very
    low (which would otherwise look like a clean shortcut_learning case).
    """
    result = detector.detect(
        predicted="tomato_late_blight",
        true_label="tomato_target_spot",
        iou=0.05,  # would be shortcut_learning if undertrained weren't checked first
        pointing_game_hit=False,
        training_counts={"tomato_target_spot": 10},  # below undertrained_threshold=50
    )
    assert result["is_mistake"] is True
    assert result["cause"] == "undertrained"


def test_low_iou_with_sufficient_training_is_shortcut_learning(detector):
    result = detector.detect(
        predicted="tomato_late_blight",
        true_label="tomato_target_spot",
        iou=0.05,
        pointing_game_hit=False,
        training_counts={"tomato_target_spot": 500},  # well above threshold
    )
    assert result["is_mistake"] is True
    assert result["cause"] == "shortcut_learning"


def test_high_iou_with_sufficient_training_is_genuinely_hard(detector):
    result = detector.detect(
        predicted="tomato_late_blight",
        true_label="tomato_target_spot",
        iou=0.75,
        pointing_game_hit=True,
        training_counts={"tomato_target_spot": 500},
    )
    assert result["is_mistake"] is True
    assert result["cause"] == "genuinely_hard"


def test_boundary_zone_pointing_game_hit_upgrades_to_genuinely_hard(detector):
    """
    Bug 3 fix: within ±iou_boundary of iou_threshold (0.30 ± 0.05 = [0.25, 0.35]),
    a Pointing Game hit should upgrade the classification from
    shortcut_learning to genuinely_hard, since the model's peak attention
    landed in the right place even though its overall IoU was mediocre.
    """
    result = detector.detect(
        predicted="tomato_late_blight",
        true_label="tomato_target_spot",
        iou=0.30,  # exactly at threshold, well within the ±0.05 boundary
        pointing_game_hit=True,
        training_counts={"tomato_target_spot": 500},
    )
    assert result["cause"] == "genuinely_hard"


def test_boundary_zone_pointing_game_miss_stays_shortcut(detector):
    result = detector.detect(
        predicted="tomato_late_blight",
        true_label="tomato_target_spot",
        iou=0.30,
        pointing_game_hit=False,
        training_counts={"tomato_target_spot": 500},
    )
    assert result["cause"] == "shortcut_learning"


def test_zero_training_count_defaults_to_undertrained(detector):
    """A true_label never seen in training (count=0, via .get default) must
    still be classified undertrained, not crash on a missing dict key."""
    result = detector.detect(
        predicted="tomato_early_blight",
        true_label="unseen_disease_class",
        iou=0.9,
        pointing_game_hit=True,
        training_counts={},  # empty -- true_label not present
    )
    assert result["cause"] == "undertrained"
    assert result["training_count"] == 0

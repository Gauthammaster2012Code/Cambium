"""
tests/test_weakness_profiler.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for edm/test_suite/weakness_profiler.py — cause-aware priority
formula (Minor Fix 1):

    shortcut_learning : priority = frequency * (1 - avg_iou)
    undertrained      : priority = frequency * (1 - avg_training_count / undertrained_threshold)
    genuinely_hard    : priority = frequency * 0.25 (fixed urgency)
"""

import pytest

from edm.test_suite.weakness_profiler import WeaknessProfiler


@pytest.fixture
def profiler():
    return WeaknessProfiler(undertrained_threshold=50, genuinely_hard_urgency=0.25)


def test_shortcut_learning_priority_formula(profiler):
    pattern = {"cause": "shortcut_learning", "frequency": 0.2, "avg_iou": 0.1}
    ranked = profiler.profile([pattern])
    # urgency = 1 - 0.1 = 0.9 ; priority = 0.2 * 0.9 = 0.18
    assert ranked[0]["urgency"] == pytest.approx(0.9, abs=1e-4)
    assert ranked[0]["priority"] == pytest.approx(0.18, abs=1e-4)


def test_undertrained_priority_formula(profiler):
    pattern = {"cause": "undertrained", "frequency": 0.1, "avg_training_count": 10}
    ranked = profiler.profile([pattern])
    # deficit = 1 - (10/50) = 0.8 ; priority = 0.1 * 0.8 = 0.08
    assert ranked[0]["urgency"] == pytest.approx(0.8, abs=1e-4)
    assert ranked[0]["priority"] == pytest.approx(0.08, abs=1e-4)


def test_genuinely_hard_uses_fixed_urgency(profiler):
    pattern = {"cause": "genuinely_hard", "frequency": 0.4}
    ranked = profiler.profile([pattern])
    assert ranked[0]["urgency"] == pytest.approx(0.25, abs=1e-4)
    assert ranked[0]["priority"] == pytest.approx(0.1, abs=1e-4)


def test_urgency_is_clamped_to_zero_one(profiler):
    # avg_iou > 1.0 or avg_training_count wildly above threshold should
    # never produce a negative or >1 urgency
    over_iou_pattern = {"cause": "shortcut_learning", "frequency": 0.1, "avg_iou": 1.5}
    over_trained_pattern = {"cause": "undertrained", "frequency": 0.1, "avg_training_count": 5000}

    ranked = profiler.profile([over_iou_pattern, over_trained_pattern])
    for r in ranked:
        assert 0.0 <= r["urgency"] <= 1.0


def test_ranking_sorts_by_priority_descending(profiler):
    patterns = [
        {"cause": "genuinely_hard", "frequency": 0.05},                       # priority 0.0125
        {"cause": "shortcut_learning", "frequency": 0.3, "avg_iou": 0.05},    # priority 0.285
        {"cause": "undertrained", "frequency": 0.1, "avg_training_count": 0}, # priority 0.1
    ]
    ranked = profiler.profile(patterns)
    priorities = [p["priority"] for p in ranked]
    assert priorities == sorted(priorities, reverse=True)
    assert ranked[0]["cause"] == "shortcut_learning"  # highest priority pattern first


def test_save_writes_meta_summary(profiler, tmp_path):
    patterns = [
        {"cause": "shortcut_learning", "frequency": 0.2, "avg_iou": 0.1, "pattern_id": "p1"},
        {"cause": "undertrained", "frequency": 0.1, "avg_training_count": 5, "pattern_id": "p2"},
    ]
    ranked = profiler.profile(patterns)
    out_path = tmp_path / "weakness_profile.json"
    profiler.save(ranked, str(out_path))

    import json
    with open(out_path) as f:
        saved = json.load(f)

    assert saved["_meta"]["total_patterns"] == 2
    assert saved["_meta"]["shortcut_learning"] == 1
    assert saved["_meta"]["undertrained"] == 1
    assert len(saved["patterns"]) == 2

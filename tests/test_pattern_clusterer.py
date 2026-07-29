"""
tests/test_pattern_clusterer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for edm/test_suite/pattern_clusterer.py.
"""

from edm.test_suite.pattern_clusterer import PatternClusterer


def _mistake(predicted, true_label, cause, iou, training_count=0, filename=None):
    return {
        "is_mistake": True,
        "predicted": predicted,
        "true_label": true_label,
        "cause": cause,
        "iou": iou,
        "pointing_game_hit": False,
        "training_count": training_count,
        **({"filename": filename} if filename else {}),
    }


def test_correct_predictions_are_excluded_from_clustering():
    clusterer = PatternClusterer(total_images=10)
    records = [
        {"is_mistake": False, "cause": "correct"},
        _mistake("tomato_late_blight", "tomato_target_spot", "shortcut_learning", 0.1),
    ]
    patterns = clusterer.cluster(records)
    assert len(patterns) == 1


def test_frequency_is_fraction_of_total_images():
    clusterer = PatternClusterer(total_images=10)
    records = [
        _mistake("tomato_late_blight", "tomato_target_spot", "shortcut_learning", 0.1),
        _mistake("tomato_late_blight", "tomato_target_spot", "shortcut_learning", 0.2),
    ]
    patterns = clusterer.cluster(records)
    assert len(patterns) == 1
    assert patterns[0]["count"] == 2
    assert patterns[0]["frequency"] == 0.2  # 2/10


def test_different_causes_produce_separate_patterns():
    clusterer = PatternClusterer(total_images=10)
    records = [
        _mistake("tomato_late_blight", "tomato_target_spot", "shortcut_learning", 0.1),
        _mistake("tomato_late_blight", "tomato_target_spot", "genuinely_hard", 0.8),
    ]
    patterns = clusterer.cluster(records)
    assert len(patterns) == 2
    causes = {p["cause"] for p in patterns}
    assert causes == {"shortcut_learning", "genuinely_hard"}


def test_crop_extracted_from_true_label():
    clusterer = PatternClusterer(total_images=10)
    records = [_mistake("corn_common_rust", "corn_gray_leaf_spot", "genuinely_hard", 0.5)]
    patterns = clusterer.cluster(records)
    assert patterns[0]["crop"] == "corn"


def test_example_images_capped_at_five():
    clusterer = PatternClusterer(total_images=20)
    records = [
        _mistake("tomato_late_blight", "tomato_target_spot", "shortcut_learning", 0.1,
                  filename=f"img_{i}.jpg")
        for i in range(8)
    ]
    patterns = clusterer.cluster(records)
    assert len(patterns[0]["example_images"]) == 5

"""
tests/test_symptom_translator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for edm/symptom_translator.py, using the real
data/disease_vocab.json against known in-scope disease classes.
"""

import numpy as np
import pytest

from edm.symptom_translator import SymptomTranslator


@pytest.fixture
def translator(project_root):
    return SymptomTranslator(str(project_root / "data" / "disease_vocab.json"))


def test_known_disease_and_exact_feature_key_returns_specific_text(translator):
    features = {
        "location": "central",
        "color_signature": "brown_black",
        "shape_signature": "concentric_ring",
    }
    text = translator.translate("tomato_early_blight", features)
    assert "Early Blight" in text
    assert text != ""


def test_unknown_feature_combo_falls_back_to_default(translator):
    features = {
        "location": "margin_edge",
        "color_signature": "orange_red",  # not a real Early Blight combo
        "shape_signature": "stippled",
    }
    text = translator.translate("tomato_early_blight", features)
    assert text  # should still return the vocab entry's "default" string, not crash


def test_unknown_disease_id_returns_graceful_message(translator):
    features = {"location": "central", "color_signature": "brown_black", "shape_signature": "circular"}
    text = translator.translate("nonexistent_disease_id", features)
    assert "nonexistent_disease_id" in text
    assert "no vocabulary entry" in text.lower()


def test_healthy_class_has_no_lesion_default_text(translator):
    features = {"location": "", "color_signature": "uniform_green", "shape_signature": ""}
    text = translator.translate("tomato_healthy", features)
    assert "healthy" in text.lower() or "no significant lesion" in text.lower()


def test_describe_all_regions_returns_generic_text_when_no_regions(translator):
    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    text = translator.describe_all_regions(dummy_image, hot_regions=[], disease_id="tomato_healthy")
    assert "no significant lesion" in text.lower()


def test_describe_all_regions_deduplicates_identical_descriptions(translator):
    """
    Two hot regions that both map to the same vocab entry (e.g. both
    'default') should not produce a doubled-up sentence.
    """
    green_image = np.zeros((200, 200, 3), dtype=np.uint8)
    green_image[:, :, 1] = 150  # mostly green, BGR -> green channel

    hot_regions = [
        {"bbox": [10, 10, 20, 20], "centroid": [20, 20], "mean_activation": 0.8},
        {"bbox": [100, 100, 20, 20], "centroid": [110, 110], "mean_activation": 0.7},
    ]
    text = translator.describe_all_regions(green_image, hot_regions, "tomato_healthy")
    # Since tomato_healthy has an empty vocab beyond "default", both regions
    # should collapse to a single sentence, not be repeated twice.
    assert text.count("No significant lesion regions detected") <= 1

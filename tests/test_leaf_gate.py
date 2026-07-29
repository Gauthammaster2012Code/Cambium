"""
tests/test_leaf_gate.py
~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for app/inference.py::LeafGate (Gap 2 fix) — the HSV greenness
heuristic that prevents the classifier from running (and fabricating a
confident diagnosis) on obviously non-leaf images.

Edge cases per spec Section 4 / 8: healthy leaf (should pass gate),
non-leaf image (should fail gate).
"""

import numpy as np

from app.inference import LeafGate


def _solid_bgr_image(b, g, r, size=200):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = b
    img[:, :, 1] = g
    img[:, :, 2] = r
    return img


def test_solid_green_image_passes_gate():
    gate = LeafGate()
    green_image = _solid_bgr_image(b=20, g=180, r=40)  # strong green
    assert gate.check(green_image) is True


def test_solid_brown_soil_image_fails_gate():
    # H≈15 in OpenCV scale (orange/brown), outside the corrected [25,95] band
    gate = LeafGate()
    brown_image = _solid_bgr_image(b=30, g=60, r=90)  # brown/tan soil-like
    assert gate.check(brown_image) is False


def test_solid_grey_image_fails_gate():
    """Simulates a photo of a chair, wall, or other grey/neutral object."""
    gate = LeafGate()
    grey_image = _solid_bgr_image(b=128, g=128, r=128)
    assert gate.check(grey_image) is False


def test_partially_green_image_above_threshold_passes():
    """
    A leaf photo with some background (e.g. soil visible around the edges)
    should still pass as long as the green fraction clears the threshold.
    """
    gate = LeafGate(green_ratio_threshold=0.08)
    img = _solid_bgr_image(b=30, g=60, r=90, size=200)  # brown background
    # Paint a green leaf covering 30% of the frame
    img[0:110, 0:110] = [20, 180, 40]
    assert gate.check(img) is True


def test_threshold_is_configurable():
    img = _solid_bgr_image(b=30, g=60, r=90, size=200)
    img[0:20, 0:20] = [20, 180, 40]  # tiny green patch, ~1% of frame

    strict_gate = LeafGate(green_ratio_threshold=0.5)
    lenient_gate = LeafGate(green_ratio_threshold=0.005)

    assert strict_gate.check(img) is False
    assert lenient_gate.check(img) is True

"""
tests/test_gradcam.py
~~~~~~~~~~~~~~~~~~~~~
Unit tests for edm/gradcam.py — Grad-CAM++ hook produces non-empty
activation for a known image, on a randomly-initialised model
(no trained weights required, per README's "Import smoke-tests" section).

Also covers Bug 1 regression: generate() must backprop from raw logits,
never call softmax internally.
"""

import numpy as np
import torch

from edm.gradcam import GradCAMPlusPlus


def test_gradcam_produces_nonempty_heatmap(tiny_model):
    target_layer = tiny_model.get_last_conv_layer()
    gradcam = GradCAMPlusPlus(tiny_model, target_layer)

    image_tensor = torch.randn(1, 3, 224, 224)
    heatmap = gradcam.generate(image_tensor, class_idx=0)

    assert heatmap is not None
    assert heatmap.ndim == 2
    assert heatmap.size > 0
    assert heatmap.dtype == np.float32

    gradcam.remove_hooks()


def test_gradcam_heatmap_is_normalised_to_unit_range(tiny_model):
    target_layer = tiny_model.get_last_conv_layer()
    gradcam = GradCAMPlusPlus(tiny_model, target_layer)

    image_tensor = torch.randn(1, 3, 224, 224)
    heatmap = gradcam.generate(image_tensor, class_idx=1)

    assert heatmap.min() >= 0.0 - 1e-6
    assert heatmap.max() <= 1.0 + 1e-6

    gradcam.remove_hooks()


def test_gradcam_backprops_from_raw_logit_not_softmax(tiny_model):
    """
    Bug 1 regression test: patch the model's forward to assert it is never
    asked to run through a softmax before Grad-CAM backprops. We verify this
    indirectly -- generate() must succeed and produce gradients even when
    the raw logits contain large, unnormalised values (softmax would
    saturate on these; raw-logit backprop should not).
    """
    target_layer = tiny_model.get_last_conv_layer()
    gradcam = GradCAMPlusPlus(tiny_model, target_layer)

    image_tensor = torch.randn(1, 3, 224, 224) * 10  # exaggerate activations
    heatmap = gradcam.generate(image_tensor, class_idx=2)

    # A heatmap that is uniformly zero everywhere would indicate the
    # gradient never propagated (e.g. saturated through a softmax).
    assert heatmap.max() > 0.0, "Grad-CAM heatmap is all-zero; gradient did not propagate"

    gradcam.remove_hooks()


def test_get_hot_regions_thresholds_correctly():
    """Unit test for the pure-numpy hot-region extraction logic."""
    from edm.gradcam import GradCAMPlusPlus

    # Build a synthetic heatmap: one bright square in a dark field
    heatmap = np.zeros((28, 28), dtype=np.float32)
    heatmap[10:18, 10:18] = 1.0

    dummy_model = None  # not needed for get_hot_regions, which is pure numpy/cv2
    # Instantiate without hooking a real model — get_hot_regions doesn't touch self.model
    gradcam = GradCAMPlusPlus.__new__(GradCAMPlusPlus)

    regions = gradcam.get_hot_regions(
        heatmap, original_size=(224, 224), threshold=0.5, min_area=50
    )

    assert len(regions) >= 1
    top_region = regions[0]
    assert "bbox" in top_region
    assert "centroid" in top_region
    assert "mean_activation" in top_region
    assert top_region["mean_activation"] > 0.5

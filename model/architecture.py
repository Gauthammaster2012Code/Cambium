"""
model/architecture.py
~~~~~~~~~~~~~~~~~~~~~
MobileNetV2 with a custom classification head that outputs RAW LOGITS.

Critical design constraint (Bug 1 fix):
  - The head is Dropout → Linear ONLY — no LogSoftmax, no Softmax.
  - forward() returns raw logits (shape: [batch, num_classes]).
  - CrossEntropyLoss in train.py handles the log-softmax internally.
  - Grad-CAM in edm/gradcam.py backprops from logits[0, class_idx] directly.
  - Softmax is applied ONLY in get_confidence() below, at display time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


class PlantDiseaseModel(nn.Module):
    """
    MobileNetV2 backbone with a custom classification head.

    Head: AdaptiveAvgPool2d (built into backbone) → Dropout → Linear(logits)

    Returns raw logits — no activation applied at the output.
    """

    def __init__(self, num_classes: int, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        # Replace the default classifier head
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
            # NO softmax / log-softmax here — raw logits only
        )
        self.backbone = backbone

        # Expose the last conv block for Grad-CAM hook registration
        # MobileNetV2: backbone.features[-1] is the final Conv2d + BN + ReLU6 block
        self.last_conv_layer = self.backbone.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape [batch, num_classes]."""
        return self.backbone(x)

    def get_last_conv_layer(self) -> nn.Module:
        """Returns the last convolutional block for Grad-CAM hook registration."""
        return self.last_conv_layer


def build_model(num_classes: int, dropout: float = 0.2, pretrained: bool = True) -> PlantDiseaseModel:
    """
    Factory function — preferred entry point for all callers.

    Args:
        num_classes: Number of disease classes in the unified taxonomy.
        dropout:     Dropout probability in the classification head.
        pretrained:  Whether to load ImageNet-pretrained backbone weights.

    Returns:
        PlantDiseaseModel instance with raw-logit output head.
    """
    return PlantDiseaseModel(num_classes=num_classes, dropout=dropout, pretrained=pretrained)


def get_confidence(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert raw logits to softmax probabilities.

    This is the ONLY place softmax should be applied — call this at
    display/inference time, never inside forward() or Grad-CAM.

    Args:
        logits: Raw logit tensor of shape [batch, num_classes] or [num_classes].

    Returns:
        Softmax probability tensor of the same shape.
    """
    return F.softmax(logits, dim=-1)


def load_checkpoint(model: PlantDiseaseModel, checkpoint_path: str, device: str = "cpu") -> PlantDiseaseModel:
    """
    Load model weights from a checkpoint file.

    Raises:
        WeightsNotFoundError: if the checkpoint file does not exist.
    """
    import os
    if not os.path.exists(checkpoint_path):
        raise WeightsNotFoundError(
            f"No checkpoint found at: {checkpoint_path}\n"
            f"Train the model first with:\n"
            f"  python model/train.py --config config/config.yaml"
        )
    state = torch.load(checkpoint_path, map_location=device)
    # Support both raw state_dict and wrapped checkpoints
    state_dict = state.get("model_state_dict", state)
    model.load_state_dict(state_dict)
    model.eval()
    return model


class WeightsNotFoundError(FileNotFoundError):
    """Raised when model checkpoint is missing."""
    pass

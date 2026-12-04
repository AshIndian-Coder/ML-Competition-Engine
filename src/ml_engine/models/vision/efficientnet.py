from __future__ import annotations

from typing import Any

from ml_engine.core.exceptions import OptionalDependencyError
from ml_engine.models.vision.cnn import SimpleCNNAdapter, _require_torch


class EfficientNetAdapter(SimpleCNNAdapter):
    model_family = "efficientnet"
    model_version = "1.0.0"
    library_name = "torchvision"

    def _build_backbone(self, in_channels: int, out_dim: int) -> Any:
        torch = _require_torch()
        try:
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        except ImportError as exc:
            raise OptionalDependencyError("torchvision is required for EfficientNetAdapter") from exc

        use_pretrained = bool(self.params.get("pretrained", False))
        weights = EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
        model = efficientnet_b0(weights=weights)
        if in_channels != 3:
            first_conv = model.features[0][0]
            model.features[0][0] = torch.nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=False,
            )
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, out_dim)
        return model

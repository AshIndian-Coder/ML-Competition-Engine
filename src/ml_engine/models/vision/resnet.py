from __future__ import annotations

from typing import Any

from ml_engine.core.exceptions import OptionalDependencyError
from ml_engine.models.vision.cnn import SimpleCNNAdapter, _require_torch


class ResNetAdapter(SimpleCNNAdapter):
    model_family = "resnet"
    model_version = "1.0.0"
    library_name = "torchvision"

    def _build_backbone(self, in_channels: int, out_dim: int) -> Any:
        torch = _require_torch()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise OptionalDependencyError("torchvision is required for ResNetAdapter") from exc

        use_pretrained = bool(self.params.get("pretrained", False))
        weights = ResNet18_Weights.DEFAULT if use_pretrained else None
        model = resnet18(weights=weights)
        if in_channels != 3:
            old_conv = model.conv1
            model.conv1 = torch.nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, out_dim)
        return model

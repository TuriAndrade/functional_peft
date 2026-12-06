"""Mean-absolute activation-aware SVD (ASVD) for ViT-B/16."""

from math import isfinite

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ...peft_model import PEFTModel
from ...transformer_backbone import TransformerBackbone
from ...utils import (
    Importance,
    SVDScale,
    eval_mode,
    progress,
    validate_nonnegative_tensor,
)
from .svd import ViTB16SVDCompressor


class ViTB16ASVDCompressor(ViTB16SVDCompressor):
    requires_importance: bool = True

    def __init__(
        self,
        backbone: TransformerBackbone,
        model: PEFTModel | None,
        dataloader: DataLoader | None,
    ) -> None:
        super().__init__(backbone)

        if model and (
            not isinstance(model, PEFTModel) or model.backbone is not backbone
        ):
            raise ValueError("model must be a PEFTModel using the given backbone")

        if dataloader and not isinstance(dataloader, DataLoader):
            raise TypeError("dataloader must be a DataLoader")

        self.model = model
        self.dataloader = dataloader

    def _validate_layer_importance(
        self,
        layer: nn.Linear,
        values: list[torch.Tensor],
    ) -> None:
        if len(values) != 1:
            raise ValueError("ASVD requires one importance tensor")

        validate_nonnegative_tensor(
            values[0],
            (layer.in_features,),
        )

    def estimate_importance(
        self,
        verbose: bool = False,
    ) -> Importance:
        config = ()

        cached = self._get_cached_importance(config)
        if cached is not None:
            return cached

        self._check_original_layers()

        sums = {
            name: torch.zeros(
                layer.in_features,
                dtype=torch.float32,
                device=layer.weight.device,
            )
            for name, layer in self._original_layers.items()
        }

        counts = dict.fromkeys(sums, 0)
        seen = set()

        def make_hook(name):
            def hook(module, inputs, output):
                if name in seen:
                    raise RuntimeError(
                        f"Target layer {name!r} was called multiple times"
                    )

                seen.add(name)

                x = inputs[0].detach().float().reshape(-1, module.in_features)

                sums[name].add_(x.abs().sum(dim=0))
                counts[name] += x.shape[0]

            return hook

        handles = []

        try:
            for name, layer in self._original_layers.items():
                handles.append(layer.register_forward_hook(make_hook(name)))

            device = next(self.model.parameters()).device

            with eval_mode(self.model), torch.inference_mode():
                for batch in progress(
                    self.dataloader,
                    verbose,
                    "ASVD calibration",
                ):
                    seen.clear()

                    self.model(batch[0].to(device, non_blocking=True))

                    if seen != sums.keys():
                        raise RuntimeError("Some ASVD target layers were unused")

        finally:
            for handle in handles:
                handle.remove()

        if any(count == 0 for count in counts.values()):
            raise ValueError("Calibration loader must contain samples")

        importance = {
            name: [value.div_(counts[name]).cpu()] for name, value in sums.items()
        }

        return self._cache_importance(importance, config)

    def _get_svd_scale(
        self,
        name: str,
        alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> SVDScale | None:
        if not isfinite(alpha) or alpha < 0 or not isfinite(eps) or eps <= 0:
            raise ValueError("alpha must be nonnegative and eps must be positive")

        if alpha == 0:
            return None

        value = self._importance[name][0]
        mean = value.mean()

        if mean == 0:
            return None

        return SVDScale(right=value.clamp_min(eps * mean).pow(alpha))

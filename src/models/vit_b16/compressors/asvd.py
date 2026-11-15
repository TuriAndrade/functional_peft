"""Mean-absolute activation-aware SVD (ASVD) for ViT-B/16."""

from math import isfinite

import torch
from torch.utils.data import DataLoader

from ...peft_model import PEFTModel
from ...transformer_backbone import TransformerBackbone
from ...utils import (
    GroupedImportance,
    Importance,
    SVDDecomposition,
    compute_svd,
    eval_mode,
    get_aggregation_fn,
    progress,
)
from .svd import ViTB16SVDCompressor


class ViTB16ASVDCompressor(ViTB16SVDCompressor):
    def __init__(
        self,
        backbone: TransformerBackbone,
        models: dict[str, PEFTModel],
        dataloaders: dict[str, dict[str, DataLoader]],
        aggregation_mode: str = "avg",
        aggregation_config: dict | None = None,
        alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(backbone, models, dataloaders)
        if models is None:
            raise ValueError("ASVD requires models and dataloaders")
        get_aggregation_fn(aggregation_mode)
        if not isfinite(alpha) or alpha < 0 or not isfinite(eps) or eps <= 0:
            raise ValueError("alpha must be nonnegative and eps must be positive")
        self.aggregation_mode = aggregation_mode
        self.aggregation_config = dict(aggregation_config or {})
        self.alpha = alpha
        self.eps = eps
        self._importance: Importance | None = None

    def _estimate_importance(
        self, model: PEFTModel, dataloader: DataLoader, verbose: bool = False
    ) -> Importance:
        sums = {
            name: torch.zeros(layer.in_features, device=layer.weight.device)
            for name, layer in self._original_layers.items()
        }
        counts = dict.fromkeys(sums, 0)

        def make_hook(name):
            def hook(module, inputs, output):
                x = inputs[0].detach().float()
                sums[name].add_(x.abs().sum(dim=tuple(range(x.ndim - 1))))
                counts[name] += x.numel() // x.shape[-1]

            return hook

        handles = [
            layer.register_forward_hook(make_hook(name))
            for name, layer in self._original_layers.items()
        ]
        try:
            device = next(model.parameters()).device
            with eval_mode(model), torch.inference_mode():
                for batch in progress(dataloader, verbose, "ASVD calibration"):
                    model(batch[0].to(device, non_blocking=True))
        finally:
            for handle in handles:
                handle.remove()
        if any(n == 0 for n in counts.values()):
            raise ValueError(
                "Calibration loader is empty or some target layers were unused"
            )
        return {name: (sums[name] / counts[name]).cpu() for name in sums}

    def _aggregate(self, importance: GroupedImportance) -> Importance:
        return get_aggregation_fn(self.aggregation_mode)(
            importance, **self.aggregation_config
        )

    def decompose(self, verbose: bool = False) -> dict[str, SVDDecomposition]:
        if self._decompositions is not None:
            return self._decompositions
        self._check_layers()
        if self._importance is None:
            grouped = {}
            for name, model in self.models.items():
                grouped[name] = {}
                for group, loader in self.dataloaders[name].items():
                    if verbose:
                        print(f"ASVD: {name} / {group}")
                    grouped[name][group] = self._estimate_importance(
                        model, loader, verbose
                    )
            self._importance = self._aggregate(grouped)
        decompositions = {}
        for name, layer in progress(self._original_layers.items(), verbose, "ASVD SVD"):
            scale = self._importance[name].clamp_min(self.eps).pow(self.alpha)
            decompositions[name] = compute_svd(layer.weight, scale)
        self._decompositions = decompositions
        return decompositions

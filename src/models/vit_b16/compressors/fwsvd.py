"""Empirical-Fisher-weighted SVD (FWSVD) for ViT-B/16."""

from math import isfinite

import torch
import torch.nn.functional as F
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


class ViTB16FWSVDCompressor(ViTB16SVDCompressor):
    def __init__(
        self,
        backbone: TransformerBackbone,
        models: dict[str, PEFTModel],
        dataloaders: dict[str, dict[str, DataLoader]],
        aggregation_mode: str = "avg",
        aggregation_config: dict | None = None,
        eps: float = 1e-6,
        grad_chunk_size: int = 1,
    ) -> None:
        super().__init__(backbone, models, dataloaders)
        if models is None:
            raise ValueError("FWSVD requires models and dataloaders")
        get_aggregation_fn(aggregation_mode)
        if (
            not isfinite(eps)
            or eps <= 0
            or not isinstance(grad_chunk_size, int)
            or grad_chunk_size < 1
        ):
            raise ValueError("eps and grad_chunk_size must be positive")
        self.aggregation_mode = aggregation_mode
        self.aggregation_config = dict(aggregation_config or {})
        self.eps = eps
        self.grad_chunk_size = grad_chunk_size
        self._importance: Importance | None = None

    def _estimate_importance(
        self, model: PEFTModel, dataloader: DataLoader, verbose: bool = False
    ) -> Importance:
        if torch.is_inference_mode_enabled():
            raise RuntimeError("FWSVD requires autograd; disable inference_mode")
        fisher = {
            name: torch.zeros_like(layer.weight, dtype=torch.float32, device="cpu")
            for name, layer in self._original_layers.items()
        }
        weights = [layer.weight for layer in self._original_layers.values()]
        requires_grad = [w.requires_grad for w in weights]
        samples = 0

        def make_hook(name):
            def forward_hook(module, inputs, output):
                x = inputs[0].detach()

                def output_gradient_hook(dy):
                    value = torch.zeros_like(module.weight, dtype=torch.float32)
                    for start in range(0, x.shape[0], self.grad_chunk_size):
                        stop = start + self.grad_chunk_size
                        per_example = torch.bmm(
                            dy[start:stop].float().transpose(1, 2),
                            x[start:stop].float(),
                        )
                        value.add_(per_example.square().sum(dim=0))
                    fisher[name].add_(value.cpu())

                output.register_hook(output_gradient_hook)

            return forward_hook

        handles = []
        try:
            for weight in weights:
                weight.requires_grad_(True)
            handles = [
                layer.register_forward_hook(make_hook(name))
                for name, layer in self._original_layers.items()
            ]
            device = next(model.parameters()).device
            with eval_mode(model), torch.enable_grad():
                for batch in progress(dataloader, verbose, "FWSVD calibration"):
                    x, y = batch[:2]
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    loss = F.cross_entropy(model(x).float(), y, reduction="sum")
                    # Gradient hooks receive independent per-example contributions.
                    torch.autograd.grad(loss, weights)
                    samples += x.shape[0]
        finally:
            for handle in handles:
                handle.remove()
            for weight, flag in zip(weights, requires_grad):
                weight.requires_grad_(flag)
        if samples == 0:
            raise ValueError("Calibration loader must contain samples")
        return {name: value / samples for name, value in fisher.items()}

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
                        print(f"FWSVD: {name} / {group}")
                    grouped[name][group] = self._estimate_importance(
                        model, loader, verbose
                    )
            self._importance = self._aggregate(grouped)
        decompositions = {}
        for name, layer in progress(
            self._original_layers.items(), verbose, "FWSVD SVD"
        ):
            column_importance = self._importance[name].sum(dim=0)
            scale = (column_importance + self.eps).sqrt()
            decompositions[name] = compute_svd(layer.weight, scale)
        self._decompositions = decompositions
        return decompositions

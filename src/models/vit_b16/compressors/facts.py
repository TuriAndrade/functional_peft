"""Token-local Fisher-weighted SVD (FACTS) for ViT-B/16."""

from math import isfinite

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ...peft_model import PEFTModel
from ...transformer_backbone import TransformerBackbone
from ...utils import (
    Importance,
    SVDScale,
    accumulate_gram,
    compute_cholesky,
    eval_mode,
    progress,
    validate_symmetric_matrix,
)
from .svd import ViTB16SVDCompressor


class ViTB16FACTSCompressor(ViTB16SVDCompressor):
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
        if len(values) != 2:
            raise ValueError("FACTS requires row and column importance matrices")

        validate_symmetric_matrix(
            values[0],
            layer.out_features,
        )

        validate_symmetric_matrix(
            values[1],
            layer.in_features,
        )

    def _regularize_gradients(
        self,
        gradients: torch.Tensor,
        grad_clip: float | None,
    ) -> torch.Tensor:
        if grad_clip is None:
            return gradients

        norms = gradients.norm(dim=-1, keepdim=True)
        nonzero = norms >= 1e-10

        mean = norms.masked_fill(~nonzero, 0).sum(dim=1, keepdim=True)

        mean = mean / nonzero.sum(dim=1, keepdim=True).clamp_min(1)

        limit = grad_clip * mean.clamp_min(1e-10)

        scale = (limit / norms.clamp_min(torch.finfo(norms.dtype).tiny)).clamp_max(1)

        return gradients * scale

    def estimate_importance(
        self,
        verbose: bool = False,
        accumulate_on_cpu: bool = True,
        grad_clip: float | None = 10.0,
        normalization_eps: float = 1e-10,
    ) -> Importance:
        if grad_clip is not None and (not isfinite(grad_clip) or grad_clip <= 0):
            raise ValueError("grad_clip must be finite and positive or None")

        if not isfinite(normalization_eps) or normalization_eps <= 0:
            raise ValueError("normalization_eps must be finite and positive")

        config = (
            accumulate_on_cpu,
            grad_clip,
            normalization_eps,
        )

        cached = self._get_cached_importance(config)
        if cached is not None:
            return cached

        if torch.is_inference_mode_enabled():
            raise RuntimeError("FACTS requires autograd; disable inference_mode")

        self._check_original_layers()

        device = next(self.model.parameters()).device

        fisher = {
            name: [
                torch.zeros(
                    (size, size),
                    dtype=torch.float32,
                    device=("cpu" if accumulate_on_cpu else layer.weight.device),
                )
                for size in (
                    layer.out_features,
                    layer.in_features,
                )
            ]
            for name, layer in self._original_layers.items()
        }

        weights = [layer.weight for layer in self._original_layers.values()]

        requires_grad = [weight.requires_grad for weight in weights]

        seen_forward, seen_backward = set(), set()
        samples = 0

        def make_hook(name):
            def forward_hook(module, inputs, output):
                if name in seen_forward:
                    raise RuntimeError(
                        f"Target layer {name!r} was called multiple times"
                    )

                seen_forward.add(name)

                x = (
                    inputs[0]
                    .detach()
                    .reshape(
                        inputs[0].shape[0],
                        -1,
                        module.in_features,
                    )
                )

                def backward_hook(dy):
                    seen_backward.add(name)

                    dy = (
                        dy.detach()
                        .float()
                        .reshape(
                            dy.shape[0],
                            -1,
                            module.out_features,
                        )
                    )

                    dy = self._regularize_gradients(
                        dy,
                        grad_clip,
                    )

                    inputs_fp32 = x.float()
                    row, col = fisher[name]

                    x_norm = inputs_fp32.norm(dim=-1)
                    g_norm = dy.norm(dim=-1)

                    trace = (x_norm.square() * g_norm.square()).sum(dim=1, keepdim=True)

                    col_scale = g_norm / (trace + normalization_eps).sqrt()

                    # Row factor: sum ||x||² ggᵀ.
                    weighted = (dy * x_norm[..., None]).reshape(-1, module.out_features)

                    accumulate_gram(row, weighted)

                    del weighted

                    # Column factor: sum ||g||² xxᵀ / per-image trace.
                    weighted = (inputs_fp32 * col_scale[..., None]).reshape(
                        -1, module.in_features
                    )

                    accumulate_gram(col, weighted)

                output.register_hook(backward_hook)

            return forward_hook

        handles = []

        try:
            for weight in weights:
                weight.requires_grad_(True)

            for name, layer in self._original_layers.items():
                handles.append(layer.register_forward_hook(make_hook(name)))

            with (
                eval_mode(self.model),
                torch.enable_grad(),
                torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ),
            ):
                for batch in progress(
                    self.dataloader,
                    verbose,
                    "FACTS calibration",
                ):
                    seen_forward.clear()
                    seen_backward.clear()

                    x, y = (value.to(device, non_blocking=True) for value in batch[:2])

                    loss = F.cross_entropy(
                        self.model(x).float(),
                        y,
                        reduction="sum",
                    )

                    torch.autograd.grad(loss, weights)

                    if seen_forward != fisher.keys() or seen_backward != fisher.keys():
                        raise RuntimeError("Some FACTS target layers were unused")

                    samples += x.shape[0]

        finally:
            for handle in handles:
                handle.remove()

            for weight, flag in zip(weights, requires_grad):
                weight.requires_grad_(flag)

        if samples == 0:
            raise ValueError("Calibration loader must contain samples")

        importance = {
            name: [value.div_(samples).cpu() for value in values]
            for name, values in fisher.items()
        }

        return self._cache_importance(importance, config)

    def _get_svd_scale(
        self,
        name: str,
        row_alpha: float = 0.7,
        col_alpha: float = 0.1,
        eps: float = 1e-6,
    ) -> SVDScale:
        row, col = self._importance[name]

        device = self._original_layers[name].weight.device

        left = compute_cholesky(
            row.to(device),
            alpha=row_alpha,
            eps=eps,
        ).mT

        right = compute_cholesky(
            col.to(device),
            alpha=col_alpha,
            eps=eps,
        )

        return SVDScale(
            left=left,
            right=right,
        )

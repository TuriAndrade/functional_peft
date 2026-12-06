"""Token-local sample-weighted log-odds SVD for ViT-B/16."""

from math import isfinite

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ...peft_model import PEFTModel
from ...transformer_backbone import TransformerBackbone
from ...utils import (
    Importance,
    SVDScale,
    accumulate_gram,
    compute_cholesky,
    eval_mode,
    get_sample_weight_fn,
    progress,
    validate_nonnegative_tensor,
    validate_symmetric_matrix,
    compute_log_odds,
)
from .svd import ViTB16SVDCompressor


class ViTB16WeightedLogOddsSVDCompressor(ViTB16SVDCompressor):
    requires_importance: bool = True

    def __init__(
        self,
        backbone: TransformerBackbone,
        model: PEFTModel | None,
        dataloader: DataLoader | None,
        sample_weight_fn: str,
        **sample_weight_kwargs,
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

        self.sample_weight_fn = get_sample_weight_fn(sample_weight_fn)
        self.sample_weight_kwargs = sample_weight_kwargs

    def _validate_layer_importance(
        self,
        layer: nn.Linear,
        values: list[torch.Tensor],
    ) -> None:
        if len(values) != 2:
            raise ValueError("WLO-SVD requires row and column importance matrices")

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
            raise RuntimeError("WLO-SVD requires autograd; disable inference_mode")

        self._check_original_layers()

        device = next(self.model.parameters()).device

        sums = {
            name: [
                torch.zeros(
                    (size, size),
                    dtype=torch.float32,
                    device="cpu" if accumulate_on_cpu else layer.weight.device,
                )
                for size in (
                    layer.out_features,
                    layer.in_features,
                )
            ]
            for name, layer in self._original_layers.items()
        }

        layer_weights = [layer.weight for layer in self._original_layers.values()]

        requires_grad = [weight.requires_grad for weight in layer_weights]

        seen_forward, seen_backward = set(), set()
        weight_sum = 0.0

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
                    row, col = sums[name]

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
            for weight in layer_weights:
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
                    "WLO-SVD calibration",
                ):
                    seen_forward.clear()
                    seen_backward.clear()

                    x, y = (value.to(device, non_blocking=True) for value in batch[:2])

                    logits = self.model(x).float()

                    with torch.no_grad():
                        sample_weights = self.sample_weight_fn(
                            logits.detach(),
                            y,
                            **self.sample_weight_kwargs,
                        )

                        validate_nonnegative_tensor(
                            sample_weights,
                            (x.shape[0],),
                        )

                        sample_weights = sample_weights.detach().to(
                            device=device,
                            dtype=torch.float32,
                        )

                    log_odds = compute_log_odds(logits, y)

                    # Weighted log-odds gradient surrogate.
                    objective = -(sample_weights.sqrt() * log_odds).sum()

                    torch.autograd.grad(objective, layer_weights)

                    if seen_forward != sums.keys() or seen_backward != sums.keys():
                        raise RuntimeError("Some WLO-SVD target layers were unused")

                    weight_sum += sample_weights.sum(dtype=torch.float64).item()

        finally:
            for handle in handles:
                handle.remove()

            for weight, flag in zip(layer_weights, requires_grad):
                weight.requires_grad_(flag)

        if not isfinite(weight_sum) or weight_sum <= 0:
            raise ValueError(
                "Calibration must have finite positive total sample weight"
            )

        importance = {
            name: [value.div_(weight_sum).cpu() for value in values]
            for name, values in sums.items()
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

"""Empirical-Fisher-weighted SVD (FWSVD) for ViT-B/16."""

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
    eval_mode,
    progress,
    validate_nonnegative_tensor,
)
from .svd import ViTB16SVDCompressor


class ViTB16FWSVDCompressor(ViTB16SVDCompressor):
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
            raise ValueError("FWSVD requires one importance tensor")

        validate_nonnegative_tensor(
            values[0],
            tuple(layer.weight.shape),
        )

    def estimate_importance(
        self,
        verbose: bool = False,
        grad_chunk_size: int = 1,
        accumulate_on_cpu: bool = False,
    ) -> Importance:
        if type(grad_chunk_size) is not int or grad_chunk_size < 1:
            raise ValueError("grad_chunk_size must be a positive integer")

        config = (grad_chunk_size, accumulate_on_cpu)

        cached = self._get_cached_importance(config)
        if cached is not None:
            return cached

        if torch.is_inference_mode_enabled():
            raise RuntimeError("FWSVD requires autograd; disable inference_mode")

        self._check_original_layers()

        device = next(self.model.parameters()).device

        fisher = {
            name: torch.zeros_like(
                layer.weight,
                dtype=torch.float32,
                device="cpu" if accumulate_on_cpu else layer.weight.device,
            )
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

                    dy = dy.detach().reshape(
                        dy.shape[0],
                        -1,
                        module.out_features,
                    )

                    target = fisher[name]

                    block = (
                        torch.zeros_like(
                            module.weight,
                            dtype=torch.float32,
                        )
                        if target.device != dy.device
                        else target
                    )

                    for start in range(
                        0,
                        x.shape[0],
                        grad_chunk_size,
                    ):
                        stop = start + grad_chunk_size

                        grads = torch.bmm(
                            dy[start:stop].float().transpose(1, 2),
                            x[start:stop].float(),
                        )

                        block.add_(grads.square_().sum(dim=0))

                    if block is not target:
                        target.add_(block.cpu())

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
                    "FWSVD calibration",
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
                        raise RuntimeError("Some FWSVD target layers were unused")

                    samples += x.shape[0]

        finally:
            for handle in handles:
                handle.remove()

            for weight, flag in zip(weights, requires_grad):
                weight.requires_grad_(flag)

        if samples == 0:
            raise ValueError("Calibration loader must contain samples")

        importance = {
            name: [value.div_(samples).cpu()] for name, value in fisher.items()
        }

        return self._cache_importance(importance, config)

    def _get_svd_scale(
        self,
        name: str,
        eps: float = 1e-6,
    ) -> SVDScale | None:
        if not isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")

        rows = self._importance[name][0].sum(dim=1)
        mean = rows.mean()

        if mean == 0:
            return None

        return SVDScale(left=rows.clamp_min(eps * mean).sqrt())

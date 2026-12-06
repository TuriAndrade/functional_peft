"""Sample-weighted activation SVD for ViT-B/16."""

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
)
from .svd import ViTB16SVDCompressor


class ViTB16WeightedActivationSVDCompressor(ViTB16SVDCompressor):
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
        if len(values) != 1:
            raise ValueError("WA-SVD requires one importance matrix")

        validate_symmetric_matrix(
            values[0],
            layer.in_features,
        )

    def estimate_importance(
        self,
        verbose: bool = False,
        accumulate_on_cpu: bool = True,
    ) -> Importance:
        config = (accumulate_on_cpu,)

        cached = self._get_cached_importance(config)
        if cached is not None:
            return cached

        self._check_original_layers()

        sums = {
            name: torch.zeros(
                (layer.in_features, layer.in_features),
                dtype=torch.float32,
                device="cpu" if accumulate_on_cpu else layer.weight.device,
            )
            for name, layer in self._original_layers.items()
        }

        weight_sums = dict.fromkeys(sums, 0.0)
        activations = {}

        def make_hook(name):
            def hook(module, inputs, output):
                if name in activations:
                    raise RuntimeError(
                        f"Target layer {name!r} was called multiple times"
                    )

                activations[name] = (
                    inputs[0]
                    .detach()
                    .reshape(
                        inputs[0].shape[0],
                        -1,
                        module.in_features,
                    )
                )

            return hook

        handles = []

        try:
            for name, layer in self._original_layers.items():
                handles.append(layer.register_forward_hook(make_hook(name)))

            device = next(self.model.parameters()).device

            with (
                eval_mode(self.model),
                torch.inference_mode(),
                torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ),
            ):
                for batch in progress(
                    self.dataloader,
                    verbose,
                    "WA-SVD calibration",
                ):
                    activations.clear()

                    x, y = (value.to(device, non_blocking=True) for value in batch[:2])

                    logits = self.model(x).float()

                    if activations.keys() != sums.keys():
                        raise RuntimeError("Some WA-SVD target layers were unused")

                    sample_weights = self.sample_weight_fn(
                        logits,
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

                    batch_weight_sum = sample_weights.sum(dtype=torch.float64).item()

                    sqrt_weights = sample_weights.sqrt().reshape(-1, 1, 1)

                    for name in sums:
                        a = activations.pop(name).float()

                        weighted = (a * sqrt_weights).reshape(
                            -1,
                            a.shape[-1],
                        )

                        accumulate_gram(sums[name], weighted)

                        weight_sums[name] += batch_weight_sum * a.shape[1]

                        del a, weighted

        finally:
            for handle in handles:
                handle.remove()

        if any(not isfinite(value) or value <= 0 for value in weight_sums.values()):
            raise ValueError(
                "Calibration must have finite positive total sample weight"
            )

        importance = {
            name: [value.div_(weight_sums[name]).cpu()] for name, value in sums.items()
        }

        return self._cache_importance(importance, config)

    def _get_svd_scale(
        self,
        name: str,
        eps: float = 1e-6,
    ) -> SVDScale:
        matrix = self._importance[name][0].to(self._original_layers[name].weight.device)

        return SVDScale(
            right=compute_cholesky(
                matrix,
                eps=eps,
            )
        )

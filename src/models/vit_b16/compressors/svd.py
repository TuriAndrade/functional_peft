"""Uniform-ratio SVD compression of ViT-B/16 Transformer layers."""

from inspect import signature
from math import isfinite

import torch
import torch.nn as nn

from ...backbone_compressor import BackboneCompressor
from ...transformer_backbone import TransformerBackbone
from ...utils import (
    Importance,
    SVDDecomposition,
    SVDScale,
    clone_importance,
    compute_svd,
    make_low_rank_linear,
    progress,
    uniform_rank,
)
from ..backbone import ViTB16Backbone


class ViTB16SVDCompressor(BackboneCompressor):
    requires_importance: bool = False

    def __init__(
        self,
        backbone: TransformerBackbone,
    ) -> None:
        super().__init__(backbone)

        if not isinstance(backbone, ViTB16Backbone):
            raise TypeError("backbone must be a ViTB16Backbone")

        self._original_layers: dict[str, nn.Linear] = {}

        for i, block in enumerate(backbone.blocks):
            for section, names in (
                ("attn", ("query", "key", "value", "out")),
                ("ffn", ("fc1", "fc2")),
            ):
                parent = getattr(block, section)

                for name in names:
                    layer = getattr(parent, name)

                    if not isinstance(layer, nn.Linear):
                        raise TypeError(
                            f"blocks.{i}.{section}.{name} must be nn.Linear"
                        )

                    self._original_layers[f"blocks.{i}.{section}.{name}"] = layer

        self._installed_layers: dict[str, nn.Module] = self._original_layers.copy()

        self._importance: Importance | None = None
        self._estimation_config: tuple | None = None

        self._decompositions: dict[str, SVDDecomposition] | None = None
        self._decomposition_config: tuple | None = None

    def _set_layer(
        self,
        name: str,
        layer: nn.Module,
    ) -> None:
        _, index, section, attr = name.split(".")

        setattr(
            getattr(self.backbone.blocks[int(index)], section),
            attr,
            layer,
        )

    def _check_layers(self) -> None:
        for name, layer in self._installed_layers.items():
            _, index, section, attr = name.split(".")

            current = getattr(
                getattr(self.backbone.blocks[int(index)], section),
                attr,
            )

            if current is not layer:
                raise RuntimeError(f"Backbone layer {name!r} was modified externally")

    def _check_original_layers(self) -> None:
        self._check_layers()

        if any(
            self._installed_layers[name] is not layer
            for name, layer in self._original_layers.items()
        ):
            raise RuntimeError("Calibration requires the original backbone")

    def _get_cached_importance(
        self,
        config: tuple,
    ) -> Importance | None:
        if config == self._estimation_config:
            return self._importance

        return None

    def _cache_importance(
        self,
        importance: Importance,
        config: tuple,
    ) -> Importance:
        self._validate_importance(importance)

        self._importance = importance
        self._estimation_config = config

        self._decompositions = None
        self._decomposition_config = None

        return importance

    def estimate_importance(
        self,
        verbose: bool = False,
    ) -> Importance | None:
        return None

    def _validate_layer_importance(
        self,
        layer: nn.Linear,
        values: list[torch.Tensor],
    ) -> None:
        raise ValueError("Vanilla SVD does not accept importance")

    def _validate_importance(
        self,
        importance: Importance,
    ) -> None:
        if not isinstance(importance, dict) or set(importance) != set(
            self._original_layers
        ):
            raise ValueError("Importance keys must match all target layers")

        for name, layer in self._original_layers.items():
            values = importance[name]

            if not isinstance(values, list):
                raise ValueError(f"Importance for {name} must be a list")

            try:
                self._validate_layer_importance(layer, values)
            except ValueError as exc:
                raise ValueError(f"Invalid importance for {name}: {exc}") from exc

    def _get_svd_scale(
        self,
        name: str,
    ) -> SVDScale | None:
        return None

    def decompose(
        self,
        importance: Importance | None = None,
        verbose: bool = False,
        **scale_kwargs,
    ) -> dict[str, SVDDecomposition]:
        self._check_layers()

        bound = signature(self._get_svd_scale).bind(
            next(iter(self._original_layers)),
            **scale_kwargs,
        )
        bound.apply_defaults()

        config = tuple(list(bound.arguments.items())[1:])

        external = importance is not None and importance is not self._importance

        if (
            not external
            and self._decompositions is not None
            and config == self._decomposition_config
        ):
            return self._decompositions

        if external:
            self._validate_importance(importance)
            candidate = clone_importance(importance)

        elif self._importance is not None:
            candidate = self._importance

        else:
            candidate = self.estimate_importance(verbose)

        previous = self._importance
        self._importance = candidate

        try:
            decompositions = {}

            for name, layer in progress(
                self._original_layers.items(),
                verbose,
                "SVD",
            ):
                scaling = self._get_svd_scale(
                    name,
                    **scale_kwargs,
                )

                decompositions[name] = compute_svd(
                    layer.weight,
                    scaling,
                )

        except Exception:
            self._importance = previous
            raise

        if external:
            self._estimation_config = None

        self._decompositions = decompositions
        self._decomposition_config = config

        return decompositions

    def _compress(
        self,
        ratio: float,
        verbose: bool = False,
    ) -> None:
        self._check_layers()

        ranks = (
            {
                name: uniform_rank(
                    layer.in_features,
                    layer.out_features,
                    ratio,
                )
                for name, layer in self._original_layers.items()
            }
            if ratio < 1
            else {}
        )

        previous = self._installed_layers.copy()
        installed = {}

        try:
            for name, original in progress(
                self._original_layers.items(),
                verbose,
                "Compressing",
            ):
                replacement = (
                    original
                    if ratio == 1
                    else make_low_rank_linear(
                        original,
                        self._decompositions[name],
                        ranks[name],
                    )
                )

                self._set_layer(name, replacement)
                installed[name] = replacement

        except Exception:
            for name, layer in previous.items():
                self._set_layer(name, layer)
            raise

        self._installed_layers = installed

        if verbose:
            before = sum(
                p.numel()
                for layer in self._original_layers.values()
                for p in layer.parameters()
            )

            after = sum(
                p.numel() for layer in installed.values() for p in layer.parameters()
            )

            print(
                f"Selected linear parameters: "
                f"{before:,} -> {after:,} "
                f"({after / before:.1%})"
            )

    def __call__(
        self,
        ratio: float,
        importance: Importance | None = None,
        verbose: bool = False,
        **scale_kwargs,
    ) -> None:
        if not isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")

        if ratio < 1:
            for layer in self._original_layers.values():
                uniform_rank(
                    layer.in_features,
                    layer.out_features,
                    ratio,
                )

            self.decompose(
                importance,
                verbose,
                **scale_kwargs,
            )

        self._compress(ratio, verbose)

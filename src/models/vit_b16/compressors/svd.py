"""Uniform-ratio SVD compression for the ViT-B/16 Transformer blocks."""

from math import isfinite

import torch.nn as nn

from ...backbone_compressor import BackboneCompressor
from ...transformer_backbone import TransformerBackbone
from ...utils import (
    SVDDecomposition,
    compute_svd,
    make_low_rank_linear,
    progress,
    uniform_rank,
)
from ..backbone import ViTB16Backbone


class ViTB16SVDCompressor(BackboneCompressor):
    def __init__(
        self, backbone: TransformerBackbone, models=None, dataloaders=None
    ) -> None:
        super().__init__(backbone, models, dataloaders)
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
        self._installed_layers = self._original_layers.copy()
        self._decompositions: dict[str, SVDDecomposition] | None = None

    def _set_layer(self, name: str, layer: nn.Module) -> None:
        _, index, section, attr = name.split(".")
        setattr(getattr(self.backbone.blocks[int(index)], section), attr, layer)

    def _check_layers(self) -> None:
        for name, layer in self._installed_layers.items():
            _, index, section, attr = name.split(".")
            if (
                getattr(getattr(self.backbone.blocks[int(index)], section), attr)
                is not layer
            ):
                raise RuntimeError(f"Backbone layer {name!r} was modified externally")

    def decompose(self, verbose: bool = False) -> dict[str, SVDDecomposition]:
        if self._decompositions is None:
            self._check_layers()
            self._decompositions = {
                name: compute_svd(layer.weight)
                for name, layer in progress(
                    self._original_layers.items(), verbose, "SVD"
                )
            }
        return self._decompositions

    def _compress(self, ratio: float, verbose: bool = False) -> None:
        self._check_layers()
        if ratio < 1:
            ranks = {
                name: uniform_rank(layer.in_features, layer.out_features, ratio)
                for name, layer in self._original_layers.items()
            }
        else:
            ranks = {}
        previous = self._installed_layers.copy()
        installed = {}
        try:
            for name, original in progress(
                self._original_layers.items(), verbose, "Compressing"
            ):
                replacement = (
                    original
                    if ratio == 1
                    else make_low_rank_linear(
                        original, self._decompositions[name], ranks[name]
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
                f"Selected linear parameters: {before:,} -> {after:,} ({after / before:.1%})"
            )

    def __call__(self, ratio: float, verbose: bool = False) -> None:
        if not isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")
        if ratio < 1:
            for layer in self._original_layers.values():
                uniform_rank(layer.in_features, layer.out_features, ratio)
            self.decompose(verbose=verbose)
        self._compress(ratio, verbose=verbose)

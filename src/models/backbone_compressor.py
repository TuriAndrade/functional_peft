"""Interface for in-place backbone compression."""

from abc import ABC, abstractmethod

from .transformer_backbone import TransformerBackbone


class BackboneCompressor(ABC):
    def __init__(self, backbone: TransformerBackbone) -> None:
        if not isinstance(backbone, TransformerBackbone):
            raise TypeError("backbone must be a TransformerBackbone")

        self.backbone = backbone

    @abstractmethod
    def __call__(self, *args, **kwargs) -> None: ...

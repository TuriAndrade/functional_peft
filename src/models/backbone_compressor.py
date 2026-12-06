"""Interface for in-place backbone compression."""

from abc import ABC, abstractmethod

from .utils import Importance
from .transformer_backbone import TransformerBackbone


class BackboneCompressor(ABC):
    requires_importance: bool

    def __init__(self, backbone: TransformerBackbone) -> None:
        if not isinstance(backbone, TransformerBackbone):
            raise TypeError("backbone must be a TransformerBackbone")

        self.backbone = backbone

    @abstractmethod
    def estimate_importance(
        self,
        verbose: bool = False,
    ) -> Importance | None: ...

    @abstractmethod
    def __call__(self, *args, **kwargs) -> None: ...

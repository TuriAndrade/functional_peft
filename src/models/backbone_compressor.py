"""Interface for in-place backbone compression."""

from abc import ABC, abstractmethod

from torch.utils.data import DataLoader

from .peft_model import PEFTModel
from .transformer_backbone import TransformerBackbone


class BackboneCompressor(ABC):
    def __init__(
        self,
        backbone: TransformerBackbone,
        models: dict[str, PEFTModel] | None = None,
        dataloaders: dict[str, dict[str, DataLoader]] | None = None,
    ) -> None:
        if not isinstance(backbone, TransformerBackbone):
            raise TypeError("backbone must be a TransformerBackbone")
        if (models is None) != (dataloaders is None):
            raise ValueError("models and dataloaders must both be provided or omitted")
        if models is not None:
            if not models or set(models) != set(dataloaders):
                raise ValueError(
                    "models and dataloaders must have the same nonempty keys"
                )
            for name, model in models.items():
                if not isinstance(model, PEFTModel) or model.backbone is not backbone:
                    raise ValueError(f"{name!r} must be a PEFTModel sharing backbone")
                groups = dataloaders[name]
                if (
                    not isinstance(groups, dict)
                    or not groups
                    or any(
                        not isinstance(loader, DataLoader) for loader in groups.values()
                    )
                ):
                    raise ValueError(
                        f"{name!r} must have a nonempty dict of DataLoaders"
                    )
        self.backbone = backbone
        self.models = models
        self.dataloaders = dataloaders

    @abstractmethod
    def __call__(self, *args, **kwargs) -> None: ...

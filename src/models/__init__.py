from .vit_b16 import (
    ViTB16VPT,
    ViTB16AdaptFormer,
    ViTB16LoRA,
    ViTB16SSF,
    ViTB16Backbone,
    ViTB16SVDCompressor,
    ViTB16ASVDCompressor,
    ViTB16FWSVDCompressor,
    ViTB16SVDLLMCompressor,
    ViTB16FACTSCompressor,
    ViTB16WeightedActivationSVDCompressor,
    ViTB16WeightedLogOddsSVDCompressor,
)
from .peft_model import PEFTModel
from .transformer_backbone import TransformerBackbone
from .backbone_compressor import BackboneCompressor

models = {
    "vit_b16": {
        "backbone": ViTB16Backbone,
        "vpt": ViTB16VPT,
        "adaptformer": ViTB16AdaptFormer,
        "lora": ViTB16LoRA,
        "ssf": ViTB16SSF,
    },
}

backbone_compressors = {
    "vit_b16": {
        "svd": ViTB16SVDCompressor,
        "asvd": ViTB16ASVDCompressor,
        "fwsvd": ViTB16FWSVDCompressor,
        "svdllm": ViTB16SVDLLMCompressor,
        "facts": ViTB16FACTSCompressor,
        "wasvd": ViTB16WeightedActivationSVDCompressor,
        "wlosvd": ViTB16WeightedLogOddsSVDCompressor,
    },
}

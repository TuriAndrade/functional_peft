"""Build a single command for task importance analysis."""

import json
import shlex
from itertools import product

from .single_compression import COMPRESSION_METHODS as SINGLE_COMPRESSION_METHODS
from .single_compression import EVAL_SEEDS
from .top_1_acc import (
    DATASETS,
    DATASET_GROUPS,
    _resolve_methods,
    _resolve_names,
    _write_commands,
)


IMPORTANCE_ANALYSIS_ARGS = {
    "eval_seed": EVAL_SEEDS[0],
    "n_calibration_samples": 2048,
    "gpu_batch_size": 16,
    "num_workers": 0,
    "seed": 0,
    "device": "cuda",
    "override": False,
}

COMPRESSION_METHODS = {
    name: SINGLE_COMPRESSION_METHODS[name] for name in ("svdllm", "facts")
}
COMPRESSION_METHOD_GROUPS = {"all": list(COMPRESSION_METHODS)}


def build_importance_analysis_run(
    dataset_name_or_group: str = "all",
    backbone_name: str = "vit_b16",
    ft_name_or_group: str = "peft",
    compression_name_or_group: str = "all",
    output_name: str = "importance_analysis",
):
    dataset_names = _resolve_names(
        dataset_name_or_group, DATASET_GROUPS, DATASETS, "dataset"
    )
    ft_names = list(_resolve_methods(ft_name_or_group))
    if ft_name_or_group == "peft":
        ft_names = [name for name in ft_names if name != "vpt_shallow"]
    compression_names = _resolve_names(
        compression_name_or_group,
        COMPRESSION_METHOD_GROUPS,
        COMPRESSION_METHODS,
        "compression method",
    )
    tasks = list(product(dataset_names, ft_names))
    args = {
        **IMPORTANCE_ANALYSIS_ARGS,
        "backbone_name": backbone_name,
        "dataset_names": [dataset for dataset, _ in tasks],
        "peft_names": [ft for _, ft in tasks],
        "dataset_splits": [1] * len(tasks),
        "compression_methods": [
            COMPRESSION_METHODS[name]["compression_method"]
            for name in compression_names
        ],
        "compression_configs": [
            COMPRESSION_METHODS[name]["compression_config"]
            for name in compression_names
        ],
    }
    command = f"python -m scripts.analyze_task_importance --args-json {shlex.quote(json.dumps(args))}"
    _write_commands([command], output_name, 0)

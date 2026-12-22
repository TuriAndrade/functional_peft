"""Generate joint group compression evaluation commands."""

import json
import os
import shlex
import hashlib
from itertools import product
from pathlib import Path

from .eval_cross_model_compression import _select_models
from .eval_single_model_compression import (
    COMPRESSION_ARGS,
    COMPRESSION_METHODS,
    EVAL_SEEDS,
    get_experiment_id as get_single_experiment_id,
)
from .top_1_acc import (
    BACKBONES,
    BACKBONE_GROUPS,
    _resolve_methods,
    _resolve_names,
    _write_commands,
)


COMPRESSION_RATIOS = [0.5, 0.25]

HIGH_COMPATIBILITY_GROUPS = {
    "h3": ("eurosat", "gtsrb", "svhn"),
    "h4a": ("eurosat", "gtsrb", "svhn", "dtd"),
    "h4b": ("eurosat", "gtsrb", "svhn", "stanford_cars"),
    "h5": ("eurosat", "gtsrb", "svhn", "dtd", "stanford_cars"),
}

LOW_COMPATIBILITY_TASKS = ("cifar100", "food101")

COMPRESSION_GROUPS = {
    **HIGH_COMPATIBILITY_GROUPS,
    **{
        f"{name}_{task}": (*group, task)
        for name, group in HIGH_COMPATIBILITY_GROUPS.items()
        for task in LOW_COMPATIBILITY_TASKS
    },
    "all_7": (*HIGH_COMPATIBILITY_GROUPS["h5"], *LOW_COMPATIBILITY_TASKS),
}

RECONSTRUCTION_GEOMETRIES = {
    "svdllm": "column",
    "facts": "row_column",
}

AGGREGATION_METHODS = {
    "avg": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 1,
            "normalize": False,
        },
    },
    "avg_norm": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 1,
            "normalize": True,
        },
    },
    "power_2": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 2,
            "normalize": True,
        },
    },
    "power_4": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 4,
            "normalize": True,
        },
    },
}

for eta in (None, 1.0):
    name = f"dro_reconstruction_eta_{eta}"

    AGGREGATION_METHODS[name] = {
        "aggregation_mode": "dro",
        "aggregation_config": {
            "iterations": 50,
            "patience": 6,
            "eta": eta,
            "feedback": "reconstruction",
            "regret": True,
            "relative": True,
            "normalize": True,
        },
    }


for metric, baseline, eta in product(
    ("loss", "acc"),
    ("single", "original"),
    (None, 1.0),
):
    name = f"dro_{metric}_{baseline}_eta_{eta}"

    AGGREGATION_METHODS[name] = {
        "aggregation_mode": "dro",
        "aggregation_config": {
            "iterations": 50,
            "patience": 10,
            "eta": eta,
            "feedback": "loss",
            "metric": metric,
            "baseline": baseline,
            "regret": True,
            "relative": True,
            "normalize": True,
            "n_feedback_samples": None,
            "feedback_seed": 0,
        },
    }

for metric, baseline in product(
    ("loss", "acc"),
    ("single", "original"),
):
    name = f"erm_{metric}_{baseline}"

    AGGREGATION_METHODS[name] = {
        "aggregation_mode": "erm",
        "aggregation_config": {
            "iterations": 50,
            "patience": 10,
            "lr": 0.1,
            "perturbation": 0.1,
            "metric": metric,
            "baseline": baseline,
            "relative": True,
            "normalize": True,
            "n_feedback_samples": None,
            "feedback_seed": 0,
            "seed": 0,
        },
    }

AGGREGATION_METHOD_GROUPS = {
    "all": list(AGGREGATION_METHODS),
    "power": [
        name
        for name, args in AGGREGATION_METHODS.items()
        if args["aggregation_mode"] == "power"
    ],
    "dro": [name for name in AGGREGATION_METHODS if name.startswith("dro_")],
    "dro_reconstruction": [
        name for name in AGGREGATION_METHODS if name.startswith("dro_reconstruction")
    ],
    "dro_loss": [name for name in AGGREGATION_METHODS if name.startswith("dro_loss")],
    "dro_acc": [name for name in AGGREGATION_METHODS if name.startswith("dro_acc")],
    "erm": [name for name in AGGREGATION_METHODS if name.startswith("erm_")],
    "erm_loss": [name for name in AGGREGATION_METHODS if name.startswith("erm_loss")],
    "erm_acc": [name for name in AGGREGATION_METHODS if name.startswith("erm_acc")],
}


def get_experiment_id(args: dict) -> str:
    config = {
        "single_experiment_ids": sorted(args["single_experiment_ids"]),
        "aggregation_mode": args["aggregation_mode"],
        "aggregation_config": args["aggregation_config"],
        "seed": args["seed"],
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:16]


def _get_aggregation_args(aggregation_name, compression_name):
    method = AGGREGATION_METHODS[aggregation_name]
    config = method["aggregation_config"].copy()

    if config.get("feedback") == "reconstruction":
        config["geometry"] = RECONSTRUCTION_GEOMETRIES[compression_name]

    return {
        "aggregation_mode": method["aggregation_mode"],
        "aggregation_config": config,
    }


def build_joint_group_compression_runs(
    group_name: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    aggregation_name_or_group: str = "all",
    mode_name_or_group: str = "best",
    output_name: str = "joint_group_compression",
    max_runs_per_file: int = 0,
    random_seed: int = 0,
):
    groups = _resolve_names(
        group_name, {"all": list(COMPRESSION_GROUPS)}, list(COMPRESSION_GROUPS), "group"
    )
    datasets = list(
        dict.fromkeys(
            dataset for name in groups for dataset in COMPRESSION_GROUPS[name]
        )
    )
    backbones = _resolve_names(
        backbone_name_or_group, BACKBONE_GROUPS, BACKBONES, "backbone"
    )
    modes = _resolve_names(
        mode_name_or_group, {"all": ["best", "random"]}, ["best", "random"], "mode"
    )
    methods = _resolve_methods(ft_name_or_group)
    aggregations = _resolve_names(
        aggregation_name_or_group,
        AGGREGATION_METHOD_GROUPS,
        AGGREGATION_METHODS,
        "aggregation method",
    )

    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()

    experiments = {}

    for backbone, seed in product(backbones, EVAL_SEEDS):
        selected = {
            dataset: _select_models(root, backbone, dataset, methods, seed, random_seed)
            for dataset in datasets
        }

        for selection, compression in product(modes, ("svdllm", "facts")):
            single_ids = {
                dataset: get_single_experiment_id(
                    {
                        **COMPRESSION_ARGS,
                        **COMPRESSION_METHODS[compression],
                        "load_path": model[selection],
                    }
                )
                for dataset, model in selected.items()
            }

            for name in groups:
                group_ids = sorted(single_ids[d] for d in COMPRESSION_GROUPS[name])
                for aggregation in aggregations:
                    config = {
                        "single_experiment_ids": group_ids,
                        **_get_aggregation_args(aggregation, compression),
                    }

                    experiment_id = get_experiment_id(
                        {**config, "seed": COMPRESSION_ARGS["seed"]}
                    )

                    experiments[experiment_id] = {
                        "experiment_id": experiment_id,
                        **config,
                        "ratios": COMPRESSION_RATIOS,
                    }

    commands = [
        "python -m scripts.eval_joint_model_compression "
        f"--args-json {shlex.quote(json.dumps(args))}"
        for args in experiments.values()
    ]

    _write_commands(commands, output_name, max_runs_per_file)

"""Generate joint PEFT backbone compression evaluation commands."""

import json
import os
import shlex
from itertools import product
from pathlib import Path

from .eval_single_model_compression import (
    COMPRESSION_ARGS,
    COMPRESSION_METHODS,
    COMPRESSION_METHOD_GROUPS,
    EVAL_SEEDS,
    get_experiment_id,
    _get_load_path,
)
from .top_1_acc import (
    BACKBONES,
    BACKBONE_GROUPS,
    _resolve_names,
    _write_commands,
)


N_IMBALANCED_SPLITS = 5


DATASET_COMBINATIONS = {
    2: [
        ("cifar100", "stanford_cars"),
        ("dtd", "food101"),
        ("gtsrb", "svhn"),
        ("cifar100", "eurosat"),
    ],
    4: [
        ("cifar100", "stanford_cars", "dtd", "food101"),
        ("cifar100", "eurosat", "gtsrb", "svhn"),
    ],
    7: [
        (
            "cifar100",
            "stanford_cars",
            "dtd",
            "eurosat",
            "food101",
            "gtsrb",
            "svhn",
        ),
    ],
}


SPLIT_CONFIGURATIONS = {
    2: [
        (1, 1),
        (N_IMBALANCED_SPLITS, 1),
        (1, N_IMBALANCED_SPLITS),
    ],
    4: [
        (1, 1, 1, 1),
        (N_IMBALANCED_SPLITS, N_IMBALANCED_SPLITS, 1, 1),
        (1, 1, N_IMBALANCED_SPLITS, N_IMBALANCED_SPLITS),
    ],
    7: [
        (1, 1, 1, 1, 1, 1, 1),
        (
            N_IMBALANCED_SPLITS,
            N_IMBALANCED_SPLITS,
            N_IMBALANCED_SPLITS,
            1,
            N_IMBALANCED_SPLITS,
            1,
            1,
        ),
        (
            1,
            1,
            1,
            N_IMBALANCED_SPLITS,
            1,
            N_IMBALANCED_SPLITS,
            N_IMBALANCED_SPLITS,
        ),
    ],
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
    "power_2_norm": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 2,
            "normalize": True,
        },
    },
    "power_4_norm": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 4,
            "normalize": True,
        },
    },
}


AGGREGATION_METHOD_GROUPS = {
    "all": list(AGGREGATION_METHODS),
    "averages": ["avg", "avg_norm"],
    "power": ["power_2_norm", "power_4_norm"],
}

FT_NAMES = ["vpt_deep", "lora", "ssf", "adaptformer"]


def build_joint_compression_runs(
    backbone_name_or_group: str = "all",
    compression_name_or_group: str = "all",
    aggregation_name_or_group: str = "all",
    output_name: str = "joint_compression",
    max_runs_per_file: int = 0,
):
    backbone_names = _resolve_names(
        backbone_name_or_group,
        BACKBONE_GROUPS,
        BACKBONES,
        "backbone",
    )

    ft_names = FT_NAMES

    compression_names = _resolve_names(
        compression_name_or_group,
        COMPRESSION_METHOD_GROUPS,
        COMPRESSION_METHODS,
        "compression method",
    )

    aggregation_names = _resolve_names(
        aggregation_name_or_group,
        AGGREGATION_METHOD_GROUPS,
        AGGREGATION_METHODS,
        "aggregation method",
    )

    experiments_dir = os.environ.get("EXPERIMENTS_DIR", "./experiments")
    data_dir = Path(os.environ.get("DATA_DIR", "./")).expanduser().resolve()

    commands = []

    for backbone_name, ft_name, seed in product(backbone_names, ft_names, EVAL_SEEDS):
        for n_datasets, combinations in DATASET_COMBINATIONS.items():
            for dataset_names in combinations:
                model_paths = [
                    _get_load_path(
                        experiments_dir,
                        backbone_name,
                        dataset_name,
                        ft_name,
                        seed,
                    )
                    for dataset_name in dataset_names
                ]

                dataset_paths = [
                    str((data_dir / dataset_name).resolve())
                    for dataset_name in dataset_names
                ]

                for splits, compression_name, aggregation_name in product(
                    SPLIT_CONFIGURATIONS[n_datasets],
                    compression_names,
                    aggregation_names,
                ):
                    args = {
                        **COMPRESSION_ARGS,
                        **COMPRESSION_METHODS[compression_name],
                        **AGGREGATION_METHODS[aggregation_name],
                        "model_paths": model_paths,
                        "dataset_paths": dataset_paths,
                        "n_calibration_samples": [
                            COMPRESSION_ARGS["n_calibration_samples"]
                        ]
                        * n_datasets,
                        "n_test_samples": [COMPRESSION_ARGS["n_test_samples"]]
                        * n_datasets,
                        "dataset_splits": list(splits),
                    }

                    identity = {
                        key: value
                        for key, value in args.items()
                        if key
                        not in {
                            "ratios",
                            "override",
                            "device",
                            "num_workers",
                        }
                    }

                    args["experiment_id"] = get_experiment_id(identity)

                    commands.append(
                        "python -m scripts.eval_joint_model_compression "
                        f"--args-json {shlex.quote(json.dumps(args))}"
                    )

    _write_commands(
        commands,
        output_name,
        max_runs_per_file,
    )

    print(f"Generated {len(commands)} joint compression runs")

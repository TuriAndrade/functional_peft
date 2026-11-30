"""Generate independent single-checkpoint compression evaluation commands."""

import hashlib
import json
import os
import shlex
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .top_1_acc import (
    BACKBONES,
    BACKBONE_GROUPS,
    DATASETS,
    DATASET_GROUPS,
    _resolve_methods,
    _resolve_names,
    _write_commands,
)


COMPRESSION_ARGS = {
    "ratios": [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125],
    "n_calibration_samples": 2048,
    "n_test_samples": 2048,
    "gpu_batch_size": 16,
    "num_workers": 0,
    "seed": 0,
    "device": "cuda",
    "override": False,
}

COMPRESSION_METHODS = {
    "svd": {
        "compression_method": "svd",
        "compression_config": {
            "init": {},
            "importance": {},
            "compression": {},
        },
    },
    "asvd": {
        "compression_method": "asvd",
        "compression_config": {
            "init": {},
            "importance": {},
            "compression": {
                "alpha": 0.5,
                "eps": 1e-6,
            },
        },
    },
    "fwsvd": {
        "compression_method": "fwsvd",
        "compression_config": {
            "init": {},
            "importance": {
                "grad_chunk_size": 1,
                "accumulate_on_cpu": False,
            },
            "compression": {
                "eps": 1e-6,
            },
        },
    },
    "svdllm": {
        "compression_method": "svdllm",
        "compression_config": {
            "init": {},
            "importance": {
                "accumulate_on_cpu": False,
            },
            "compression": {
                "eps": 1e-6,
            },
        },
    },
    "facts": {
        "compression_method": "facts",
        "compression_config": {
            "init": {},
            "importance": {
                "accumulate_on_cpu": False,
                "grad_clip": 10.0,
                "normalization_eps": 1e-10,
            },
            "compression": {
                "row_alpha": 0.7,
                "col_alpha": 0.1,
                "eps": 1e-6,
            },
        },
    },
}


COMPRESSION_METHOD_GROUPS = {
    "svd_baselines": ["svd", "asvd", "fwsvd", "svdllm", "facts"],
    "all": list(COMPRESSION_METHODS),
}


EVAL_SEEDS = [1]


def get_experiment_id(compression_config: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            compression_config,
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()[:16]


def _get_ft_name(config):
    peft_name = config["peft_name"]
    peft_config = config["peft_config"]

    if peft_name == "vpt":
        if peft_config["prompt_length"] == 0:
            return "linear_probe"

        return f"vpt_{peft_config['prompt_mode']}"

    return peft_name


def _get_load_path(
    experiments_dir,
    backbone_name,
    dataset_name,
    ft_name,
    seed,
):
    eval_dir = os.path.join(
        experiments_dir,
        "top_1_acc_eval",
        backbone_name,
        dataset_name,
        ft_name,
    )

    if not os.path.isdir(eval_dir):
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")

    required_files = (
        "config.json",
        "model.pt",
        "train_summary.json",
        "test_acc_eval.json",
    )

    matches = []

    for run_name in sorted(os.listdir(eval_dir)):
        if not run_name.endswith(f"_seed-{seed}"):
            continue

        run_dir = os.path.join(eval_dir, run_name)

        if not os.path.isdir(run_dir) or not all(
            os.path.isfile(os.path.join(run_dir, name)) for name in required_files
        ):
            continue

        with open(
            os.path.join(run_dir, "config.json"),
            encoding="utf-8",
        ) as f:
            config = json.load(f)

        if (
            config["dataset_name"] != dataset_name
            or config["backbone_name"] != backbone_name
            or config["run_seed"] != seed
            or _get_ft_name(config) != ft_name
        ):
            raise ValueError(f"Checkpoint configuration mismatch: {run_dir}")

        matches.append(os.path.abspath(run_dir))

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one completed checkpoint for "
            f"{dataset_name}/{ft_name}/seed-{seed}, "
            f"found {len(matches)}: {matches}"
        )

    return matches[0]


def build_single_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    compression_name_or_group: str = "all",
    output_name: str = "single_compression",
    max_runs_per_file: int = 0,
):
    dataset_names = _resolve_names(
        dataset_name_or_group,
        DATASET_GROUPS,
        DATASETS,
        "dataset",
    )

    backbone_names = _resolve_names(
        backbone_name_or_group,
        BACKBONE_GROUPS,
        BACKBONES,
        "backbone",
    )

    ft_names = _resolve_methods(ft_name_or_group)

    compression_names = _resolve_names(
        compression_name_or_group,
        COMPRESSION_METHOD_GROUPS,
        COMPRESSION_METHODS,
        "compression method",
    )

    experiments_dir = os.environ.get("EXPERIMENTS_DIR", "./experiments")

    commands = []

    for backbone_name in backbone_names:
        for dataset_name in dataset_names:
            for ft_name in ft_names:
                for seed in EVAL_SEEDS:
                    load_path = _get_load_path(
                        experiments_dir,
                        backbone_name,
                        dataset_name,
                        ft_name,
                        seed,
                    )

                    for compression_name in compression_names:
                        method = COMPRESSION_METHODS[compression_name]

                        experiment_id = get_experiment_id(method["compression_config"])

                        args = {
                            **COMPRESSION_ARGS,
                            "compression_method": method["compression_method"],
                            "compression_config": method["compression_config"],
                            "load_path": load_path,
                            "experiment_id": experiment_id,
                        }

                        commands.append(
                            "python -m scripts.eval_single_model_compression "
                            f"--args-json {shlex.quote(json.dumps(args))}"
                        )

    _write_commands(
        commands,
        output_name,
        max_runs_per_file,
    )


def evaluate_single_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    compression_name_or_group: str = "all",
):
    dataset_names = _resolve_names(
        dataset_name_or_group,
        DATASET_GROUPS,
        DATASETS,
        "dataset",
    )

    backbone_names = _resolve_names(
        backbone_name_or_group,
        BACKBONE_GROUPS,
        BACKBONES,
        "backbone",
    )

    ft_names = _resolve_methods(ft_name_or_group)

    compression_names = _resolve_names(
        compression_name_or_group,
        COMPRESSION_METHOD_GROUPS,
        COMPRESSION_METHODS,
        "compression method",
    )

    experiments_dir = os.environ.get("EXPERIMENTS_DIR", "./experiments")

    ratios = sorted(
        map(float, COMPRESSION_ARGS["ratios"]),
        reverse=True,
    )

    methods = {
        name: {
            **COMPRESSION_METHODS[name],
            "experiment_id": get_experiment_id(
                COMPRESSION_METHODS[name]["compression_config"]
            ),
        }
        for name in compression_names
    }

    columns = [
        f"{name}_retention_{ratio}" for ratio in ratios for name in compression_names
    ]

    output_name = f"{compression_name_or_group}_single_compression_results"

    for backbone_name in backbone_names:
        output_dir = Path(experiments_dir) / "top_1_acc_eval" / backbone_name

        rows = {}

        for dataset_name in dataset_names:
            load_paths = [
                Path(
                    _get_load_path(
                        experiments_dir,
                        backbone_name,
                        dataset_name,
                        ft_name,
                        seed,
                    )
                )
                for ft_name in ft_names
                for seed in EVAL_SEEDS
            ]

            row = {}

            for ratio in ratios:
                for compression_name, method in methods.items():
                    accuracies = []

                    for load_path in load_paths:
                        result_path = (
                            load_path
                            / "compression_eval"
                            / str(ratio)
                            / method["compression_method"]
                            / method["experiment_id"]
                            / "results.json"
                        )

                        if not result_path.is_file():
                            raise FileNotFoundError(
                                f"Missing compression results: {result_path}"
                            )

                        with result_path.open(encoding="utf-8") as f:
                            results = json.load(f)

                        accuracies.append(float(results["accuracy"]["top1"]))

                    column = f"{compression_name}_retention_{ratio}"
                    row[column] = float(np.mean(accuracies))

            rows[dataset_name] = row

        df = pd.DataFrame.from_dict(
            rows,
            orient="index",
            columns=columns,
        )

        df.index.name = "dataset"

        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / f"{output_name}.csv"
        df.to_csv(csv_path, float_format="%.6f")

        n_cols = min(3, len(dataset_names))
        n_rows = math.ceil(len(dataset_names) / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.5 * n_cols, 3.5 * n_rows),
            squeeze=False,
        )

        axes = axes.ravel()

        for ax, dataset_name in zip(axes, dataset_names):
            for compression_name in compression_names:
                accuracies = [
                    df.loc[
                        dataset_name,
                        f"{compression_name}_retention_{ratio}",
                    ]
                    for ratio in ratios
                ]

                ax.plot(
                    ratios,
                    accuracies,
                    marker="o",
                    linewidth=1.8,
                    markersize=4,
                    label=compression_name.upper(),
                )

            ax.set_title(dataset_name)
            ax.set_xlabel("Retention ratio")
            ax.set_ylabel("Top-1 accuracy (%)")
            ax.set_xticks(ratios)
            ax.invert_xaxis()
            ax.grid(True, alpha=0.25)

        for ax in axes[len(dataset_names) :]:
            ax.set_visible(False)

        handles, labels = axes[0].get_legend_handles_labels()

        fig.suptitle(
            f"{backbone_name} — Single compression results",
            fontsize=14,
        )

        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(compression_names),
            frameon=False,
        )

        fig.tight_layout(rect=(0, 0.06, 1, 0.95))

        pdf_path = output_dir / f"{output_name}.pdf"

        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {csv_path}")
        print(f"Saved: {pdf_path}")

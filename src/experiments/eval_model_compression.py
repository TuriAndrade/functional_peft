import json
import os
import shlex

from .top_1_acc import (
    DATASETS,
    DATASET_GROUPS,
    BACKBONES,
    BACKBONE_GROUPS,
    EVAL_SEEDS,
    _resolve_names,
    _resolve_methods,
    _write_commands,
)


# ======================================================================
# COMPRESSION ARGS
# ======================================================================

COMPRESSION_ARGS = {
    "ratios": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
    "n_calibration_samples": 256,
    "n_test_samples": 256,
    "gpu_batch_size": 16,
    "num_workers": 2,
    "seed": 0,
    "device": "cuda",
    "override": False,
}


# ======================================================================
# COMPRESSION METHODS
# ======================================================================

COMPRESSION_METHODS = {
    "svd": {
        "compression_method": "svd",
        "compression_config": {},
    },
    **{
        f"asvd_{mode}": {
            "compression_method": "asvd",
            "compression_config": {
                "aggregation_mode": mode,
                "aggregation_config": {},
                "alpha": 0.5,
                "eps": 1e-6,
            },
        }
        for mode in ("avg", "max")
    },
    **{
        f"fwsvd_{mode}": {
            "compression_method": "fwsvd",
            "compression_config": {
                "aggregation_mode": mode,
                "aggregation_config": {},
                "eps": 1e-6,
                "grad_chunk_size": 1,
            },
        }
        for mode in ("avg", "max")
    },
}

COMPRESSION_METHOD_GROUPS = {
    "asvd": ["asvd_avg", "asvd_max"],
    "fwsvd": ["fwsvd_avg", "fwsvd_max"],
    "all": list(COMPRESSION_METHODS),
}


# ======================================================================
# HELPERS
# ======================================================================


def _get_ft_name(config):
    peft_name = config["peft_name"]
    peft_config = config["peft_config"]
    if peft_name == "vpt":
        if peft_config["prompt_length"] == 0:
            return "linear_probe"
        return f"vpt_{peft_config['prompt_mode']}"
    return peft_name


def _collect_load_paths(experiments_dir, backbone_name, dataset_names, ft_name, seed):
    load_paths = []
    required_files = (
        "config.json",
        "model.pt",
        "train_summary.json",
        "test_acc_eval.json",
    )
    for dataset_name in dataset_names:
        eval_dir = os.path.join(
            experiments_dir, "top_1_acc_eval", backbone_name, dataset_name, ft_name
        )
        if not os.path.isdir(eval_dir):
            raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")

        matches = []
        for run_name in sorted(os.listdir(eval_dir)):
            if not run_name.endswith(f"_seed-{seed}"):
                continue
            run_dir = os.path.join(eval_dir, run_name)
            if not os.path.isdir(run_dir) or not all(
                os.path.isfile(os.path.join(run_dir, name)) for name in required_files
            ):
                continue
            with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
                config = json.load(f)
            if (
                config["dataset_name"] != dataset_name
                or config["backbone_name"] != backbone_name
                or config["run_seed"] != seed
                or _get_ft_name(config) != ft_name
            ):
                raise ValueError(f"Checkpoint configuration mismatch: {run_dir}")
            matches.append(os.path.abspath(run_dir))

        if not matches:
            raise FileNotFoundError(
                f"No completed evaluation checkpoint for seed {seed}: {eval_dir}"
            )
        if len(matches) != 1:
            raise ValueError(
                f"Multiple completed checkpoints for seed {seed}: {matches}"
            )
        load_paths.append(matches[0])
    return load_paths


# ======================================================================
# BUILD COMPRESSION RUNS
# ======================================================================


def build_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    compression_name_or_group: str = "all",
    output_name: str = "compression_eval",
    max_runs_per_file: int = 0,
):
    dataset_names = _resolve_names(
        dataset_name_or_group, DATASET_GROUPS, DATASETS, "dataset"
    )
    backbone_names = _resolve_names(
        backbone_name_or_group, BACKBONE_GROUPS, BACKBONES, "backbone"
    )
    methods = _resolve_methods(ft_name_or_group)
    compression_names = _resolve_names(
        compression_name_or_group,
        COMPRESSION_METHOD_GROUPS,
        COMPRESSION_METHODS,
        "compression method",
    )
    experiments_dir = os.environ.get("EXPERIMENTS_DIR", "./experiments")
    commands = []
    for backbone_name in backbone_names:
        for ft_name in methods:
            for seed in EVAL_SEEDS:
                load_paths = _collect_load_paths(
                    experiments_dir, backbone_name, dataset_names, ft_name, seed
                )
                for compression_name in compression_names:
                    args = {
                        **COMPRESSION_ARGS,
                        **COMPRESSION_METHODS[compression_name],
                        "load_path": load_paths,
                        "n_calibration_samples": [
                            COMPRESSION_ARGS["n_calibration_samples"]
                        ]
                        * len(load_paths),
                        "n_test_samples": [COMPRESSION_ARGS["n_test_samples"]]
                        * len(load_paths),
                    }
                    args_json = json.dumps(args)
                    commands.append(
                        f"python -m scripts.eval_model_compression "
                        f"--args-json {shlex.quote(args_json)}"
                    )
    _write_commands(commands, output_name, max_runs_per_file)

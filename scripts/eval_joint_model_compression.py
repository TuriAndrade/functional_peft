"""Evaluate joint backbone compression using cached single-task importances."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

from scripts.eval_cross_model_compression import (
    _build_compressor,
    _build_models,
    _evaluate,
    _load_importance,
    _read,
    _save_json,
    _test_loader,
)
from scripts.eval_single_model_compression import _build_dataloaders
from src.models import backbone_compressors
from src.models.utils import AGGREGATORS, AggregationContext
from src.utils import parse_args_json, set_seed


def _parse_args():
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)

    parser.add_argument("--experiment-id")
    parser.add_argument("--single-experiment-ids", type=json.loads)
    parser.add_argument("--aggregation-mode")
    parser.add_argument("--aggregation-config", type=json.loads, default={})
    parser.add_argument("--ratios", type=json.loads)
    parser.add_argument("--n-test-samples", type=json.loads)
    parser.add_argument("--gpu-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--override", action=argparse.BooleanOptionalAction, default=False
    )

    args = parse_args_json(parser)

    ids = getattr(args, "single_experiment_ids", None)
    if (
        not getattr(args, "experiment_id", None)
        or not isinstance(ids, list)
        or len(ids) < 2
        or len(set(ids)) != len(ids)
    ):
        parser.error(
            "Provide --experiment-id and at least two distinct single experiment IDs"
        )

    if getattr(args, "aggregation_mode", None) not in AGGREGATORS:
        parser.error(f"Expected aggregation mode in {list(AGGREGATORS)}")

    return args


def _load_experiments(args, root):
    folders = []
    configs = []

    for experiment_id in args.single_experiment_ids:
        matches = [
            p
            for p in (root / "single_compression_eval").glob(f"*/{experiment_id}")
            if p.is_dir()
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one single experiment for {experiment_id}, "
                f"found {len(matches)}"
            )

        folders.append(matches[0])
        configs.append(_read(matches[0] / "config.json"))

    cfg = configs[0]

    for folder, config in zip(folders, configs):
        for key in (
            "backbone_name",
            "backbone_config",
            "compression_method",
            "compression_config",
            "seed",
            "n_test_samples",
        ):
            if config.get(key) != cfg.get(key):
                raise ValueError(f"Incompatible {key}: {folder}")

        if config["dataset"]["img_size"] != cfg["dataset"]["img_size"]:
            raise ValueError(f"Incompatible image size: {folder}")

    args.model_paths = [c["load_path"] for c in configs]
    args.seed = cfg["seed"]

    for key in ("gpu_batch_size", "num_workers", "n_test_samples"):
        if not hasattr(args, key):
            setattr(args, key, cfg[key])

    importance_paths = [
        folder / (config.get("importance_path") or "importance.pt")
        for folder, config in zip(folders, configs)
    ]

    return folders, configs, importance_paths


def main():
    args = _parse_args()
    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()

    folders, configs, importance_paths = _load_experiments(args, root)
    cfg = configs[0]
    name = cfg["backbone_name"]
    compression = cfg["compression_config"]
    cls = backbone_compressors[name][cfg["compression_method"]]

    if not cls.requires_importance:
        raise ValueError("Joint compression requires task-dependent importance")

    ratios = getattr(args, "ratios", None)
    if ratios is None:
        ratios = set.intersection(
            *[set(_read(folder / "results.json")) for folder in folders]
        )
        ratios = list(ratios)

    ratios = sorted(
        {float(r) for r in (ratios if isinstance(ratios, list) else [ratios])},
        reverse=True,
    )
    if not ratios or not all(0 < r <= 1 for r in ratios):
        raise ValueError("Ratios must be in (0, 1]")

    output = root / "joint_compression_eval" / name / args.experiment_id
    output.mkdir(parents=True, exist_ok=True)
    config_path, result_path = output / "config.json", output / "results.json"

    records = [
        {
            "model_index": i,
            "single_experiment_id": args.single_experiment_ids[i],
            "model_path": config["load_path"],
            "importance_path": str(importance_paths[i]),
            **{
                k: config[k]
                for k in ("dataset_name", "peft_name", "run_seed", "peft_config")
            },
        }
        for i, config in enumerate(configs)
    ]

    metadata = {
        "experiment_id": args.experiment_id,
        "single_experiment_ids": args.single_experiment_ids,
        "backbone_name": name,
        "backbone_config": cfg.get("backbone_config"),
        "compression_method": cfg["compression_method"],
        "compression_config": compression,
        "aggregation_mode": args.aggregation_mode,
        "aggregation_config": args.aggregation_config,
        "seed": args.seed,
        "n_test_samples": args.n_test_samples,
        "gpu_batch_size": args.gpu_batch_size,
        "num_workers": args.num_workers,
        "models": records,
    }

    old = _read(config_path) if config_path.exists() else {}
    results = _read(result_path) if result_path.exists() else {}

    if old:
        for key in metadata:
            if key not in {"gpu_batch_size", "num_workers", "n_test_samples"}:
                if old.get(key) != metadata[key]:
                    raise ValueError(f"Experiment ID reused with different {key}")

        if old["n_test_samples"] != args.n_test_samples:
            results = {}
            _save_json(results, result_path)

    _save_json(metadata, config_path)

    pending = {}
    for ratio in ratios:
        done = {m["model_index"] for m in results.get(str(ratio), {}).get("models", [])}
        todo = [i for i in range(len(configs)) if args.override or i not in done]
        if todo:
            pending[ratio] = todo

    if not pending:
        print("Experiment already done. Skipping.")
        return

    compressing = any(r < 1 for r in pending)

    if compressing:
        for path in importance_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing single-task importance: {path}")

    set_seed(args.seed)
    backbone, models = _build_models(args, configs)
    original = sum(p.numel() for p in backbone.parameters())

    test_loaders = {
        i: _test_loader(args, configs[i]) for i in set().union(*pending.values())
    }

    calibration_loaders = []
    if compressing and (
        args.aggregation_mode == "erm"
        or (
            args.aggregation_mode == "dro"
            and args.aggregation_config.get("feedback") == "loss"
        )
    ):
        for config in configs:
            args.n_calibration_samples = config["n_calibration_samples"]
            loader, _ = _build_dataloaders(args, config, calibrate=True, evaluate=False)
            calibration_loaders.append(loader)

    def compress(ratio, importance, verbose=False, task_index=0):
        trial, adapters = deepcopy((backbone, models))
        compressor = _build_compressor(cls, trial, None, None, compression)
        compressor(
            ratio,
            importance=importance,
            verbose=verbose,
            **compression["compression"],
        )
        trial.eval()
        return trial, adapters

    aggregator = None
    if compressing:
        context = AggregationContext(
            backbone=backbone,
            models=models,
            calibration_loaders=calibration_loaders,
            task_model_indices=list(range(len(models))),
            compressor_cls=cls,
            compression_config=compression,
            device=args.device,
            compress=compress,
        )

        importances = (_load_importance(path, args.device) for path in importance_paths)

        aggregator = AGGREGATORS[args.aggregation_mode](
            importances,
            context=context,
            **args.aggregation_config,
        )

    for ratio, indices in pending.items():
        print(f"\n===== Retained ratio {ratio:g} =====", flush=True)
        set_seed(args.seed)

        trial, adapters = backbone, models
        diagnostics = None

        if ratio < 1:
            importance = aggregator(ratio)
            trial, adapters = compress(ratio, importance, verbose=True)
            del importance

            if hasattr(aggregator, "diagnostics"):
                diagnostics = aggregator.diagnostics(ratio)

        count = sum(p.numel() for p in trial.parameters())

        entry = results.setdefault(
            str(ratio),
            {
                "original_backbone_params": original,
                "backbone_params": count,
                "actual_retention_ratio": count / original,
                "actual_compression": 1 - count / original,
                "models": [],
            },
        )

        if diagnostics is not None:
            entry["aggregation_diagnostics"] = diagnostics

        scores = {m["model_index"]: m for m in entry["models"]}

        for i in indices:
            print(f"Retention {ratio:g} | {args.model_paths[i]}", flush=True)

            metrics = _evaluate(adapters[i], test_loaders[i], output, args.device)

            scores[i] = {**records[i], **metrics}
            entry["models"] = [scores[j] for j in sorted(scores)]
            _save_json(results, result_path)

        del trial, adapters


if __name__ == "__main__":
    main()

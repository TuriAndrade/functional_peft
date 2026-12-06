"""Evaluate joint PEFT backbone compression across multiple tasks."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import fcntl
import hashlib
from copy import deepcopy
from inspect import signature
import json
import os
from pathlib import Path
from uuid import uuid4

import torch

from src.datasets import datasets
from src.models import backbone_compressors, models
from src.models.utils import AGGREGATORS, AggregationContext
from src.trainers import SupervisedTrainer
from src.utils import parse_args_json, save_config, seed_worker, set_seed


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Joint PEFT backbone compression and evaluation.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--experiment-id")
    parser.add_argument("--model-paths", type=json.loads)
    parser.add_argument("--dataset-paths", type=json.loads)
    parser.add_argument("--n-calibration-samples", type=json.loads)
    parser.add_argument("--n-test-samples", type=json.loads)
    parser.add_argument("--dataset-splits", type=json.loads)
    parser.add_argument("--compression-method")
    parser.add_argument("--compression-config", type=json.loads)
    parser.add_argument("--aggregation-mode")
    parser.add_argument("--aggregation-config", type=json.loads)
    parser.add_argument("--ratios", type=json.loads)
    parser.add_argument("--gpu-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--override", action=argparse.BooleanOptionalAction)
    return parser


def _load_configs(args):
    configs = []
    for model_path in args.model_paths:
        with (Path(model_path) / "config.json").open(encoding="utf-8") as f:
            configs.append(json.load(f))

    reference = configs[0]
    for config in configs[1:]:
        if (
            config["backbone_name"] != reference["backbone_name"]
            or config["dataset"]["img_size"] != reference["dataset"]["img_size"]
            or config.get("backbone_config") != reference.get("backbone_config")
        ):
            raise ValueError("All models must use the same backbone configuration")
    return configs


def _save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        save_config(config=obj, path=tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_experiment_config(args, configs, output_dir, importance_paths):
    metadata = {
        key: value
        for key, value in vars(args).items()
        if key not in {"override", "ratios"}
    }
    metadata.update(
        backbone_name=configs[0]["backbone_name"],
        calibration_split="val",
        evaluation_split="test",
        models=[
            {
                "model_index": i,
                "model_path": args.model_paths[i],
                "dataset_path": args.dataset_paths[i],
                **{
                    key: config[key]
                    for key in (
                        "dataset_name",
                        "backbone_name",
                        "peft_name",
                        "peft_config",
                        "run_seed",
                    )
                },
                "backbone_config": config.get("backbone_config"),
                "img_size": config["dataset"]["img_size"],
                "split_seed": config["dataset"]["split_seed"],
                "partition": config["dataset"].get("partition"),
                "class_to_idx": config["dataset"]["class_to_idx"],
            }
            for i, config in enumerate(configs)
        ],
    )
    metadata["importance_cache"] = [
        {
            "task_index": task_index,
            "model_index": i,
            "dataset_name": configs[i]["dataset_name"],
            "dataset_splits": len(importance_paths[i]),
            "split_index": rank,
            "path": str(path.relative_to(output_dir.parent.parent)),
        }
        for task_index, (i, rank, path) in enumerate(
            (i, rank, path)
            for i, paths in enumerate(importance_paths)
            for rank, path in enumerate(paths)
        )
    ]
    _save_json(metadata, output_dir / "config.json")


def _partition_loaders(dataset, split, n_samples, splits, loader_kwargs):
    available = dataset.get_split_counts()[split]
    total = available if n_samples is None else min(n_samples, available)
    loaders = [
        dataset.get_dataloader(
            split=split,
            n_samples=None if n_samples is None else total,
            rank=rank,
            world_size=splits,
            **loader_kwargs,
        )
        for rank in range(splits)
    ]
    counts = [len(loader.sampler) for loader in loaders]
    if not counts or min(counts) == 0 or sum(counts) != total:
        raise ValueError(
            f"Invalid {split} partitions: {counts}, expected {total} samples"
        )
    return loaders


def _build_dataloaders(args, configs, calibrate, evaluate=True):
    loader_kwargs = {
        "batch_size": args.gpu_batch_size,
        "num_workers": args.num_workers,
        "worker_init_fn": seed_worker,
        "seed": args.seed,
        "shuffle": False,
        "transform_mode": "deterministic",
        "pin_memory": torch.device(args.device).type == "cuda",
        "persistent_workers": False,
    }
    calibration_loaders, test_loaders = [], []
    for i, config in enumerate(configs):
        dataset_config = config["dataset"]
        dataset_kwargs = {
            "root": args.dataset_paths[i],
            "img_size": dataset_config["img_size"],
            "seed": dataset_config["split_seed"],
        }
        if "partition" in dataset_config:
            dataset_kwargs["partition"] = dataset_config["partition"]
        dataset = datasets[config["dataset_name"]](**dataset_kwargs)
        if dataset.class_to_idx != dataset_config["class_to_idx"]:
            raise ValueError(f"Class mapping differs from checkpoint for model {i}")

        splits = args.dataset_splits[i]
        calibration_loaders.append(
            _partition_loaders(
                dataset, "val", args.n_calibration_samples[i], splits, loader_kwargs
            )
            if calibrate
            else []
        )
        test_loaders.append(
            _partition_loaders(
                dataset, "test", args.n_test_samples[i], splits, loader_kwargs
            )
            if evaluate
            else []
        )
    return calibration_loaders, test_loaders


def _build_models(args, configs):
    model_classes = models[configs[0]["backbone_name"]]
    backbone = model_classes["backbone"](img_size=configs[0]["dataset"]["img_size"])
    backbone.freeze()
    peft_models = []
    for model_path, config in zip(args.model_paths, configs):
        model = model_classes[config["peft_name"]](
            backbone=backbone,
            n_classes=datasets[config["dataset_name"]].N_CLASSES,
            **config["peft_config"],
        )
        state_dict = torch.load(
            Path(model_path) / "model.pt", map_location="cpu", weights_only=True
        )
        expected = {
            key for key in model.state_dict() if not key.startswith("backbone.")
        }
        if set(state_dict) != expected:
            raise ValueError(f"Checkpoint does not match the PEFT model: {model_path}")
        model.load_state_dict(state_dict, strict=False)
        model.requires_grad_(False)
        model.to(args.device).eval()
        if model.backbone is not backbone:
            raise ValueError(f"Model does not share the backbone: {model_path}")
        peft_models.append(model)
    return backbone, peft_models


def _build_compressor(compressor_cls, backbone, model, dataloader, config):
    available = {"backbone": backbone, "model": model, "dataloader": dataloader}
    kwargs = {
        name: available[name]
        for name in signature(compressor_cls).parameters
        if name in available
    }
    return compressor_cls(**kwargs, **config["init"])


def get_experiment_id(compression_config):
    return hashlib.sha256(
        json.dumps(compression_config, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:16]


def _get_ft_name(config):
    name = config["peft_name"]
    if name == "vpt":
        peft_config = config["peft_config"]
        if peft_config["prompt_length"] == 0:
            return "linear_probe"
        return f"vpt_{peft_config['prompt_mode']}"
    return name


def _get_importance_paths(args, configs, cache_dir):
    compression_id = get_experiment_id(args.compression_config)
    return [
        [
            cache_dir
            / _get_ft_name(config)
            / args.compression_method
            / compression_id
            / f"{config['dataset_name']}_{splits}_splits_{rank}.pt"
            for rank in range(splits)
        ]
        for config, splits in zip(configs, args.dataset_splits)
    ]


def _save_importance(importance, path):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        # PyTorch serializes storage on CPU and retains original device tags.
        torch.save(importance, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_importance(path, device):
    # Preserve CPU tensors and remap accelerator tensors to this job's device.
    print(f"Loading cached importance: {path}", flush=True)
    return torch.load(
        path,
        map_location=lambda storage, location: (
            storage if location == "cpu" else storage.to(device=torch.device(device))
        ),
        weights_only=True,
    )


def _load_or_compute_importance(args, compressor_cls, backbone, model, loader, path):
    if path.is_file():
        return _load_importance(path, args.device)

    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file: removing it can break synchronization between waiters.
    with path.with_suffix(".pt.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return _load_importance(path, args.device)

        print(f"Estimating importance: {path}", flush=True)
        config = args.compression_config
        compressor = _build_compressor(compressor_cls, backbone, model, loader, config)
        importance = compressor.estimate_importance(
            verbose=True, **config["importance"]
        )
        if importance is None:
            raise RuntimeError("Joint aggregation requires task importance estimates")
        del compressor
        _save_importance(importance, path)
        return importance


def _iter_importances(
    args, compressor_cls, backbone, models, loaders, paths, missing_only=False
):
    for model, partitions, task_paths in zip(models, loaders, paths):
        for loader, path in zip(partitions, task_paths):
            if missing_only and path.is_file():
                continue
            yield _load_or_compute_importance(
                args, compressor_cls, backbone, model, loader, path
            )


def _evaluate(
    args,
    configs,
    backbone,
    models,
    test_loaders,
    calibration_counts,
    ratio,
    output_dir,
    original_params,
    aggregation_diagnostics=None,
):
    print(f"\n===== Retained ratio {ratio:g} =====", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "results.json"
    backbone.eval()
    tasks = []
    for i, (config, model, loaders) in enumerate(zip(configs, models, test_loaders)):
        model.eval()
        trainer = SupervisedTrainer(model=model, save_dir=output_dir)
        for rank, loader in enumerate(loaders):
            print(
                f"Evaluating {config['dataset_name']} / "
                f"split {rank + 1}/{len(loaders)}",
                flush=True,
            )

            tmp_name = f".test_acc_eval.{uuid4().hex}.tmp.json"
            try:
                evaluation = trainer.evaluate_acc(
                    loader=loader, topk=(1,), save_name=tmp_name, device=args.device
                )
                if evaluation["n_samples"] != len(loader.sampler):
                    raise RuntimeError(
                        f"Unexpected evaluation sample count: model {i}, split {rank}"
                    )
                tasks.append(
                    {
                        **evaluation,
                        "task_index": len(tasks),
                        "model_index": i,
                        "model_path": args.model_paths[i],
                        "dataset_path": args.dataset_paths[i],
                        "dataset_name": config["dataset_name"],
                        "peft_name": config["peft_name"],
                        "peft_config": config["peft_config"],
                        "split_index": rank,
                        "dataset_splits": len(loaders),
                        "n_calibration_samples": calibration_counts[i][rank]
                        if ratio < 1 and calibration_counts[i]
                        else None,
                    }
                )
            finally:
                (output_dir / tmp_name).unlink(missing_ok=True)

    backbone_params = sum(p.numel() for p in backbone.parameters())
    _save_json(
        {
            "ratio": ratio,
            "compression_method": args.compression_method,
            "aggregation_mode": args.aggregation_mode,
            "aggregation_config": args.aggregation_config,
            "original_backbone_params": original_params,
            "backbone_params": backbone_params,
            "actual_retention_ratio": backbone_params / original_params,
            "actual_compression": 1 - backbone_params / original_params,
            "tasks": tasks,
            **(
                {"aggregation_diagnostics": aggregation_diagnostics}
                if aggregation_diagnostics is not None
                else {}
            ),
        },
        result_path,
    )


def main():
    args = parse_args_json(_build_parser())
    for name in ("model_paths", "dataset_paths"):
        setattr(
            args,
            name,
            [str(Path(p).expanduser().resolve()) for p in getattr(args, name)],
        )
    n_models = len(args.model_paths)
    if not n_models or any(
        len(values) != n_models
        for values in (
            args.dataset_paths,
            args.n_calibration_samples,
            args.n_test_samples,
            args.dataset_splits,
        )
    ):
        raise ValueError("All per-model arguments must have the same nonzero length")
    if any(splits <= 0 for splits in args.dataset_splits):
        raise ValueError("Dataset split counts must be positive")
    ratios = args.ratios if isinstance(args.ratios, list) else [args.ratios]
    args.ratios = sorted(set(map(float, ratios)), reverse=True)
    if not args.ratios or not all(0 < ratio <= 1 for ratio in args.ratios):
        raise ValueError("Ratios must be in (0, 1]")
    set_seed(args.seed)

    configs = _load_configs(args)
    compressor_cls = backbone_compressors[configs[0]["backbone_name"]][
        args.compression_method
    ]
    requires_importance = compressor_cls.requires_importance
    config = args.compression_config

    joint_dir = (
        Path(os.environ.get("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()
        / "top_1_acc_eval"
        / configs[0]["backbone_name"]
        / "joint_compression_eval"
    )
    output_dir = joint_dir / "compression_eval" / args.experiment_id
    importance_paths = (
        _get_importance_paths(args, configs, joint_dir / "importance_cache")
        if requires_importance
        else []
    )
    missing_importances = any(ratio < 1 for ratio in args.ratios) and any(
        not path.is_file() for paths in importance_paths for path in paths
    )
    pending = {
        ratio: output_dir / str(ratio)
        for ratio in args.ratios
        if args.override or not (output_dir / str(ratio) / "results.json").is_file()
    }
    _save_experiment_config(args, configs, output_dir, importance_paths)
    if not pending and not missing_importances:
        print("Experiment already done. Skipping.")
        return

    calibration_loaders, test_loaders = _build_dataloaders(
        args,
        configs,
        calibrate=requires_importance
        and (missing_importances or any(ratio < 1 for ratio in pending)),
        evaluate=bool(pending),
    )
    calibration_counts = [
        [len(loader.sampler) for loader in loaders] for loaders in calibration_loaders
    ]
    backbone, peft_models = _build_models(args, configs)
    original_params = sum(p.numel() for p in backbone.parameters())

    if 1.0 in pending:
        _evaluate(
            args,
            configs,
            backbone,
            peft_models,
            test_loaders,
            calibration_counts,
            1.0,
            pending.pop(1.0),
            original_params,
        )
    set_seed(args.seed)
    if not pending:
        if missing_importances:
            for _ in _iter_importances(
                args,
                compressor_cls,
                backbone,
                peft_models,
                calibration_loaders,
                importance_paths,
                missing_only=True,
            ):
                pass
        return

    # Importance-free compression: reuse decompositions across ratios.
    if not requires_importance:
        compressor = _build_compressor(compressor_cls, backbone, None, None, config)
        for ratio, ratio_dir in pending.items():
            compressor(ratio, importance=None, verbose=True, **config["compression"])
            _evaluate(
                args,
                configs,
                backbone,
                peft_models,
                test_loaders,
                calibration_counts,
                ratio,
                ratio_dir,
                original_params,
            )
        return

    # Importance-dependent compression.
    task_model_indices = [
        i for i, partitions in enumerate(calibration_loaders) for _ in partitions
    ]
    task_loaders = [
        loader for partitions in calibration_loaders for loader in partitions
    ]

    # Copy the model bundle together so all copied adapters share the same backbone.
    # Keep the original bundle untouched across ratios and aggregation trials.
    def compress(ratio, importance, verbose=False, task_index=0):
        trial_backbone, trial_models = deepcopy((backbone, peft_models))
        compressor = _build_compressor(
            compressor_cls,
            trial_backbone,
            trial_models[task_model_indices[task_index]],
            task_loaders[task_index],
            config,
        )
        compressor(
            ratio, importance=importance, verbose=verbose, **config["compression"]
        )
        trial_backbone.eval()
        return trial_backbone, trial_models

    context = AggregationContext(
        backbone=backbone,
        models=peft_models,
        calibration_loaders=task_loaders,
        task_model_indices=task_model_indices,
        compressor_cls=compressor_cls,
        compression_config=config,
        device=args.device,
        compress=compress,
    )
    importance_iter = _iter_importances(
        args,
        compressor_cls,
        backbone,
        peft_models,
        calibration_loaders,
        importance_paths,
    )
    aggregator = AGGREGATORS[args.aggregation_mode](
        importance_iter,
        context=context,
        **args.aggregation_config,
    )

    for ratio, ratio_dir in pending.items():
        importance = aggregator(ratio)
        compressed_backbone, compressed_models = compress(
            ratio, importance, verbose=True
        )
        del importance
        _evaluate(
            args,
            configs,
            compressed_backbone,
            compressed_models,
            test_loaders,
            calibration_counts,
            ratio,
            ratio_dir,
            original_params,
            aggregation_diagnostics=(
                aggregator.diagnostics(ratio)
                if hasattr(aggregator, "diagnostics")
                else None
            ),
        )
        del compressed_backbone, compressed_models

    # Ensure every task is cached even if an aggregator stops consuming early.
    for _ in importance_iter:
        pass


if __name__ == "__main__":
    main()

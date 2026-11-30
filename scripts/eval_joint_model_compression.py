"""Evaluate joint PEFT backbone compression across multiple tasks."""

from dotenv import load_dotenv

load_dotenv()

import argparse
from copy import deepcopy
from inspect import signature
import json
import os
from pathlib import Path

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
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        save_config(config=obj, path=tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_experiment_config(args, configs, output_dir):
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


def _build_dataloaders(args, configs, calibrate):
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


def _iter_importances(args, configs, compressor_cls, backbone, models, loaders):
    config = args.compression_config
    for checkpoint, model, partitions in zip(configs, models, loaders):
        for rank, loader in enumerate(partitions):
            print(
                f"\n===== Importance: {checkpoint['dataset_name']} / "
                f"split {rank + 1}/{len(partitions)} =====",
                flush=True,
            )
            compressor = _build_compressor(
                compressor_cls, backbone, model, loader, config
            )
            importance = compressor.estimate_importance(
                verbose=True, **config["importance"]
            )
            if importance is None:
                raise RuntimeError(
                    "Joint aggregation requires task importance estimates"
                )
            del compressor
            yield importance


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
    if args.override:
        result_path.unlink(missing_ok=True)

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
            tmp_name = f".test_acc_eval.{os.getpid()}.{i}.{rank}.tmp.json"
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
                        if ratio < 1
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

    output_dir = (
        Path(os.environ.get("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()
        / "top_1_acc_eval"
        / configs[0]["backbone_name"]
        / "multitask_compression_eval"
        / args.experiment_id
    )
    pending = {
        ratio: output_dir / str(ratio)
        for ratio in args.ratios
        if args.override or not (output_dir / str(ratio) / "results.json").is_file()
    }
    if not pending:
        print("Experiment already done. Skipping.")
        return

    _save_experiment_config(args, configs, output_dir)
    calibration_loaders, test_loaders = _build_dataloaders(
        args, configs, calibrate=any(ratio < 1 for ratio in pending)
    )
    calibration_counts = [
        [len(loader.sampler) for loader in loaders] for loaders in calibration_loaders
    ]
    backbone, peft_models = _build_models(args, configs)
    original_params = sum(p.numel() for p in backbone.parameters())
    compressor_cls = backbone_compressors[configs[0]["backbone_name"]][
        args.compression_method
    ]
    config = args.compression_config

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
    if not pending:
        return

    set_seed(args.seed)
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
    aggregator = AGGREGATORS[args.aggregation_mode](
        _iter_importances(
            args, configs, compressor_cls, backbone, peft_models, calibration_loaders
        ),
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


if __name__ == "__main__":
    main()

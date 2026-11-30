"""Evaluate one PEFT checkpoint under multiple backbone compression ratios."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import inspect
import json
import os
from pathlib import Path

import torch

from src.datasets import datasets
from src.models import backbone_compressors, models
from src.trainers import SupervisedTrainer
from src.utils import parse_args_json, save_config, seed_worker, set_seed


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Single PEFT backbone compression and evaluation.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--experiment-id")
    parser.add_argument("--compression-method")
    parser.add_argument("--compression-config", type=json.loads)
    parser.add_argument("--ratios", type=json.loads)
    parser.add_argument("--n-calibration-samples", type=int)
    parser.add_argument("--n-test-samples", type=json.loads)
    parser.add_argument("--gpu-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--load-path")
    parser.add_argument("--override", action=argparse.BooleanOptionalAction)
    return parser


def _build_dataloaders(args, config, calibrate):
    dataset_config = config["dataset"]
    dataset_kwargs = {
        "img_size": dataset_config["img_size"],
        "seed": dataset_config["split_seed"],
    }
    if "partition" in dataset_config:
        dataset_kwargs["partition"] = dataset_config["partition"]

    dataset = datasets[config["dataset_name"]](**dataset_kwargs)
    if dataset.class_to_idx != dataset_config["class_to_idx"]:
        raise ValueError("Class mapping differs from checkpoint")

    counts = dataset.get_split_counts()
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

    calibration_loader = None
    if calibrate:
        calibration_loader = dataset.get_dataloader(
            split="val",
            n_samples=min(args.n_calibration_samples, counts["val"]),
            **loader_kwargs,
        )

    test_loader = dataset.get_dataloader(
        split="test",
        n_samples=(
            None
            if args.n_test_samples is None
            else min(args.n_test_samples, counts["test"])
        ),
        **loader_kwargs,
    )
    return calibration_loader, test_loader


def _build_model(args, config):
    model_classes = models[config["backbone_name"]]
    backbone = model_classes["backbone"](img_size=config["dataset"]["img_size"])
    backbone.freeze()

    model = model_classes[config["peft_name"]](
        backbone=backbone,
        n_classes=datasets[config["dataset_name"]].N_CLASSES,
        **config["peft_config"],
    )
    state_dict = torch.load(
        Path(args.load_path) / "model.pt", map_location="cpu", weights_only=True
    )
    expected = {key for key in model.state_dict() if not key.startswith("backbone.")}
    if set(state_dict) != expected:
        raise ValueError("Checkpoint does not match the PEFT model")

    model.load_state_dict(state_dict, strict=False)
    model.requires_grad_(False)
    model.to(args.device).eval()
    return backbone, model


def _build_compressor(compressor_cls, backbone, model, dataloader, config):
    available = {"backbone": backbone, "model": model, "dataloader": dataloader}
    parameters = inspect.signature(compressor_cls).parameters
    kwargs = {name: value for name, value in available.items() if name in parameters}
    return compressor_cls(**kwargs, **config["init"])


def _save_json(obj, path):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        save_config(config=obj, path=tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _evaluate(
    args,
    config,
    backbone,
    model,
    loader,
    ratio,
    output_dir,
    original_params,
    n_calibration_samples,
):
    print(f"\n===== Retained ratio {ratio:g} =====", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "results.json"
    if args.override:
        result_path.unlink(missing_ok=True)

    metadata = {
        key: value
        for key, value in vars(args).items()
        if key not in {"override", "ratios"}
    }
    metadata.update(
        {
            key: config[key]
            for key in (
                "dataset_name",
                "backbone_name",
                "peft_name",
                "peft_config",
                "run_seed",
            )
        }
    )
    metadata.update(
        ratio=ratio,
        img_size=config["dataset"]["img_size"],
        split_seed=config["dataset"]["split_seed"],
        partition=config["dataset"].get("partition"),
        calibration_split="val",
        evaluation_split="test",
    )
    _save_json(metadata, output_dir / "config.json")

    model.eval()
    trainer = SupervisedTrainer(model=model, save_dir=output_dir)
    tmp_name = f".test_acc_eval.{os.getpid()}.tmp.json"
    try:
        evaluation = trainer.evaluate_acc(
            loader=loader, topk=(1,), save_name=tmp_name, device=args.device
        )
        if evaluation["n_samples"] != len(loader.sampler):
            raise RuntimeError("Unexpected evaluation sample count")

        backbone_params = sum(p.numel() for p in backbone.parameters())
        _save_json(
            {
                **evaluation,
                "dataset_name": config["dataset_name"],
                "n_calibration_samples": n_calibration_samples,
                "original_backbone_params": original_params,
                "backbone_params": backbone_params,
                "actual_compression": 1 - backbone_params / original_params,
            },
            result_path,
        )
    finally:
        (output_dir / tmp_name).unlink(missing_ok=True)


def main():
    args = parse_args_json(_build_parser())
    args.load_path = str(Path(args.load_path).expanduser().resolve())
    ratios = args.ratios if isinstance(args.ratios, list) else [args.ratios]
    args.ratios = sorted(set(map(float, ratios)), reverse=True)
    if not args.ratios or not all(0 < ratio <= 1 for ratio in args.ratios):
        raise ValueError("Ratios must be in (0, 1]")
    set_seed(args.seed)

    with (Path(args.load_path) / "config.json").open(encoding="utf-8") as f:
        config = json.load(f)

    pending = {}
    for ratio in args.ratios:
        output_dir = (
            Path(args.load_path)
            / "compression_eval"
            / str(ratio)
            / args.compression_method
            / args.experiment_id
        )
        if args.override or not (output_dir / "results.json").is_file():
            pending[ratio] = output_dir

    if not pending:
        print("Experiment already done. Skipping.")
        return

    compressor_cls = backbone_compressors[config["backbone_name"]][
        args.compression_method
    ]
    needs_compression = any(ratio < 1 for ratio in pending)
    parameter = inspect.signature(compressor_cls).parameters.get("dataloader")
    calibrate = needs_compression and (
        parameter is not None and parameter.default is inspect.Parameter.empty
    )
    calibration_loader, test_loader = _build_dataloaders(args, config, calibrate)
    n_calibration = (
        len(calibration_loader.sampler) if calibration_loader is not None else None
    )

    backbone, model = _build_model(args, config)
    original_params = sum(p.numel() for p in backbone.parameters())
    compressor = None

    for ratio, output_dir in pending.items():
        if ratio < 1:
            if compressor is None:
                compressor = _build_compressor(
                    compressor_cls,
                    backbone,
                    model,
                    calibration_loader,
                    args.compression_config,
                )
                compressor.estimate_importance(
                    verbose=True, **args.compression_config["importance"]
                )
            compressor(ratio, verbose=True, **args.compression_config["compression"])

        _evaluate(
            args,
            config,
            backbone,
            model,
            test_loader,
            ratio,
            output_dir,
            original_params,
            n_calibration if ratio < 1 else None,
        )


if __name__ == "__main__":
    main()

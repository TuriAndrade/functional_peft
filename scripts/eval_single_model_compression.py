"""Evaluate one PEFT checkpoint under multiple backbone compression ratios."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import inspect
import json
import os
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import torch

from src.datasets import datasets
from src.models import backbone_compressors, models
from src.trainers import SupervisedTrainer
from src.utils import parse_args_json, save_config, seed_worker, set_seed


def _build_parser():
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)

    for name in ("experiment-id", "compression-method", "device", "load-path"):
        parser.add_argument(f"--{name}")

    for name in ("compression-config", "ratios", "n-test-samples"):
        parser.add_argument(f"--{name}", type=json.loads)

    for name in ("n-calibration-samples", "gpu-batch-size", "num-workers", "seed"):
        parser.add_argument(f"--{name}", type=int)

    parser.add_argument("--override", action=argparse.BooleanOptionalAction)
    return parser


def _read_json(path):
    return json.loads(path.read_text())


def _atomic_save(path, writer):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_json(obj, path):
    _atomic_save(path, lambda tmp: save_config(config=obj, path=tmp))


def _build_dataloaders(args, config, calibrate, evaluate):
    cfg = config["dataset"]
    kwargs = {"img_size": cfg["img_size"], "seed": cfg["split_seed"]}

    if "partition" in cfg:
        kwargs["partition"] = cfg["partition"]

    dataset = datasets[config["dataset_name"]](**kwargs)

    if dataset.class_to_idx != cfg["class_to_idx"]:
        raise ValueError("Class mapping differs from checkpoint")

    counts = dataset.get_split_counts()

    def build(split, n_samples):
        return dataset.get_dataloader(
            split=split,
            n_samples=None if n_samples is None else min(n_samples, counts[split]),
            batch_size=args.gpu_batch_size,
            num_workers=args.num_workers,
            worker_init_fn=seed_worker,
            seed=args.seed,
            shuffle=False,
            transform_mode="deterministic",
            pin_memory=torch.device(args.device).type == "cuda",
            persistent_workers=False,
        )

    return (
        build("val", args.n_calibration_samples) if calibrate else None,
        build("test", args.n_test_samples) if evaluate else None,
    )


def _build_model(args, config):
    classes = models[config["backbone_name"]]
    backbone = classes["backbone"](img_size=config["dataset"]["img_size"])
    backbone.freeze()

    model = classes[config["peft_name"]](
        backbone=backbone,
        n_classes=datasets[config["dataset_name"]].N_CLASSES,
        **config["peft_config"],
    )

    state = torch.load(
        Path(args.load_path) / "model.pt",
        map_location="cpu",
        weights_only=True,
    )

    expected = {key for key in model.state_dict() if not key.startswith("backbone.")}
    if set(state) != expected:
        raise ValueError("Checkpoint does not match the PEFT model")

    model.load_state_dict(state, strict=False)
    model.requires_grad_(False).to(args.device).eval()
    return backbone, model


def _build_compressor(cls, backbone, model, loader, config):
    available = {
        "backbone": backbone,
        "model": model,
        "dataloader": loader,
    }
    kwargs = {
        k: v for k, v in available.items() if k in inspect.signature(cls).parameters
    }
    return cls(**kwargs, **config["init"])


def _load_or_compute_importance(args, cls, backbone, model, loader, path):
    if path.is_file():
        print(f"Loading cached importance: {path}", flush=True)
        return torch.load(
            path,
            map_location=lambda storage, location: (
                storage
                if location == "cpu"
                else storage.to(device=torch.device(args.device))
            ),
            weights_only=True,
        )

    compressor = _build_compressor(
        cls, backbone, model, loader, args.compression_config
    )
    importance = compressor.estimate_importance(
        verbose=True, **args.compression_config["importance"]
    )

    if importance is None:
        raise RuntimeError("Expected an importance estimate")

    _atomic_save(path, lambda tmp: torch.save(importance, tmp))
    return importance


def _evaluate(
    args, backbone, model, loader, output_dir, original_params, n_calibration
):
    trainer = SupervisedTrainer(model=model.eval(), save_dir=output_dir)
    tmp_name = f".test_acc_eval.{uuid4().hex}.tmp.json"

    try:
        evaluation = trainer.evaluate_acc(
            loader=loader, topk=(1,), save_name=tmp_name, device=args.device
        )
    finally:
        (output_dir / tmp_name).unlink(missing_ok=True)

    if evaluation["n_samples"] != len(loader.sampler):
        raise RuntimeError("Unexpected evaluation sample count")

    backbone_params = sum(p.numel() for p in backbone.parameters())
    retention = backbone_params / original_params

    return {
        **evaluation,
        "n_calibration_samples": n_calibration,
        "original_backbone_params": original_params,
        "backbone_params": backbone_params,
        "actual_retention_ratio": retention,
        "actual_compression": 1 - retention,
    }


def main():
    args = parse_args_json(_build_parser())
    args.load_path = str(Path(args.load_path).expanduser().resolve())
    args.override = getattr(args, "override", False)

    ratios = args.ratios if isinstance(args.ratios, list) else [args.ratios]
    ratios = sorted(set(map(float, ratios)), reverse=True)

    if not ratios or not all(0 < r <= 1 for r in ratios):
        raise ValueError("Ratios must be in (0, 1]")

    config = _read_json(Path(args.load_path) / "config.json")
    cls = backbone_compressors[config["backbone_name"]][args.compression_method]
    requires_importance = cls.requires_importance

    output_dir = (
        Path(os.environ.get("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()
        / "single_compression_eval"
        / config["backbone_name"]
        / args.experiment_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "config.json"
    results_path = output_dir / "results.json"
    importance_path = output_dir / "importance.pt"

    metadata = {
        k: v for k, v in vars(args).items() if k not in {"override", "ratios", "device"}
    }
    metadata.update(
        **{
            k: config[k]
            for k in (
                "dataset_name",
                "backbone_name",
                "peft_name",
                "peft_config",
                "run_seed",
            )
        },
        backbone_config=config.get("backbone_config"),
        dataset=config["dataset"],
        calibration_split="val",
        evaluation_split="test",
        requires_importance=requires_importance,
        importance_path="importance.pt" if requires_importance else None,
    )

    if config_path.is_file():
        if _read_json(config_path) != metadata:
            raise ValueError(
                "Experiment ID already used with a different configuration"
            )
    else:
        _save_json(metadata, config_path)

    results = _read_json(results_path) if results_path.is_file() else {}
    pending = [r for r in ratios if args.override or str(r) not in results]

    missing_importance = (
        requires_importance
        and any(r < 1 for r in ratios)
        and not importance_path.is_file()
    )

    if not pending and not missing_importance:
        print("Experiment already done. Skipping.")
        return

    calibrate = requires_importance and (
        missing_importance or any(r < 1 for r in pending)
    )

    set_seed(args.seed)
    calibration_loader, test_loader = _build_dataloaders(
        args, config, calibrate, bool(pending)
    )

    backbone, model = _build_model(args, config)
    original_params = sum(p.numel() for p in backbone.parameters())
    n_calibration = len(calibration_loader.sampler) if calibrate else None

    importance = None
    if calibrate:
        set_seed(args.seed)
        importance = _load_or_compute_importance(
            args, cls, backbone, model, calibration_loader, importance_path
        )

    for ratio in pending:
        print(f"\n===== Retained ratio {ratio:g} =====", flush=True)
        set_seed(args.seed)

        trial_backbone, trial_model = backbone, model

        if ratio < 1:
            trial_backbone, trial_model = deepcopy((backbone, model))

            compressor = _build_compressor(
                cls,
                trial_backbone,
                trial_model,
                calibration_loader,
                args.compression_config,
            )
            compressor(
                ratio,
                importance=importance,
                verbose=True,
                **args.compression_config["compression"],
            )
            del compressor

        results[str(ratio)] = _evaluate(
            args,
            trial_backbone,
            trial_model,
            test_loader,
            output_dir,
            original_params,
            n_calibration if ratio < 1 else None,
        )

        _save_json(results, results_path)
        del trial_backbone, trial_model


if __name__ == "__main__":
    main()

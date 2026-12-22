"""Evaluate target PEFT checkpoints using one source task's cached importance."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import json
import os
import torch
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
from inspect import signature
from src.datasets import datasets
from src.models import backbone_compressors, models
from src.utils import parse_args_json, save_config, seed_worker, set_seed
from src.trainers import SupervisedTrainer


def _save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        save_config(config=obj, path=tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _build_models(args, configs):
    classes = models[configs[0]["backbone_name"]]
    backbone = classes["backbone"](img_size=configs[0]["dataset"]["img_size"])
    backbone.freeze()

    peft_models = []

    for model_path, config in zip(args.model_paths, configs):
        model = classes[config["peft_name"]](
            backbone=backbone,
            n_classes=datasets[config["dataset_name"]].N_CLASSES,
            **config["peft_config"],
        )

        state = torch.load(
            Path(model_path) / "model.pt",
            map_location="cpu",
            weights_only=True,
        )

        expected = {
            key for key in model.state_dict() if not key.startswith("backbone.")
        }
        if set(state) != expected:
            raise ValueError(f"Checkpoint does not match PEFT model: {model_path}")

        model.load_state_dict(state, strict=False)
        model.requires_grad_(False).to(args.device).eval()

        if model.backbone is not backbone:
            raise ValueError(f"Model does not share backbone: {model_path}")

        peft_models.append(model)

    return backbone, peft_models


def _build_compressor(compressor_cls, backbone, model, dataloader, config):
    available = {
        "backbone": backbone,
        "model": model,
        "dataloader": dataloader,
    }
    kwargs = {
        name: available[name]
        for name in signature(compressor_cls).parameters
        if name in available
    }
    return compressor_cls(**kwargs, **config["init"])


def _load_importance(path, device):
    print(f"Loading cached importance: {path}", flush=True)
    return torch.load(
        path,
        map_location=lambda storage, location: (
            storage if location == "cpu" else storage.to(device=torch.device(device))
        ),
        weights_only=True,
    )


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_args():
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument("--experiment-id")
    parser.add_argument("--model-paths", type=json.loads)
    parser.add_argument("--ratios", type=json.loads)
    parser.add_argument("--n-test-samples", type=json.loads)
    parser.add_argument("--gpu-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--override", action=argparse.BooleanOptionalAction, default=False
    )
    args = parse_args_json(parser)
    if (
        not getattr(args, "experiment_id", None)
        or not isinstance(getattr(args, "model_paths", None), list)
        or not args.model_paths
    ):
        parser.error(
            "Provide --experiment-id and a nonempty JSON list of --model-paths"
        )
    args.model_paths = list(
        dict.fromkeys(str(Path(p).expanduser().resolve()) for p in args.model_paths)
    )
    return args


def _test_loader(args, config):
    cfg = config["dataset"]
    kwargs = {"partition": cfg["partition"]} if "partition" in cfg else {}
    dataset = datasets[config["dataset_name"]](
        img_size=cfg["img_size"], seed=cfg["split_seed"], **kwargs
    )
    if dataset.class_to_idx != cfg["class_to_idx"]:
        raise ValueError(f"Class mapping mismatch: {config['dataset_name']}")

    n = args.n_test_samples
    return dataset.get_dataloader(
        split="test",
        n_samples=None if n is None else min(n, dataset.get_split_counts()["test"]),
        batch_size=args.gpu_batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        worker_init_fn=seed_worker,
        shuffle=False,
        transform_mode="deterministic",
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=False,
    )


def _evaluate(model, loader, output, device):
    trainer = SupervisedTrainer(model=model.eval(), save_dir=output)
    tmp = f".eval-{uuid4().hex}.json"
    try:
        metrics = trainer.evaluate_acc(
            loader=loader, topk=(1,), save_name=tmp, device=device
        )
    finally:
        (output / tmp).unlink(missing_ok=True)
    if metrics["n_samples"] != len(loader.sampler):
        raise RuntimeError("Unexpected test sample count")
    return metrics


def main():
    args = _parse_args()
    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()
    sources = [
        p
        for p in (root / "single_compression_eval").glob("*/*")
        if p.name == args.experiment_id and p.is_dir()
    ]
    if len(sources) != 1:
        raise ValueError(f"Expected one source experiment, found {len(sources)}")
    source = sources[0]
    cfg = _read(source / "config.json")
    name = cfg["backbone_name"]
    cls = backbone_compressors[name][cfg["compression_method"]]
    if not cls.requires_importance:
        raise ValueError(
            "Cross compression requires a task-dependent importance estimate"
        )

    args.seed = cfg["seed"]
    for key in ("gpu_batch_size", "num_workers", "n_test_samples"):
        if not hasattr(args, key):
            setattr(args, key, cfg[key])

    ratios = getattr(args, "ratios", None)
    if ratios is None:
        ratios = cfg.get("ratios")
    if ratios is None:
        ratios = list(_read(source / "results.json"))
    ratios = sorted(
        {float(r) for r in (ratios if isinstance(ratios, list) else [ratios])},
        reverse=True,
    )
    if not ratios or not all(0 < r <= 1 for r in ratios):
        raise ValueError("Ratios must be in (0, 1]")

    output = root / "cross_compression_eval" / name / args.experiment_id
    output.mkdir(parents=True, exist_ok=True)
    config_path, result_path = output / "config.json", output / "results.json"
    old = _read(config_path) if config_path.exists() else {}
    results = _read(result_path) if result_path.exists() else {}
    if old and old["n_test_samples"] != args.n_test_samples:
        results = {}
        _save_json(results, result_path)

    records = {m["model_path"]: m for m in old.get("models", [])}
    configs = []
    for path in args.model_paths:
        target = _read(Path(path) / "config.json")
        if (
            target["backbone_name"] != name
            or target.get("backbone_config") != cfg.get("backbone_config")
            or target["dataset"]["img_size"] != cfg["dataset"]["img_size"]
        ):
            raise ValueError(f"Incompatible backbone: {path}")
        configs.append(target)
        if path not in records:
            records[path] = dict(
                model_index=len(records),
                model_path=path,
                **{
                    k: target[k]
                    for k in ("dataset_name", "peft_name", "run_seed", "peft_config")
                },
            )

    importance_path = source / (cfg.get("importance_path") or "importance.pt")
    _save_json(
        {
            **cfg,
            "source_dataset_name": cfg["dataset_name"],
            "source_load_path": cfg["load_path"],
            "importance_path": str(importance_path),
            "models": list(records.values()),
            "n_test_samples": args.n_test_samples,
            "gpu_batch_size": args.gpu_batch_size,
            "num_workers": args.num_workers,
        },
        config_path,
    )

    pending = {}
    for ratio in ratios:
        done = {m["model_path"] for m in results.get(str(ratio), {}).get("models", [])}
        todo = [
            i for i, p in enumerate(args.model_paths) if args.override or p not in done
        ]
        if todo:
            pending[ratio] = todo
    if not pending:
        print("Experiment already done. Skipping.")
        return

    set_seed(args.seed)
    backbone, models = _build_models(args, configs)
    loaders = {
        i: _test_loader(args, configs[i]) for i in set().union(*pending.values())
    }
    original = sum(p.numel() for p in backbone.parameters())
    compression = cfg["compression_config"]
    importance = None

    for ratio, indices in pending.items():
        set_seed(args.seed)
        trial, adapters = backbone, models
        if ratio < 1:
            if importance is None:
                importance = _load_importance(importance_path, args.device)
            trial, adapters = deepcopy((backbone, models))
            compressor = _build_compressor(cls, trial, None, None, compression)
            compressor(
                ratio, importance=importance, verbose=True, **compression["compression"]
            )
            del compressor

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
        scores = {m["model_path"]: m for m in entry["models"]}
        for i in indices:
            path = args.model_paths[i]
            print(f"Retention {ratio:g} | {path}", flush=True)
            metrics = _evaluate(adapters[i], loaders[i], output, args.device)
            scores[path] = {**records[path], **metrics}
            entry["models"] = sorted(scores.values(), key=lambda m: m["model_index"])
            _save_json(results, result_path)
        del trial, adapters


if __name__ == "__main__":
    main()

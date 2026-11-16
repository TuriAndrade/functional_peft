from dotenv import load_dotenv

load_dotenv()

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from src.datasets import datasets
from src.models import models, backbone_compressors
from src.trainers import SupervisedTrainer
from src.utils import save_config, set_seed, seed_worker, parse_args_json


def _parse_paths(value):
    return json.loads(value) if value.startswith("[") else value


def _build_parser():
    # ----- Parser -----
    parser = argparse.ArgumentParser(
        description="Joint PEFT backbone compression and evaluation.",
        argument_default=argparse.SUPPRESS,
    )

    # ----- Compression -----
    parser.add_argument(
        "--compression-method",
        type=str,
        choices=["svd", "asvd", "fwsvd"],
        help="Backbone compression method.",
    )
    parser.add_argument(
        "--compression-config",
        type=json.loads,
        help="Compressor constructor configuration as a JSON dictionary.",
    )
    parser.add_argument(
        "--ratios",
        type=json.loads,
        help="Retained parameter ratio or list of ratios in (0, 1].",
    )

    # ----- Evaluation -----
    parser.add_argument(
        "--n-calibration-samples",
        type=json.loads,
        help="Number of validation samples per checkpoint.",
    )
    parser.add_argument(
        "--n-test-samples",
        type=json.loads,
        help="Number of test samples per checkpoint; null uses the entire split.",
    )
    parser.add_argument("--gpu-batch-size", type=int, help="Batch size.")
    parser.add_argument("--num-workers", type=int, help="Workers per DataLoader.")
    parser.add_argument("--seed", type=int, help="Calibration and test sampling seed.")
    parser.add_argument("--device", type=str, help="Compute device.")

    # ----- IO -----
    parser.add_argument(
        "--load-path",
        type=_parse_paths,
        help="Checkpoint directory or JSON list of checkpoint directories.",
    )
    parser.add_argument(
        "--override",
        action=argparse.BooleanOptionalAction,
        help="Repeat completed evaluations.",
    )
    return parser


def _parse_args():
    parser = _build_parser()
    return parse_args_json(parser)


def _validate_args(args):
    required = {
        "load_path",
        "compression_method",
        "compression_config",
        "ratios",
        "n_calibration_samples",
        "n_test_samples",
        "gpu_batch_size",
        "num_workers",
        "seed",
        "device",
        "override",
    }
    missing = required - vars(args).keys()
    unknown = vars(args).keys() - required
    if missing or unknown:
        raise ValueError(
            f"Missing arguments: {sorted(missing)}; unknown: {sorted(unknown)}"
        )

    for name in ("load_path", "ratios", "n_calibration_samples", "n_test_samples"):
        value = getattr(args, name)
        if not isinstance(value, list):
            setattr(args, name, [value])

    if not args.load_path or any(
        not isinstance(path, str) or not path.strip() for path in args.load_path
    ):
        raise ValueError("load_path must contain nonempty checkpoint paths.")
    args.load_path = [str(Path(path).expanduser().resolve()) for path in args.load_path]
    if len(set(args.load_path)) != len(args.load_path):
        raise ValueError("Duplicate checkpoint paths.")
    if not (
        len(args.load_path)
        == len(args.n_calibration_samples)
        == len(args.n_test_samples)
    ):
        raise ValueError("Provide one calibration and test sample count per load_path.")

    if any(type(n) is not int or n <= 0 for n in args.n_calibration_samples):
        raise ValueError("Calibration sample counts must be positive integers.")
    if any(
        n is not None and (type(n) is not int or n <= 0) for n in args.n_test_samples
    ):
        raise ValueError("Test sample counts must be positive integers or null.")
    if not args.ratios or any(
        type(r) not in (int, float) or not math.isfinite(r) or not 0 < r <= 1
        for r in args.ratios
    ):
        raise ValueError("ratios must contain finite numbers in (0, 1].")
    args.ratios = [float(r) for r in args.ratios]
    if len(set(args.ratios)) != len(args.ratios):
        raise ValueError("Duplicate compression ratios.")
    if args.compression_method not in {"svd", "asvd", "fwsvd"}:
        raise ValueError("Unknown compression method.")
    if not isinstance(args.compression_config, dict):
        raise ValueError("compression_config must be a dictionary.")
    if args.compression_method == "svd" and args.compression_config:
        raise ValueError("SVD does not take compression configuration.")
    for name in ("gpu_batch_size", "num_workers", "seed"):
        value = getattr(args, name)
        if type(value) is not int or value < (1 if name == "gpu_batch_size" else 0):
            raise ValueError(f"Invalid {name}: {value!r}")
    if args.seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32.")
    if not isinstance(args.device, str) or not args.device:
        raise ValueError("device must be a nonempty string.")
    torch.device(args.device)
    if type(args.override) is not bool:
        raise ValueError("override must be a boolean.")


def _load_configs(args):
    configs = {}
    for path in args.load_path:
        with open(Path(path) / "config.json", encoding="utf-8") as f:
            config = json.load(f)
        if not (Path(path) / "model.pt").is_file():
            raise FileNotFoundError(Path(path) / "model.pt")

        name = config["dataset_name"]
        backbone_name = config["backbone_name"]
        if name not in datasets or backbone_name not in models:
            raise ValueError(f"Unknown dataset or backbone in {path}")
        if name in configs:
            raise ValueError(f"Multiple checkpoints for dataset {name!r}.")
        if (
            config["peft_name"] not in models[backbone_name]
            or config["peft_name"] == "backbone"
        ):
            raise ValueError(f"Unknown PEFT method in {path}")
        if not isinstance(config["peft_config"], dict):
            raise ValueError(f"Invalid PEFT configuration in {path}")
        configs[name] = config

    backbone_names = {c["backbone_name"] for c in configs.values()}
    img_sizes = {c["dataset"]["img_size"] for c in configs.values()}
    if len(backbone_names) != 1 or len(img_sizes) != 1:
        raise ValueError("All checkpoints must use the same backbone and image size.")
    return configs, backbone_names.pop(), img_sizes.pop()


def _save_json(obj, path):
    # Atomic replacement keeps completed evaluations intact if a job fails.
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        save_config(config=obj, path=tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _prepare_outputs(args, configs, backbone_name):
    # Identify the full joint experiment, not only the local checkpoint.
    metadata = {key: value for key, value in vars(args).items() if key != "override"}
    metadata["backbone_name"] = backbone_name
    metadata["dataset_names"] = list(configs)
    metadata["calibration_split"] = "val"
    metadata["evaluation_split"] = "test"
    metadata["checkpoints"] = {
        name: {
            "peft_name": config["peft_name"],
            "peft_config": config["peft_config"],
            "run_seed": config["run_seed"],
            "img_size": config["dataset"]["img_size"],
            "split_seed": config["dataset"]["split_seed"],
            "partition": config["dataset"].get("partition"),
            "checkpoint_mtime_ns": (Path(path) / "model.pt").stat().st_mtime_ns,
            "checkpoint_size": (Path(path) / "model.pt").stat().st_size,
        }
        for (name, config), path in zip(configs.items(), args.load_path)
    }
    # Device and loader workers are execution settings, not experiment identity.
    identity = {k: v for k, v in metadata.items() if k not in {"device", "num_workers"}}
    experiment_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:16]
    metadata["experiment_id"] = experiment_id

    output_dirs, results = {}, {}
    for name, path in zip(configs, args.load_path):
        output_dir = Path(path) / "compression_eval" / args.compression_method
        if args.compression_method != "svd":
            # The constructor defaults to avg when the mode is omitted.
            mode = args.compression_config.get("aggregation_mode", "avg")
            if (
                not isinstance(mode, str)
                or not mode
                or Path(mode).name != mode
                or mode in {".", ".."}
            ):
                raise ValueError("Invalid aggregation mode.")
            output_dir /= mode
        output_dir /= experiment_id
        output_dirs[name] = output_dir
        result_path = output_dir / "results.json"
        if result_path.is_file() and not args.override:
            with result_path.open(encoding="utf-8") as f:
                results[name] = json.load(f)
        else:
            results[name] = {"dataset_name": name, "results": {}}
            _save_json(results[name], result_path)
        _save_json({**metadata, "dataset_name": name}, output_dir / "config.json")

    return output_dirs, results


def _build_dataloaders(args, configs, calibrate, pending):
    calibration_loaders, test_loaders = {}, {}
    for i, (name, config) in enumerate(configs.items()):
        if not calibrate and name not in pending:
            continue
        # Reuse the dataset's original partition, but resolve its root via DATA_DIR.
        dataset_config = config["dataset"]
        dataset_kwargs = {
            "img_size": dataset_config["img_size"],
            "seed": dataset_config["split_seed"],
        }
        if "partition" in dataset_config:
            dataset_kwargs["partition"] = dataset_config["partition"]
        dataset = datasets[name](**dataset_kwargs)
        if dataset.class_to_idx != dataset_config["class_to_idx"]:
            raise ValueError(f"Class mapping differs from checkpoint for {name}.")

        loader_kwargs = {
            "batch_size": args.gpu_batch_size,
            "num_workers": args.num_workers,
            "worker_init_fn": seed_worker,
            "seed": args.seed,
            "shuffle": False,
            "transform_mode": "deterministic",
            "pin_memory": torch.device(args.device).type == "cuda",
        }
        if calibrate:
            calibration_loaders[name] = {
                "all": dataset.get_dataloader(
                    split="val",
                    n_samples=args.n_calibration_samples[i],
                    persistent_workers=False,
                    **loader_kwargs,
                )
            }
        if name in pending:
            test_loaders[name] = dataset.get_dataloader(
                split="test",
                n_samples=args.n_test_samples[i],
                **loader_kwargs,
            )
    return calibration_loaders, test_loaders


def _build_models(args, configs, backbone_name, img_size):
    backbone = models[backbone_name]["backbone"](img_size=img_size)
    backbone.freeze()
    backbone.eval()

    peft_models = {}
    for (name, config), path in zip(configs.items(), args.load_path):
        model = models[backbone_name][config["peft_name"]](
            backbone=backbone,
            n_classes=datasets[name].N_CLASSES,
            **config["peft_config"],
        )
        # PEFT checkpoints omit the shared backbone by design.
        state_dict = torch.load(
            Path(path) / "model.pt", map_location="cpu", weights_only=True
        )
        expected = {
            key for key in model.state_dict() if not key.startswith("backbone.")
        }
        if set(state_dict) != expected:
            raise ValueError(
                f"Invalid checkpoint {path}: missing={sorted(expected - set(state_dict))}, "
                f"unexpected={sorted(set(state_dict) - expected)}"
            )
        model.load_state_dict(state_dict, strict=False)
        model.requires_grad_(False)
        model.eval()
        peft_models[name] = model

    for model in peft_models.values():
        model.to(args.device)
    return backbone, peft_models


def _run_experiment(args):
    # ----- Setup and checkpoint metadata -----
    set_seed(args.seed)
    configs, backbone_name, img_size = _load_configs(args)
    output_dirs, results = _prepare_outputs(args, configs, backbone_name)
    pending = {
        name
        for name, result in results.items()
        if any(str(ratio) not in result["results"] for ratio in args.ratios)
    }
    if not pending:
        print("Experiment already done. Skipping.")
        return

    needs_compression = any(
        ratio < 1 and any(str(ratio) not in r["results"] for r in results.values())
        for ratio in args.ratios
    )
    calibrate = needs_compression and args.compression_method != "svd"

    # ----- Dataloaders -----
    calibration_loaders, test_loaders = _build_dataloaders(
        args, configs, calibrate, pending
    )

    # ----- Backbone and PEFT models -----
    backbone, peft_models = _build_models(args, configs, backbone_name, img_size)
    original_params = sum(p.numel() for p in backbone.parameters())

    # ----- Compressor -----
    compressor_cls = backbone_compressors[backbone_name][args.compression_method]
    compressor = None
    if needs_compression:
        compressor = (
            compressor_cls(backbone=backbone)
            if args.compression_method == "svd"
            else compressor_cls(
                backbone=backbone,
                models=peft_models,
                dataloaders=calibration_loaders,
                **args.compression_config,
            )
        )

    # ----- Trainers -----
    trainers = {
        name: SupervisedTrainer(model=peft_models[name], save_dir=output_dirs[name])
        for name in pending
    }

    # ----- Compression and evaluation -----
    for ratio in args.ratios:
        ratio_key = str(ratio)
        remaining = [
            name for name in configs if ratio_key not in results[name]["results"]
        ]
        if not remaining:
            continue

        print(f"\n===== Retained ratio {ratio:g} =====", flush=True)
        if compressor is not None:
            compressor(ratio, verbose=True)
        backbone.eval()
        backbone_params = sum(p.numel() for p in backbone.parameters())

        for name in remaining:
            print(f"\n----- Evaluating {name} -----", flush=True)
            trainer = trainers[name]
            # The trainer writes its own JSON; publish the combined results atomically.
            tmp_name = f".test_acc_eval.{os.getpid()}.tmp.json"
            tmp_path = output_dirs[name] / tmp_name
            try:
                evaluation = trainer.evaluate_acc(
                    loader=test_loaders[name],
                    topk=(1,),
                    save_name=tmp_name,
                    device=args.device,
                )
                if evaluation["n_samples"] != len(test_loaders[name].dataset):
                    raise RuntimeError(
                        f"Unexpected evaluation sample count for {name}."
                    )
                results[name]["original_backbone_params"] = original_params
                results[name]["results"][ratio_key] = {
                    **evaluation,
                    "backbone_params": backbone_params,
                    "actual_compression": 1 - backbone_params / original_params,
                }
                _save_json(results[name], output_dirs[name] / "results.json")
            finally:
                tmp_path.unlink(missing_ok=True)

    # ----- Cleanup -----
    del trainers, peft_models, backbone, compressor
    del calibration_loaders, test_loaders
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = _parse_args()
    _validate_args(args)
    _run_experiment(args)


if __name__ == "__main__":
    main()

"""Relate full task importance distances to pairwise compression degradation."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import hashlib
import json
import os
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch

from scripts.eval_joint_model_compression import _build_models
from scripts.eval_single_model_compression import _build_compressor, _build_dataloaders
from src.experiments.eval_single_model_compression import _get_load_path
from src.models import backbone_compressors
from src.models.utils import AggregationContext, PowerAggregator, clone_importance
from src.trainers import SupervisedTrainer
from src.utils import parse_args_json, set_seed


KEYS = [
    "compression_method",
    "peft_name",
    "eval_seed",
    "dataset_a",
    "dataset_b",
    "ratio",
]


def _build_parser():
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument("--backbone-name")
    for name in (
        "dataset-names",
        "peft-names",
        "compression-methods",
        "compression-configs",
        "eval-seeds",
        "ratios",
        "n-test-samples",
    ):
        parser.add_argument(f"--{name}", type=json.loads)
    for name in ("n-calibration-samples", "gpu-batch-size", "num-workers", "seed"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--device")
    parser.add_argument("--override", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--normalize", action=argparse.BooleanOptionalAction, default=False
    )
    return parser


def _load_tasks(args, root, peft, eval_seed):
    paths = [
        Path(_get_load_path(root, args.backbone_name, name, peft, eval_seed))
        for name in args.dataset_names
    ]
    configs = [json.loads((path / "config.json").read_text()) for path in paths]
    reference = configs[0]
    if any(
        (c["dataset"]["img_size"], c.get("backbone_config"))
        != (reference["dataset"]["img_size"], reference.get("backbone_config"))
        for c in configs
    ):
        raise ValueError("All tasks must use compatible backbone configurations")
    set_seed(args.seed)
    backbone, models = _build_models(
        argparse.Namespace(model_paths=paths, device=args.device), configs
    )
    loaders = [_build_dataloaders(args, c, calibrate=True) for c in configs]
    calibration, test = map(list, zip(*loaders))
    return backbone, models, calibration, test


@torch.no_grad()
def _distance_matrix(importances, normalize=False):
    """Full Frobenius or cosine distances without materializing Kronecker products."""
    n = len(importances)
    gram = torch.zeros((n, n), dtype=torch.float64)
    if any(importance.keys() != importances[0].keys() for importance in importances):
        raise ValueError("Importance layer keys must match")
    for name, factors in importances[0].items():
        if not factors:
            raise ValueError(f"No importance factors for {name}")
        if any(
            [v.shape for v in importance[name]] != [v.shape for v in factors]
            for importance in importances
        ):
            raise ValueError(f"Incompatible importance factors for {name}")
        layer_gram = torch.ones_like(gram)
        for k in range(len(factors)):
            flat = torch.stack(
                [importance[name][k].reshape(-1) for importance in importances]
            ).to(device="cpu", dtype=torch.float64)
            layer_gram *= flat @ flat.T
        gram += layer_gram

    if not torch.isfinite(gram).all():
        raise ValueError("Nonfinite importance Gram matrix")
    norms_sq = gram.diag()
    if normalize:
        norms = norms_sq.sqrt()
        if (norms == 0).any():
            raise ValueError("Cosine distance is undefined for zero importance")
        distances = 1 - (gram / (norms[:, None] * norms[None, :])).clamp(-1, 1)
    else:
        distances = (
            (norms_sq[:, None] + norms_sq[None, :] - 2 * gram).clamp_min(0).sqrt()
        )
    if not torch.isfinite(distances).all():
        raise ValueError("Nonfinite importance distances")
    distances.fill_diagonal_(0)
    return distances.numpy()


def _evaluate(args, model, loader, directory):
    model.eval()
    result = SupervisedTrainer(model=model, save_dir=directory).evaluate_acc(
        loader=loader, topk=(1,), save_name="accuracy.json", device=args.device
    )
    if result["n_samples"] != len(loader.sampler):
        raise RuntimeError("Unexpected evaluation sample count")
    (directory / "accuracy.json").unlink(missing_ok=True)
    return float(result["accuracy"]["top1"])


def _save_csv(records, path):
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(records.values()).to_csv(temporary, index=False)
    os.replace(temporary, path)


def _run_group(
    args, root, method, config, peft, eval_seed, records, csv_path, directory
):
    names = args.dataset_names
    group = (method, peft, eval_seed)
    pairs = list(combinations(range(len(names)), 2))
    if all(
        (*group, names[i], names[j], r) in records
        for i, j in pairs
        for r in args.ratios
    ):
        return

    print(f"\n===== {method} / {peft} / seed {eval_seed} =====", flush=True)
    backbone, models, calibration, test = _load_tasks(args, root, peft, eval_seed)
    cls = backbone_compressors[args.backbone_name][method]
    importances = []
    for i, name in enumerate(names):
        print(f"Estimating importance: {name}", flush=True)
        set_seed(args.seed)
        compressor = _build_compressor(cls, backbone, models[i], calibration[i], config)
        importance = compressor.estimate_importance(
            verbose=True, **config["importance"]
        )
        if not importance:
            raise ValueError(f"No importance estimates for {name}")
        importances.append(clone_importance(importance))
        del compressor, importance
    distances = _distance_matrix(importances, normalize=args.normalize)

    def compress(ratio, importance, verbose=False, task_index=0, indices=None):
        indices = list(range(len(names))) if indices is None else indices
        trial_backbone, trial_models = deepcopy(
            (backbone, [models[i] for i in indices])
        )
        compressor = _build_compressor(
            cls,
            trial_backbone,
            trial_models[indices.index(task_index)],
            calibration[task_index],
            config,
        )
        importance = {
            name: [v.to(args.device, copy=True) for v in factors]
            for name, factors in importance.items()
        }
        compressor(
            ratio, importance=importance, verbose=verbose, **config["compression"]
        )
        return trial_backbone, trial_models

    context = AggregationContext(
        backbone=backbone,
        models=models,
        calibration_loaders=calibration,
        task_model_indices=list(range(len(names))),
        compressor_cls=cls,
        compression_config=config,
        device=args.device,
        compress=compress,
    )

    # Recover individual baselines and pair distances from completed CSV rows.
    single = {}
    for key, row in records.items():
        if key[:3] == group:
            _, _, _, a, b, ratio = key
            i, j = names.index(a), names.index(b)
            single[i, ratio] = row["single_acc_a"]
            single[j, ratio] = row["single_acc_b"]
            distances[i, j] = distances[j, i] = row["importance_distance"]

    def evaluate_compressed(indices, importance, ratio):
        set_seed(args.seed)
        if ratio == 1:
            trial_models = [models[i] for i in indices]
        else:
            _, trial_models = compress(
                ratio, importance, verbose=True, task_index=indices[0], indices=indices
            )
        return [
            _evaluate(args, model, test[i], directory)
            for i, model in zip(indices, trial_models)
        ]

    for i, j in pairs:
        pending = [
            r for r in args.ratios if (*group, names[i], names[j], r) not in records
        ]
        if not pending:
            continue
        print(f"\n===== Pair: {names[i]} / {names[j]} =====", flush=True)
        aggregator = PowerAggregator(
            [importances[i], importances[j]], context, power=1, normalize=args.normalize
        )
        for ratio in pending:
            print(f"Retention: {ratio:g}", flush=True)
            for k in (i, j):
                if (k, ratio) not in single:
                    (single[k, ratio],) = evaluate_compressed(
                        [k], importances[k], ratio
                    )
            a, b = single[i, ratio], single[j, ratio]
            ja, jb = (
                (a, b)
                if ratio == 1
                else evaluate_compressed([i, j], aggregator(ratio), ratio)
            )
            da, db = a - ja, b - jb
            key = (*group, names[i], names[j], ratio)
            records[key] = dict(
                zip(KEYS, key),
                importance_distance=distances[i, j],
                single_acc_a=a,
                single_acc_b=b,
                joint_acc_a=ja,
                joint_acc_b=jb,
                acc_drop_a=da,
                acc_drop_b=db,
                avg_acc_drop=(da + db) / 2,
                max_acc_drop=max(da, db),
            )
            _save_csv(records, csv_path)
        del aggregator


def _heatmap(fig, ax, matrix, names, normalize):
    n = len(names)
    mask = np.eye(n, dtype=bool)
    values = matrix[~mask]
    lo, hi = values.min(), values.max()
    if lo == hi:
        hi = lo + max(abs(lo) * 0.01, 1e-12)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e8eaed")
    im = ax.imshow(np.ma.array(matrix, mask=mask), cmap=cmap, vmin=lo, vmax=hi)
    for i, j in product(range(n), repeat=2):
        v = matrix[i, j]
        rgb = im.cmap(im.norm(v))[:3]
        light = np.dot(rgb, [0.299, 0.587, 0.114])
        ax.text(
            j,
            i,
            f"{v:.4g}",
            ha="center",
            va="center",
            fontsize=9,
            color="black" if i == j or light > 0.55 else "white",
        )
    ax.set_xticks(range(n), names, rotation=40, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_title("Full cosine distance" if normalize else "Full Frobenius distance")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)


def _mds(ax, matrix, names, colors, normalize):
    if normalize:
        matrix = np.sqrt(2 * matrix)
    n = len(names)
    center = np.eye(n) - np.ones((n, n)) / n
    eigenvalues, vectors = np.linalg.eigh(-0.5 * center @ (matrix**2) @ center)
    coords = vectors[:, -1:-3:-1] * np.sqrt(eigenvalues[-1:-3:-1].clip(min=0))
    for (x, y), name in zip(coords, names):
        ax.scatter(x, y, s=65, color=colors[name], label=name)
    limit = 1.2 * np.abs(coords).max() or 1.0
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.set(title="Classical MDS", xlabel="MDS 1", ylabel="MDS 2")
    ax.grid(alpha=0.2)


def _correlation(ax, frame, metric, title):
    ratios, correlations = [], []
    for ratio, rows in frame.groupby("ratio", sort=True):
        if ratio == 1:
            continue
        x, y = rows.importance_distance, rows[metric]
        rho = x.rank().corr(y.rank()) if x.nunique() > 1 and y.nunique() > 1 else np.nan
        ratios.append(ratio)
        correlations.append(rho)
    ax.plot(ratios, correlations, marker="o", linewidth=1.8, color="#2563a6")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
    ax.set(
        title=title,
        xlabel="Retention ratio",
        ylabel="Spearman correlation",
        ylim=(-1.05, 1.05),
    )
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios], rotation=30)
    ax.invert_xaxis()
    ax.grid(alpha=0.2)
    if not np.isfinite(correlations).any():
        ax.text(0.5, 0.55, "Correlation undefined", ha="center", transform=ax.transAxes)


def _generate_pdf(csv_path, pdf_path, names, normalize):
    frame = pd.read_csv(csv_path)
    colors = {name: plt.get_cmap("tab10")(i % 10) for i, name in enumerate(names)}
    with PdfPages(pdf_path) as pdf:
        for (method, peft, seed), rows in frame.groupby(KEYS[:3], sort=False):
            matrix = np.zeros((len(names), len(names)))
            for row in rows.drop_duplicates(["dataset_a", "dataset_b"]).itertuples():
                i, j = names.index(row.dataset_a), names.index(row.dataset_b)
                matrix[i, j] = matrix[j, i] = row.importance_distance
            fig, axes = plt.subplots(
                2,
                2,
                figsize=(14, 10),
                layout="constrained",
                gridspec_kw={"height_ratios": [1.25, 1]},
            )
            fig.suptitle(
                f"{method.upper()} / {peft} / seed {seed} / normalize = {normalize}",
                fontsize=17,
            )
            _heatmap(fig, axes[0, 0], matrix, names, normalize)
            _mds(axes[0, 1], matrix, names, colors, normalize)
            _correlation(axes[1, 0], rows, "avg_acc_drop", "Average accuracy drop")
            _correlation(axes[1, 1], rows, "max_acc_drop", "Maximum accuracy drop")
            pdf.savefig(fig)
            plt.close(fig)


def main():
    args = parse_args_json(_build_parser())
    args.ratios = sorted(set(map(float, args.ratios)), reverse=True)
    if not args.ratios or not all(0 < r <= 1 for r in args.ratios):
        raise ValueError("Ratios must be in (0, 1]")
    if len(args.dataset_names) < 2 or len(set(args.dataset_names)) != len(
        args.dataset_names
    ):
        raise ValueError("Provide at least two distinct datasets")
    if (
        not args.peft_names
        or not args.eval_seeds
        or not args.compression_methods
        or len(args.compression_methods) != len(args.compression_configs)
    ):
        raise ValueError(
            "Provide PEFT methods, seeds and one config per compression method"
        )
    identity = {
        k: v
        for k, v in vars(args).items()
        if k not in {"device", "num_workers", "override"}
    }
    experiment_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()[:16]
    root = (
        Path(os.environ.get("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()
    )
    output = root / "top_1_acc_eval" / args.backbone_name
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / f"importance_analysis_{experiment_id}.csv"
    pdf_path = csv_path.with_suffix(".pdf")
    if args.override:
        csv_path.unlink(missing_ok=True)
    records = {}
    if csv_path.exists():
        for row in pd.read_csv(csv_path, float_precision="round_trip").to_dict(
            "records"
        ):
            records[tuple(row[k] for k in KEYS)] = row
    with TemporaryDirectory(dir=output) as directory:
        for (method, config), peft, seed in product(
            zip(args.compression_methods, args.compression_configs),
            args.peft_names,
            args.eval_seeds,
        ):
            _run_group(
                args,
                root,
                method,
                config,
                peft,
                seed,
                records,
                csv_path,
                Path(directory),
            )
    _generate_pdf(csv_path, pdf_path, args.dataset_names, args.normalize)
    print(f"Saved: {csv_path}\nSaved: {pdf_path}")


if __name__ == "__main__":
    main()

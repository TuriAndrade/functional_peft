"""Analyze task importance geometry using the public compressor interface."""

from dotenv import load_dotenv

load_dotenv()

import argparse
import hashlib
import inspect
import json
import os
import re
from itertools import combinations, product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch

from src.datasets import datasets
from src.experiments.single_compression import _get_load_path
from src.models import backbone_compressors, models
from src.utils import parse_args_json, seed_worker, set_seed


# ======================================================================
# CHECKPOINTS AND IMPORTANCE ESTIMATION
# ======================================================================


def _build_parser():
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument("--backbone-name")
    for name in (
        "dataset-names",
        "peft-names",
        "dataset-splits",
        "compression-methods",
        "compression-configs",
    ):
        parser.add_argument(f"--{name}", type=json.loads)
    for name in (
        "eval-seed",
        "n-calibration-samples",
        "gpu-batch-size",
        "num-workers",
        "seed",
    ):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--device")
    parser.add_argument("--override", action=argparse.BooleanOptionalAction)
    return parser


def _load_tasks(args, experiments_dir):
    tasks = []
    for dataset, peft, splits in zip(
        args.dataset_names, args.peft_names, args.dataset_splits
    ):
        path = Path(
            _get_load_path(
                experiments_dir, args.backbone_name, dataset, peft, args.eval_seed
            )
        )
        config = json.loads((path / "config.json").read_text())
        tasks.append((dataset, peft, splits, path, config))
    reference = tasks[0][-1]
    if any(
        (c["dataset"]["img_size"], c.get("backbone_config"))
        != (reference["dataset"]["img_size"], reference.get("backbone_config"))
        for *_, c in tasks
    ):
        raise ValueError("All tasks must use compatible backbone configurations")
    return tasks


def _estimate_importances(args, tasks, backbone, compressor_cls, compression_config):
    estimates = []
    for dataset_name, peft, splits, path, config in tasks:
        set_seed(args.seed)
        dc = config["dataset"]
        kwargs = {"img_size": dc["img_size"], "seed": dc["split_seed"]}
        if "partition" in dc:
            kwargs["partition"] = dc["partition"]
        dataset = datasets[dataset_name](**kwargs)
        if dataset.class_to_idx != dc["class_to_idx"]:
            raise ValueError(f"Class mapping differs: {path}")
        model = models[args.backbone_name][config["peft_name"]](
            backbone=backbone, n_classes=dataset.N_CLASSES, **config["peft_config"]
        )
        state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
        if set(state) != {
            key for key in model.state_dict() if not key.startswith("backbone.")
        }:
            raise ValueError(f"Checkpoint does not match PEFT model: {path}")
        model.load_state_dict(state, strict=False)
        model.requires_grad_(False).to(args.device).eval()
        total = min(args.n_calibration_samples, dataset.get_split_counts()["val"])
        counts = []
        for rank in range(splits):
            print(f"{dataset_name} / {peft} / split {rank + 1}/{splits}", flush=True)
            loader = dataset.get_dataloader(
                split="val",
                n_samples=total,
                rank=rank,
                world_size=splits,
                batch_size=args.gpu_batch_size,
                num_workers=args.num_workers,
                seed=args.seed,
                worker_init_fn=seed_worker,
                shuffle=False,
                transform_mode="deterministic",
                pin_memory=torch.device(args.device).type == "cuda",
                persistent_workers=False,
            )
            counts.append(len(loader.sampler))
            if not counts[-1]:
                raise ValueError("Empty calibration partition")
            available = {"backbone": backbone, "model": model, "dataloader": loader}
            parameters = inspect.signature(compressor_cls).parameters
            kwargs = {k: v for k, v in available.items() if k in parameters}
            compressor = compressor_cls(**kwargs, **compression_config["init"])
            importance = compressor.estimate_importance(
                verbose=True, **compression_config["importance"]
            )
            if not importance:
                raise ValueError("Compressor returned no importance estimates")
            estimates.append(
                (
                    dataset_name,
                    rank,
                    counts[-1],
                    {
                        name: [
                            v.detach().to(device="cpu", dtype=torch.float32, copy=True)
                            for v in values
                        ]
                        for name, values in importance.items()
                    },
                )
            )
            del compressor, importance, loader
        if sum(counts) != total:
            raise ValueError(
                f"Calibration partitions contain {sum(counts)} samples, expected {total}"
            )
        del model, dataset, state
    return estimates


# ======================================================================
# LAYER-LEVEL MEASUREMENTS
# ======================================================================


def _layer_metadata(name):
    match = re.search(r"(?:^|\.)(?:blocks|layers)\.(\d+)\.(.+)$", name)
    return (int(match[1]), match[2]) if match else (None, name.rsplit(".", 1)[-1])


@torch.no_grad()
def _cosine_matrix(values, device):
    flat = torch.stack([v.reshape(-1).to(device) for v in values])
    norms = flat.norm(dim=1)
    normalized = flat / norms.clamp_min(torch.finfo(flat.dtype).tiny)[:, None]
    similarity = (normalized @ normalized.T).clamp(0, 1)
    similarity[norms == 0, :] = float("nan")
    similarity[:, norms == 0] = float("nan")
    return similarity.cpu().numpy()


@torch.no_grad()
def _spectral_statistics(value, device):
    """PSD matrix spectrum, or a diagonal importance represented by a vector."""
    matrix = value.to(device)
    if matrix.ndim == 1:
        eig = matrix
    elif matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
        matrix = (matrix + matrix.T) * 0.5
        eig = torch.linalg.eigvalsh(matrix)
    else:
        # Non-PSD representations need an explicit spectral interpretation.
        return {}, None
    eig = eig.clamp_min(0).sort(descending=True).values.cpu().double().numpy()
    trace = float(matrix.sum() if matrix.ndim == 1 else matrix.trace())
    stats = {"trace": trace, "frobenius_norm": float(value.norm())}
    if eig.sum() == 0:
        return stats, None
    p = eig / eig.sum()
    cumulative = np.r_[0.0, p.cumsum()]
    cumulative[-1] = 1.0
    positive = p[p > 0]
    stats.update(
        effective_rank=float(np.exp(-(positive * np.log(positive)).sum()) / len(p)),
        rank_90=float((np.searchsorted(cumulative[1:], 0.9) + 1) / len(p)),
        rank_95=float((np.searchsorted(cumulative[1:], 0.95) + 1) / len(p)),
        spectral_concentration=float(p[0]),
    )
    curve = np.interp(
        np.linspace(0, 1, 101), np.linspace(0, 1, len(cumulative)), cumulative
    )
    return stats, curve


def _measure(estimates, peft, method, args):
    """Importance convention: ordered factors, input/column factor last."""
    names = list(estimates[0][-1])
    if any(set(importance) != set(names) for *_, importance in estimates):
        raise ValueError("Importance layer names do not match across tasks")
    for name in names:
        block, module = _layer_metadata(name)
        base = dict(
            compression_method=method,
            peft_name=peft,
            layer=name,
            block=block,
            module=module,
            eval_seed=args.eval_seed,
            seed=args.seed,
        )
        factors = [importance[name] for *_, importance in estimates]
        n_factors = len(factors[0])
        if not n_factors or any(len(f) != n_factors for f in factors):
            raise ValueError(f"Inconsistent factors for {name}")
        similarities = []
        for k in range(n_factors):
            values = [f[k] for f in factors]
            if any(v.shape != values[0].shape for v in values):
                raise ValueError(f"Mismatched importance shape for {name}")
            similarities.append(_cosine_matrix(values, args.device))
        # Cosine similarity of a Kronecker product is the product of factor cosines.
        for factor, similarity in (
            ("column", similarities[-1]),
            ("full", np.prod(similarities, axis=0)),
        ):
            for i, j in combinations(range(len(estimates)), 2):
                a, sa, na, _ = estimates[i]
                b, sb, nb, _ = estimates[j]
                yield dict(
                    base,
                    record_type="distance",
                    factor=factor,
                    metric="cosine_distance",
                    dataset_a=a,
                    dataset_b=b,
                    split_a=sa,
                    split_b=sb,
                    n_samples_a=na,
                    n_samples_b=nb,
                    value=1 - similarity[i, j],
                )
        for (dataset, rank, count, _), values in zip(estimates, factors):
            for k, value in enumerate(values):
                factor = (
                    "column"
                    if k == n_factors - 1
                    else ("row" if n_factors == 2 else f"factor_{k}")
                )
                stats, curve = _spectral_statistics(value, args.device)
                task = dict(
                    base,
                    factor=factor,
                    dataset_a=dataset,
                    split_a=rank,
                    n_samples_a=count,
                )
                for metric, value in stats.items():
                    yield dict(
                        task, record_type="statistic", metric=metric, value=value
                    )
                if factor == "column" and curve is not None:
                    for fraction, value in zip(np.linspace(0, 1, 101), curve):
                        yield dict(
                            task,
                            record_type="spectrum",
                            metric="cumulative_trace",
                            rank_fraction=fraction,
                            value=value,
                        )


# ======================================================================
# REPORT TABLES AND PLOTS
# ======================================================================


def _report_data(frame, dataset_names):
    distances = frame[frame.record_type.eq("distance")].copy()
    # Canonicalize pairs and average over splits before averaging layers.
    distances = distances[distances.dataset_a.ne(distances.dataset_b)]
    pairs = [
        tuple(sorted(pair)) for pair in zip(distances.dataset_a, distances.dataset_b)
    ]
    distances["pair"] = [f"{a} / {b}" for a, b in pairs]
    keys = [
        "peft_name",
        "compression_method",
        "factor",
        "pair",
        "layer",
        "block",
        "module",
    ]
    distances = (
        distances.groupby(keys, dropna=False, sort=False).value.mean().reset_index()
    )
    spectra = frame[frame.record_type.eq("spectrum") & frame.factor.eq("column")]
    keys = ["peft_name", "compression_method", "dataset_a", "layer", "rank_fraction"]
    spectra = spectra.groupby(keys, sort=False).value.mean().reset_index()
    return distances, spectra


def _average(frame, keys, overall=False):
    by_config = (
        frame.groupby(["peft_name", "compression_method", *keys], dropna=False)
        .value.mean()
        .reset_index()
    )
    if overall:
        # Equal PEFT weight within each compression method, then equal method weight.
        by_config = (
            by_config.groupby(["compression_method", *keys], dropna=False)
            .value.mean()
            .reset_index()
        )
        by_config = by_config.groupby(keys, dropna=False).value.mean().reset_index()
    return by_config


def _matrix(frame, names, present):
    matrix = pd.DataFrame(np.nan, index=names, columns=names)
    for name in present:
        matrix.loc[name, name] = 0.0
    for pair, value in frame.groupby("pair").value.mean().items():
        a, b = pair.split(" / ")
        matrix.loc[a, b] = matrix.loc[b, a] = value
    return matrix.to_numpy()


def _heatmap(ax, matrix, names):
    image = ax.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for i, j in product(range(len(names)), repeat=2):
        if np.isfinite(matrix[i, j]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if matrix[i, j] < 0.5 else "black",
            )
    return image


def _mds(ax, matrix, names):
    # Classical MDS on chord distances, with incomplete datasets omitted.
    present = np.flatnonzero(np.isfinite(np.diag(matrix)))
    sub = matrix[np.ix_(present, present)]
    if not len(present) or not np.isfinite(sub).all():
        ax.text(0.5, 0.5, "Incomplete distances", ha="center", transform=ax.transAxes)
        return
    n = len(present)
    center = np.eye(n) - np.ones((n, n)) / n
    eigenvalues, vectors = np.linalg.eigh(-center @ sub @ center)
    coords = vectors[:, -2:] * np.sqrt(np.maximum(eigenvalues[-2:], 0))
    if n == 1:
        coords = np.c_[coords, np.zeros(1)]
    ax.scatter(*coords.T, s=25)
    for (x, y), i in zip(coords, present):
        ax.annotate(
            names[i], (x, y), xytext=(3, 4), textcoords="offset points", fontsize=8
        )
    ax.margins(0.25)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")


def _curves(ax, frame, x, group, labels, order=None):
    for i, label in enumerate(labels):
        data = frame[frame[group].eq(label)].set_index(x).value
        if data.empty:
            continue
        data = data.reindex(order) if order is not None else data.sort_index()
        ax.plot(
            data.index,
            data.values,
            color=plt.get_cmap("tab20")(i % 20),
            linestyle=("-", "--", ":")[i // 20 % 3],
            linewidth=1.15,
            label=label,
        )
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=8)


def _generate_pdf(csv_path, pdf_path, args):
    frame = pd.read_csv(csv_path)
    names = list(dict.fromkeys(args.dataset_names))
    pefts = list(dict.fromkeys(args.peft_names))
    methods = args.compression_methods
    task_sets = {
        p: {d for d, ft in zip(args.dataset_names, args.peft_names) if ft == p}
        for p in pefts
    }
    shared = [p for p in pefts if task_sets[p] == set(names)]
    distances, spectra = _report_data(frame, names)
    pairs = [" / ".join(sorted(pair)) for pair in combinations(names, 2)]
    modules = list(dict.fromkeys(distances.module))
    blocks = sorted(distances.block.dropna().unique())

    def plot(ax, kind, data, spec, present, factor="full"):
        data = data[data.factor.eq(factor)]
        if kind in ("matrix", "mds"):
            matrix = _matrix(data, names, present)
            if kind == "matrix":
                return _heatmap(ax, matrix, names)
            _mds(ax, matrix, names)
        elif kind == "block":
            _curves(ax, data.dropna(subset=["block"]), "block", "pair", pairs, blocks)
            ax.set(xlabel="Transformer block (zero-based)", ylabel="Distance")
        elif kind == "module":
            # Dataset-pair rows retain pair identity without 21 overlapping bar series.
            table = data.pivot_table(
                index="pair", columns="module", values="value"
            ).reindex(index=pairs, columns=modules)
            if table.size:
                im = ax.imshow(
                    np.ma.masked_invalid(table.to_numpy()),
                    aspect="auto",
                    vmin=0,
                    vmax=1,
                    cmap="viridis",
                )
                ax.set_xticks(
                    range(len(modules)), modules, rotation=45, ha="right", fontsize=7
                )
                ax.set_yticks(range(len(pairs)), pairs, fontsize=6)
                return im
        elif kind == "spectrum":
            _curves(ax, spec, "rank_fraction", "dataset_a", names)
            ax.set(xlabel="Fraction of eigenvalues", ylabel="Cumulative trace")

    def page(pdf, title, kind, overall=False, factors=("full",)):
        rows, cols = (1, len(factors)) if overall else (len(pefts), len(methods))
        fig, axes = plt.subplots(
            rows, cols, squeeze=False, figsize=(max(6, 5.1 * cols), max(4, 3.7 * rows))
        )
        image = None
        keys = ["factor", "pair"] + (
            {"block": ["block"], "module": ["module"]}.get(kind, [])
        )
        for ax, (p, c, factor) in zip(
            axes.flat,
            (
                [(None, None, f) for f in factors]
                if overall
                else [(p, c, factors[0]) for p, c in product(pefts, methods)]
            ),
        ):
            if overall:
                d = distances[distances.peft_name.isin(shared)]
                s = spectra[spectra.peft_name.isin(shared)]
                present = names if shared else []
                ax.set_title(factor.title() if kind == "matrix" else "All methods")
                if not shared:
                    ax.text(
                        0.5,
                        0.5,
                        "No shared configurations",
                        ha="center",
                        transform=ax.transAxes,
                    )
                    continue
            else:
                d = distances[
                    distances.peft_name.eq(p) & distances.compression_method.eq(c)
                ]
                s = spectra[spectra.peft_name.eq(p) & spectra.compression_method.eq(c)]
                present = task_sets[p]
                ax.set_title(f"{p} / {c}")
            d = _average(d, keys, overall)
            s = _average(s, ["dataset_a", "rank_fraction"], overall)
            result = plot(ax, kind, d, s, present, factor)
            if result is not None:
                image = result
        if image is not None:
            fig.colorbar(
                image, ax=axes.ravel().tolist(), shrink=0.65, label="Cosine distance"
            )
        if kind in ("block", "spectrum"):
            handles = {}
            for ax in axes.flat:
                h, labels = ax.get_legend_handles_labels()
                handles.update(zip(labels, h))
            if handles:
                fig.legend(
                    handles.values(),
                    handles.keys(),
                    loc="lower center",
                    ncol=min(4, len(handles)),
                    fontsize=7,
                )
        fig.suptitle(title, fontsize=14)
        if overall:
            fig.text(
                0.01,
                0.98,
                f"Shared PEFT configurations: {len(shared)} / {len(pefts)}; compression methods: {len(methods)}",
                fontsize=7,
                va="top",
            )
        fig.subplots_adjust(
            left=0.19 if kind == "module" else 0.12,
            right=0.86 if image is not None else 0.96,
            bottom=0.25 if kind == "block" else 0.18 if kind == "spectrum" else 0.14,
            top=0.91,
            wspace=0.48,
            hspace=0.72,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    with PdfPages(pdf_path) as pdf:
        page(pdf, "Overall dataset distances", "matrix", True, ("column", "full"))
        page(pdf, "Column distance by configuration", "matrix", factors=("column",))
        page(pdf, "Full geometry distance by configuration", "matrix")
        for kind, title in (
            ("block", "Distance by block"),
            ("module", "Distance by module"),
            ("mds", "Task geometry (classical MDS)"),
            ("spectrum", "Column importance spectra"),
        ):
            page(pdf, f"{title} by configuration", kind)
            page(pdf, f"{title} — overall", kind, True)


# ======================================================================
# MAIN
# ======================================================================


def main():
    args = parse_args_json(_build_parser())
    args.dataset_splits = getattr(args, "dataset_splits", [1] * len(args.dataset_names))
    args.override = getattr(args, "override", False)
    if not args.dataset_names or not (
        len(args.dataset_names) == len(args.peft_names) == len(args.dataset_splits)
    ):
        raise ValueError(
            "Dataset, PEFT and split arrays must have the same nonzero length"
        )
    if len(set(zip(args.dataset_names, args.peft_names))) != len(
        args.dataset_names
    ) or any(s < 1 for s in args.dataset_splits):
        raise ValueError("Use unique dataset/PEFT pairs and positive split counts")
    if (
        not args.compression_methods
        or len(args.compression_methods) != len(args.compression_configs)
        or len(set(args.compression_methods)) != len(args.compression_methods)
    ):
        raise ValueError("Provide one configuration per unique compression method")
    identity = {
        k: v
        for k, v in vars(args).items()
        if k not in {"device", "num_workers", "override"}
    }
    experiment_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:16]
    root = (
        Path(os.environ.get("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()
    )
    output = root / "top_1_acc_eval" / args.backbone_name
    csv_path, pdf_path = (
        output / f"importance_analysis_{experiment_id}.{ext}" for ext in ("csv", "pdf")
    )
    if args.override or not csv_path.is_file():
        tasks = _load_tasks(args, root)
        set_seed(args.seed)
        backbone = models[args.backbone_name]["backbone"](
            img_size=tasks[0][-1]["dataset"]["img_size"]
        )
        backbone.freeze()
        backbone.to(args.device).eval()
        output.mkdir(parents=True, exist_ok=True)
        temporary = csv_path.with_suffix(f".{os.getpid()}.tmp")
        columns = [
            "record_type",
            "compression_method",
            "peft_name",
            "dataset_a",
            "dataset_b",
            "split_a",
            "split_b",
            "n_samples_a",
            "n_samples_b",
            "layer",
            "block",
            "module",
            "factor",
            "metric",
            "rank_fraction",
            "value",
            "eval_seed",
            "seed",
        ]
        try:
            with temporary.open("w") as f:
                pd.DataFrame(columns=columns).to_csv(f, index=False)
                for peft in dict.fromkeys(args.peft_names):
                    selected = [task for task in tasks if task[1] == peft]
                    for method, config in zip(
                        args.compression_methods, args.compression_configs
                    ):
                        print(f"\n===== {peft} / {method} =====", flush=True)
                        cls = backbone_compressors[args.backbone_name][method]
                        estimates = _estimate_importances(
                            args, selected, backbone, cls, config
                        )
                        pd.DataFrame(
                            _measure(estimates, peft, method, args), columns=columns
                        ).to_csv(f, index=False, header=False)
                        del estimates
            os.replace(temporary, csv_path)
        finally:
            temporary.unlink(missing_ok=True)
    _generate_pdf(csv_path, pdf_path, args)
    print(f"Saved: {csv_path}\nSaved: {pdf_path}")


if __name__ == "__main__":
    main()

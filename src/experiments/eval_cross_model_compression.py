"""Build cross-compression commands from validation-selected or random checkpoints."""

import json
import math
import os
import random
import shlex
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .eval_single_model_compression import (
    COMPRESSION_ARGS,
    COMPRESSION_METHODS,
    _get_ft_name,
    get_experiment_id,
)
from .top_1_acc import (
    BACKBONES,
    BACKBONE_GROUPS,
    DATASETS,
    DATASET_GROUPS,
    _resolve_methods,
    _resolve_names,
    _write_commands,
)
from .eval_single_model_compression import EVAL_SEEDS


def _select_models(root, backbone, dataset, methods, seed, random_seed):
    directory = root / "top_1_acc_eval" / backbone / dataset
    candidates = {}

    for run in sorted(directory.glob("*/*")):
        if run.parent.name not in methods or not all(
            (run / file).is_file()
            for file in ("config.json", "model.pt", "train_summary.json")
        ):
            continue

        config = json.loads((run / "config.json").read_text())
        if config["run_seed"] != seed:
            continue
        if (
            config["backbone_name"] != backbone
            or config["dataset_name"] != dataset
            or _get_ft_name(config) != run.parent.name
        ):
            raise ValueError(f"Checkpoint configuration mismatch: {run}")

        summary = json.loads((run / "train_summary.json").read_text())
        score = float(summary["best_val_acc"])
        if not math.isfinite(score):
            raise ValueError(f"Invalid validation accuracy: {run}")
        candidates[str(run.resolve())] = score

    if not candidates:
        raise FileNotFoundError(
            f"No completed checkpoints in {directory} for seed {seed}"
        )

    rng = random.Random(f"{random_seed}:{backbone}:{dataset}:{seed}")
    return {
        "best": max(candidates, key=candidates.get),
        "random": rng.choice(list(candidates)),
    }


def build_cross_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    mode_name_or_group: str = "all",
    output_name: str = "cross_compression",
    max_runs_per_file: int = 0,
    random_seed: int = 0,
):
    datasets = _resolve_names(
        dataset_name_or_group, DATASET_GROUPS, DATASETS, "dataset"
    )
    backbones = _resolve_names(
        backbone_name_or_group, BACKBONE_GROUPS, BACKBONES, "backbone"
    )
    methods = _resolve_methods(ft_name_or_group)
    modes = _resolve_names(
        mode_name_or_group, {"all": ["best", "random"]}, ["best", "random"], "mode"
    )
    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()

    experiments = {}

    for backbone in backbones:
        for seed in EVAL_SEEDS:
            selected = [
                _select_models(root, backbone, dataset, methods, seed, random_seed)
                for dataset in datasets
            ]

            for mode in modes:
                paths = [pair[mode] for pair in selected]

                for source in paths:
                    for method in ("svdllm", "facts"):
                        single = {
                            **COMPRESSION_ARGS,
                            **COMPRESSION_METHODS[method],
                            "load_path": source,
                        }
                        experiment_id = get_experiment_id(single)
                        experiments.setdefault(experiment_id, set()).update(paths)

    commands = []

    for experiment_id, paths in experiments.items():
        args = {
            "experiment_id": experiment_id,
            "model_paths": sorted(paths),
            "ratios": [0.5, 0.25],
        }

        commands.append(
            "python -m scripts.eval_cross_model_compression "
            f"--args-json {shlex.quote(json.dumps(args))}"
        )

    _write_commands(commands, output_name, max_runs_per_file)


def _collect_cross_results(
    root,
    backbone,
    datasets,
    methods,
    modes,
    random_seed,
):
    """Collect directional cross-compression results and single baselines."""
    output = root / "cross_compression_eval"
    rows = []

    for seed in EVAL_SEEDS:
        selected = [
            _select_models(root, backbone, dataset, methods, seed, random_seed)
            for dataset in datasets
        ]

        for mode in modes:
            paths = [model[mode] for model in selected]

            for method in ("svdllm", "facts"):
                runs = []
                single_ids = []

                for source in paths:
                    args = {
                        **COMPRESSION_ARGS,
                        **COMPRESSION_METHODS[method],
                        "load_path": source,
                    }

                    experiment_id = get_experiment_id(args)
                    folder = output / backbone / experiment_id

                    single_ids.append(experiment_id)
                    runs.append(
                        (folder, json.loads((folder / "results.json").read_text()))
                    )

                for ratio in (0.5, 0.25):
                    accuracy = []
                    counts = []

                    for folder, results in runs:
                        try:
                            models = results[str(ratio)]["models"]
                            by_path = {m["model_path"]: m for m in models}
                            targets = [by_path[path] for path in paths]

                            accuracy.append([m["accuracy"]["top1"] for m in targets])
                            counts.append([m["n_samples"] for m in targets])

                        except KeyError as exc:
                            raise ValueError(
                                f"Missing {exc} in {folder}/results.json "
                                f"({mode}, {ratio})"
                            ) from exc

                    matrix = np.asarray(accuracy, dtype=float)
                    reference = matrix.diagonal()

                    if not np.isfinite(matrix).all() or np.any(reference <= 0):
                        raise ValueError(
                            f"Invalid accuracy or zero baseline: "
                            f"{mode}, {method}, {seed}, {ratio}"
                        )

                    if any(row != counts[0] for row in counts):
                        raise ValueError(
                            f"Test counts differ across sources: "
                            f"{mode}, {method}, {seed}, {ratio}"
                        )

                    drop = reference - matrix

                    for i, j in np.ndindex(matrix.shape):
                        rows.append(
                            {
                                "mode": mode,
                                "compression_method": method,
                                "ratio": ratio,
                                "run_seed": seed,
                                "source_dataset": datasets[i],
                                "target_dataset": datasets[j],
                                "source_ft": Path(paths[i]).parent.name,
                                "target_ft": Path(paths[j]).parent.name,
                                "source_id": single_ids[i],
                                "target_id": single_ids[j],
                                "n_samples": counts[0][j],
                                "single_accuracy": reference[j],
                                "cross_accuracy": matrix[i, j],
                                "absolute_drop": drop[i, j],
                                "relative_drop": (100 * drop[i, j] / reference[j]),
                                "n_runs": 1,
                            }
                        )

    return pd.DataFrame(rows)


def _unique_ft(values):
    return values.iloc[0] if values.nunique() == 1 else ""


def _plot_drop_heatmap(
    ax,
    data,
    datasets,
    metric,
    limit,
    title,
    ylabel,
    show_max=False,
):
    """Plot a directional additional-degradation heatmap."""
    table = data.pivot(
        index="source_dataset",
        columns="target_dataset",
        values=metric,
    )

    matrix = table.loc[datasets, datasets].to_numpy(dtype=float, copy=True)
    np.fill_diagonal(matrix, np.nan)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e5e7eb")

    image = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )

    title = f"{title}  |  Mean: {np.nanmean(matrix):.2f}"

    if show_max:
        title += f"  |  Max: {np.nanmax(matrix):.2f}"

    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Evaluation target")

    ticks = range(len(datasets))
    ax.set_xticks(ticks, datasets, rotation=30, ha="right")
    ax.set_yticks(ticks, datasets)

    for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]

        ax.text(
            j,
            i,
            "—" if i == j else f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(value) > 0.6 * limit else "#202020",
        )

    return image


def _cross_heatmaps(summary, datasets, backbone, path):
    metrics = {
        "absolute_drop": "Absolute (pp)",
        "relative_drop": "Relative (%)",
    }

    ratios = (0.5, 0.25)
    modes = [mode for mode in ("best", "random") if mode in summary["mode"].unique()]

    limits = {
        (ratio, metric): (
            summary.loc[summary["ratio"] == ratio, metric].abs().max() or 1.0
        )
        for ratio in ratios
        for metric in metrics
    }

    with PdfPages(path) as pdf:
        for method, title in [
            ("all", "All methods"),
            ("svdllm", "SVD-LLM"),
            ("facts", "FACTS"),
        ]:
            data = summary[summary["compression_method"] == method]

            n_rows = len(ratios) * len(modes)

            fig, axes = plt.subplots(
                n_rows,
                2,
                figsize=(13, 5.2 * n_rows),
                layout="constrained",
                squeeze=False,
            )

            fig.suptitle(
                f"{backbone} — Cross compression — {title}",
                fontsize=16,
            )

            for ratio_idx, ratio in enumerate(ratios):
                start = ratio_idx * len(modes)
                end = start + len(modes)

                for col, (metric, label) in enumerate(metrics.items()):
                    limit = limits[ratio, metric]

                    for mode_idx, mode in enumerate(modes):
                        row = start + mode_idx
                        ax = axes[row, col]

                        subset = data[(data["mode"] == mode) & (data["ratio"] == ratio)]

                        image = _plot_drop_heatmap(
                            ax=ax,
                            data=subset,
                            datasets=datasets,
                            metric=metric,
                            limit=limit,
                            title=(f"Retention {ratio:.2f} — {mode.title()} — {label}"),
                            ylabel="Importance source",
                        )

                    fig.colorbar(
                        image,
                        ax=axes[start:end, col],
                        orientation="horizontal",
                        fraction=0.05,
                        pad=0.02,
                        label=f"Additional degradation — {label}",
                    )

            pdf.savefig(fig)
            plt.close(fig)


def evaluate_cross_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    mode_name_or_group: str = "all",
    random_seed: int = 0,
):
    """Report directional cross-compression additional degradation."""
    datasets = list(
        _resolve_names(
            dataset_name_or_group,
            DATASET_GROUPS,
            DATASETS,
            "dataset",
        )
    )

    backbones = _resolve_names(
        backbone_name_or_group,
        BACKBONE_GROUPS,
        BACKBONES,
        "backbone",
    )

    modes = _resolve_names(
        mode_name_or_group,
        {"all": ["best", "random"]},
        ["best", "random"],
        "mode",
    )

    methods = _resolve_methods(ft_name_or_group)

    if len(datasets) < 2:
        raise ValueError("Cross-compression heatmaps require at least two datasets")

    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()

    output = root / "cross_compression_eval"

    for backbone in backbones:
        raw = _collect_cross_results(
            root=root,
            backbone=backbone,
            datasets=datasets,
            methods=methods,
            modes=modes,
            random_seed=random_seed,
        )

        # Internal identifiers are only needed by the joint evaluator.
        raw = raw.drop(columns=["source_id", "target_id", "n_samples"])

        keys = [
            "mode",
            "compression_method",
            "ratio",
            "source_dataset",
            "target_dataset",
        ]

        metrics = [
            "single_accuracy",
            "cross_accuracy",
            "absolute_drop",
            "relative_drop",
        ]

        combined = pd.concat(
            [raw, raw.assign(compression_method="all")],
            ignore_index=True,
        )

        summary = (
            combined.groupby(keys, as_index=False)
            .agg(
                {
                    **dict.fromkeys(metrics, "mean"),
                    "n_runs": "sum",
                    "source_ft": _unique_ft,
                    "target_ft": _unique_ft,
                }
            )
            .assign(run_seed="all")
        )

        stem = output / f"{backbone}_cross_compression_results"
        csv_path = Path(f"{stem}.csv")
        pdf_path = Path(f"{stem}.pdf")

        pd.concat([raw, summary], ignore_index=True).to_csv(
            csv_path,
            index=False,
            float_format="%.6f",
        )

        _cross_heatmaps(summary, datasets, backbone, pdf_path)

        print(f"Saved: {csv_path}\nSaved: {pdf_path}")

"""Generate joint pair compression evaluation commands."""

import json
import os
import shlex
import hashlib
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from .eval_cross_model_compression import (
    _select_models,
    _collect_cross_results,
    _plot_drop_heatmap,
    _unique_ft,
)
from .eval_single_model_compression import (
    COMPRESSION_ARGS,
    COMPRESSION_METHODS,
    EVAL_SEEDS,
    get_experiment_id as get_single_experiment_id,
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


COMPRESSION_RATIOS = [0.5, 0.25]

RECONSTRUCTION_GEOMETRIES = {
    "svdllm": "column",
    "facts": "row_column",
}

AGGREGATION_METHODS = {
    "avg": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 1,
            "normalize": False,
        },
    },
    "avg_norm": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 1,
            "normalize": True,
        },
    },
    "power_2": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 2,
            "normalize": True,
        },
    },
    "power_4": {
        "aggregation_mode": "power",
        "aggregation_config": {
            "power": 4,
            "normalize": True,
        },
    },
}

for eta in (None, 1.0):
    name = f"dro_reconstruction_eta_{eta}"

    AGGREGATION_METHODS[name] = {
        "aggregation_mode": "dro",
        "aggregation_config": {
            "iterations": 50,
            "patience": 6,
            "eta": eta,
            "feedback": "reconstruction",
            "regret": True,
            "relative": True,
            "normalize": True,
        },
    }


for metric, baseline, eta in product(
    ("loss", "acc"),
    ("single", "original"),
    (None, 1.0),
):
    name = f"dro_{metric}_{baseline}_eta_{eta}"

    AGGREGATION_METHODS[name] = {
        "aggregation_mode": "dro",
        "aggregation_config": {
            "iterations": 50,
            "patience": 10,
            "eta": eta,
            "feedback": "loss",
            "metric": metric,
            "baseline": baseline,
            "regret": True,
            "relative": True,
            "normalize": True,
            "n_feedback_samples": None,
            "feedback_seed": 0,
        },
    }

for metric, baseline in product(
    ("loss", "acc"),
    ("single", "original"),
):
    name = f"erm_{metric}_{baseline}"

    AGGREGATION_METHODS[name] = {
        "aggregation_mode": "erm",
        "aggregation_config": {
            "iterations": 50,
            "patience": 10,
            "lr": 0.1,
            "perturbation": 0.1,
            "metric": metric,
            "baseline": baseline,
            "relative": True,
            "normalize": True,
            "n_feedback_samples": None,
            "feedback_seed": 0,
            "seed": 0,
        },
    }

AGGREGATION_METHOD_GROUPS = {
    "all": list(AGGREGATION_METHODS),
    "power": [
        name
        for name, args in AGGREGATION_METHODS.items()
        if args["aggregation_mode"] == "power"
    ],
    "dro": [name for name in AGGREGATION_METHODS if name.startswith("dro_")],
    "dro_reconstruction": [
        name for name in AGGREGATION_METHODS if name.startswith("dro_reconstruction")
    ],
    "dro_loss": [name for name in AGGREGATION_METHODS if name.startswith("dro_loss")],
    "dro_acc": [name for name in AGGREGATION_METHODS if name.startswith("dro_acc")],
    "erm": [name for name in AGGREGATION_METHODS if name.startswith("erm_")],
    "erm_loss": [name for name in AGGREGATION_METHODS if name.startswith("erm_loss")],
    "erm_acc": [name for name in AGGREGATION_METHODS if name.startswith("erm_acc")],
}


def get_experiment_id(args: dict) -> str:
    config = {
        "single_experiment_ids": sorted(args["single_experiment_ids"]),
        "aggregation_mode": args["aggregation_mode"],
        "aggregation_config": args["aggregation_config"],
        "seed": args["seed"],
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:16]


def _get_aggregation_args(aggregation_name, compression_name):
    method = AGGREGATION_METHODS[aggregation_name]
    config = method["aggregation_config"].copy()

    if config.get("feedback") == "reconstruction":
        config["geometry"] = RECONSTRUCTION_GEOMETRIES[compression_name]

    return {
        "aggregation_mode": method["aggregation_mode"],
        "aggregation_config": config,
    }


def build_joint_pair_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    aggregation_name_or_group: str = "all",
    mode_name_or_group: str = "best",
    output_name: str = "joint_pair_compression",
    max_runs_per_file: int = 0,
    random_seed: int = 0,
):
    datasets = _resolve_names(
        dataset_name_or_group, DATASET_GROUPS, DATASETS, "dataset"
    )
    backbones = _resolve_names(
        backbone_name_or_group, BACKBONE_GROUPS, BACKBONES, "backbone"
    )
    modes = _resolve_names(
        mode_name_or_group, {"all": ["best", "random"]}, ["best", "random"], "mode"
    )
    methods = _resolve_methods(ft_name_or_group)
    aggregations = _resolve_names(
        aggregation_name_or_group,
        AGGREGATION_METHOD_GROUPS,
        AGGREGATION_METHODS,
        "aggregation method",
    )

    if len(datasets) < 2:
        raise ValueError("Joint pair compression requires at least two datasets")

    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()

    experiments = {}

    for backbone, seed in product(backbones, EVAL_SEEDS):
        selected = [
            _select_models(root, backbone, dataset, methods, seed, random_seed)
            for dataset in datasets
        ]

        for selection, compression in product(modes, ("svdllm", "facts")):
            single_ids = [
                get_single_experiment_id(
                    {
                        **COMPRESSION_ARGS,
                        **COMPRESSION_METHODS[compression],
                        "load_path": model[selection],
                    }
                )
                for model in selected
            ]

            for pair in combinations(single_ids, 2):
                for aggregation in aggregations:
                    config = {
                        "single_experiment_ids": sorted(pair),
                        **_get_aggregation_args(aggregation, compression),
                    }

                    experiment_id = get_experiment_id(
                        {**config, "seed": COMPRESSION_ARGS["seed"]}
                    )

                    experiments[experiment_id] = {
                        "experiment_id": experiment_id,
                        **config,
                        "ratios": COMPRESSION_RATIOS,
                    }

    commands = [
        "python -m scripts.eval_joint_model_compression "
        f"--args-json {shlex.quote(json.dumps(args))}"
        for args in experiments.values()
    ]

    _write_commands(commands, output_name, max_runs_per_file)


AGGREGATION_LABELS = {
    "avg": "Average",
    "avg_norm": "Normalized average",
    "power_2": "Power mean (p=2)",
    "power_4": "Power mean (p=4)",
    "dro_reconstruction_eta_None": "DRO reconstruction (adaptive)",
    "dro_reconstruction_eta_1.0": "DRO reconstruction (η=1)",
    "dro_loss_single_eta_None": "DRO loss single (adaptive)",
    "dro_loss_single_eta_1.0": "DRO loss single (η=1)",
    "dro_loss_original_eta_None": "DRO loss original (adaptive)",
    "dro_loss_original_eta_1.0": "DRO loss original (η=1)",
    "dro_acc_single_eta_None": "DRO acc single (adaptive)",
    "dro_acc_single_eta_1.0": "DRO acc single (η=1)",
    "dro_acc_original_eta_None": "DRO acc original (adaptive)",
    "dro_acc_original_eta_1.0": "DRO acc original (η=1)",
    "erm_loss_single": "ERM loss single",
    "erm_loss_original": "ERM loss original",
    "erm_acc_single": "ERM acc single",
    "erm_acc_original": "ERM acc original",
}


# Same color for each pair of DRO learning rates.
_FAMILY_COLORS = {
    "avg": "#000000",
    "avg_norm": "#0072B2",
    "power_2": "#E69F00",
    "power_4": "#009E73",
    "dro_reconstruction": "#8B2BE2",
    "dro_loss_single": "#E31A1C",
    "dro_loss_original": "#E7298A",
    "dro_acc_single": "#00BFFF",
    "dro_acc_original": "#8B4513",
}

AGGREGATION_COLORS = {
    name: _FAMILY_COLORS[name.partition("_eta_")[0].replace("erm_", "dro_", 1)]
    for name in AGGREGATION_LABELS
}

AGGREGATION_MARKERS = {
    name: {"dro": "o", "erm": "^"}.get(name.partition("_")[0], "s")
    for name in AGGREGATION_LABELS
}


JOINT_METRICS = {
    "joint_absolute_drop": "Absolute (pp)",
    "joint_relative_drop": "Relative (%)",
}


def _collect_joint_results(
    root,
    backbone,
    cross,
    aggregations,
):
    """Match joint results to directional cross results and single baselines."""
    output = root / "joint_compression_eval" / backbone
    rows = []

    cross = cross[cross["source_dataset"] != cross["target_dataset"]].copy()

    # Each unordered pair has one joint result file containing both
    # evaluation directions and both retention ratios.
    cross["pair"] = [
        tuple(sorted((source_id, target_id)))
        for source_id, target_id in zip(
            cross["source_id"],
            cross["target_id"],
        )
    ]

    keys = [
        "mode",
        "compression_method",
        "run_seed",
        "pair",
    ]

    for (_, compression, _, pair), group in cross.groupby(keys, sort=False):
        for aggregation in aggregations:
            config = {
                "single_experiment_ids": list(pair),
                **_get_aggregation_args(aggregation, compression),
                "seed": COMPRESSION_ARGS["seed"],
            }

            experiment_id = get_experiment_id(config)
            path = output / experiment_id / "results.json"
            results = json.loads(path.read_text())

            for ratio in COMPRESSION_RATIOS:
                subset = group[group["ratio"] == ratio]

                if len(subset) != 2:
                    raise ValueError(
                        f"Expected two directional cross results for "
                        f"{pair}, ratio={ratio}"
                    )

                try:
                    models = results[str(ratio)]["models"]
                    by_id = {m["single_experiment_id"]: m for m in models}
                except KeyError as exc:
                    raise ValueError(f"Missing {exc} in {path}, ratio={ratio}") from exc

                if len(models) != 2 or set(by_id) != set(pair):
                    raise ValueError(
                        f"Unexpected or incomplete joint models in "
                        f"{path}, ratio={ratio}"
                    )

                for record in subset.itertuples(index=False):
                    target = by_id[record.target_id]

                    if target["n_samples"] != record.n_samples:
                        raise ValueError(
                            f"Test counts differ between cross and joint "
                            f"results in {path}, ratio={ratio}, "
                            f"target={record.target_dataset}"
                        )

                    joint_accuracy = float(target["accuracy"]["top1"])

                    if not np.isfinite(joint_accuracy):
                        raise ValueError(
                            f"Invalid joint accuracy in {path}, ratio={ratio}"
                        )

                    joint_drop = record.single_accuracy - joint_accuracy

                    rows.append(
                        {
                            "mode": record.mode,
                            "compression_method": compression,
                            "aggregation_method": aggregation,
                            "ratio": ratio,
                            "run_seed": record.run_seed,
                            "source_dataset": record.source_dataset,
                            "target_dataset": record.target_dataset,
                            "source_ft": record.source_ft,
                            "target_ft": record.target_ft,
                            "single_accuracy": record.single_accuracy,
                            "cross_accuracy": record.cross_accuracy,
                            "joint_accuracy": joint_accuracy,
                            "cross_absolute_drop": record.absolute_drop,
                            "cross_relative_drop": record.relative_drop,
                            "joint_absolute_drop": joint_drop,
                            "joint_relative_drop": (
                                100 * joint_drop / record.single_accuracy
                            ),
                            "n_runs": 1,
                        }
                    )

    return pd.DataFrame(rows)


def _summarize_joint_results(raw):
    """Average seeds and compression methods, preserving ratios and modes."""
    keys = [
        "mode",
        "aggregation_method",
        "ratio",
        "source_dataset",
        "target_dataset",
    ]

    metrics = [
        "single_accuracy",
        "cross_accuracy",
        "joint_accuracy",
        "cross_absolute_drop",
        "cross_relative_drop",
        "joint_absolute_drop",
        "joint_relative_drop",
    ]

    summary = (
        raw.groupby(keys, as_index=False)
        .agg(
            {
                **dict.fromkeys(metrics, "mean"),
                "n_runs": "sum",
                "source_ft": _unique_ft,
                "target_ft": _unique_ft,
            }
        )
        .assign(
            compression_method="all",
            run_seed="all",
        )
    )

    expected_runs = 2 * len(EVAL_SEEDS)

    if (summary["n_runs"] != expected_runs).any():
        raise ValueError(
            f"Expected {expected_runs} runs per directional pair "
            f"after combining compression methods and seeds"
        )

    return summary


def _spearman(x, y):
    """Return Spearman correlation, or NaN for a constant variable."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan

    return float(spearmanr(x, y).statistic)


def _scatter_limits(values):
    """Include zero and leave space around the extreme observations."""
    values = np.asarray(values, dtype=float)

    lower = min(0.0, float(values.min()))
    upper = max(0.0, float(values.max()))

    padding = 0.07 * (upper - lower) or 1.0

    return lower - padding, upper + padding


def _pairwise_comparison(summary):
    """Summarize directional means and worst cases across unordered pairs."""
    keys = ["aggregation_method", "mode", "ratio"]
    pairs = [
        tuple(sorted((source, target)))
        for source, target in zip(summary["source_dataset"], summary["target_dataset"])
    ]
    grouped = summary.assign(pair=pairs).groupby(keys + ["pair"], sort=False)
    if (grouped.size() != 2).any() or summary.duplicated(
        keys + ["source_dataset", "target_dataset"]
    ).any():
        raise ValueError("Expected both directions exactly once per dataset pair")

    per_pair = grouped[list(JOINT_METRICS)].agg(["mean", "max"])
    pair_means = per_pair.xs("mean", axis=1, level=1)
    pair_worst = per_pair.xs("max", axis=1, level=1).groupby(level=keys, sort=False)
    return pd.concat(
        {
            "mean_pair": pair_means.groupby(level=keys, sort=False).mean(),
            "mean_worst": pair_worst.mean(),
            "max_worst": pair_worst.max(),
        },
        axis=1,
    )


def _plot_aggregation_comparison(pdf, summary, backbone, aggregations, modes):
    """Render both comparisons from the same pair statistics."""
    stats = _pairwise_comparison(summary)
    for y_stat, y_label in (
        ("mean_worst", "Mean worst-case pairwise degradation"),
        ("max_worst", "Max pairwise degradation"),
    ):
        for mode in modes:
            _plot_comparison_page(
                pdf, stats, backbone, aggregations, mode, y_stat, y_label
            )


def _plot_comparison_page(pdf, stats, backbone, aggregations, mode, y_stat, y_label):
    """Keep the x coordinate and styling identical across comparison pages."""
    mode_title = f" — {mode.title()}"
    fig, axes = plt.subplots(
        len(COMPRESSION_RATIOS), 2, figsize=(15, 12), squeeze=False
    )
    fig.suptitle(
        f"{backbone} — Joint compression — Aggregation comparison{mode_title}",
        fontsize=17,
        y=0.98,
    )

    for row, ratio in enumerate(COMPRESSION_RATIOS):
        for col, (metric, label) in enumerate(JOINT_METRICS.items()):
            ax = axes[row, col]
            points = []
            for aggregation in aggregations:
                point = stats.loc[(aggregation, mode, ratio)]
                x = float(point["mean_pair", metric])
                y = float(point[y_stat, metric])
                points.append((x, y))
                color = AGGREGATION_COLORS[aggregation]
                ax.scatter(
                    x,
                    y,
                    marker=AGGREGATION_MARKERS[aggregation],
                    s=135,
                    facecolors=color,
                    edgecolors="#202020",
                    linewidths=0.75,
                    zorder=3,
                )
                if aggregation.endswith("_eta_1.0"):
                    ax.scatter(
                        x,
                        y,
                        marker="o",
                        s=310,
                        facecolors="none",
                        edgecolors=color,
                        linewidths=1.5,
                        linestyles=(0, (2, 1.4)),
                        zorder=4,
                    )

            xs, ys = zip(*points)
            xlim, ylim = _scatter_limits(xs), _scatter_limits(ys)
            lo, hi = max(xlim[0], ylim[0]), min(xlim[1], ylim[1])
            if lo < hi:
                ax.plot([lo, hi], [lo, hi], "--", lw=1, color="#888888", zorder=1)

            unit = "pp" if metric == "joint_absolute_drop" else "%"
            ax.set(
                xlim=xlim,
                ylim=ylim,
                xlabel=f"Mean pairwise degradation ({unit})",
                ylabel=f"{y_label} ({unit})",
            )
            ax.set_title(f"Retention {ratio:.2f} — {label}", fontsize=13)
            ax.set_axisbelow(True)
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

    # One legend entry per color and shape. The ring encodes eta separately.
    families = dict.fromkeys(name.partition("_eta_")[0] for name in aggregations)
    handles = []
    for family in families:
        name = next(n for n in aggregations if n.partition("_eta_")[0] == family)
        label = AGGREGATION_LABELS[name]
        if name.startswith("dro_"):
            label = label.rsplit(" (", 1)[0]
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=AGGREGATION_MARKERS[name],
                markersize=9,
                markerfacecolor=AGGREGATION_COLORS[name],
                markeredgecolor="#202020",
                markeredgewidth=0.75,
                label=label,
            )
        )
    ncols = min(4, len(handles))
    nrows = (len(handles) + ncols - 1) // ncols
    show_eta = any(name.startswith("dro_") for name in aggregations)
    bottom = 0.055 if show_eta else 0.015
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, bottom),
        ncol=ncols,
        frameon=False,
        fontsize=10,
        columnspacing=1.6,
        labelspacing=0.8,
    )
    if show_eta:
        fig.text(
            0.5,
            0.025,
            "DRO   •   Adaptive η without ring     /     η=1 with dashed ring",
            ha="center",
            fontsize=10,
        )

    fig.tight_layout(rect=(0, bottom + 0.03 * nrows + 0.012, 1, 0.955))
    pdf.savefig(fig)
    plt.close(fig)


def _plot_cross_joint_scatter(
    ax,
    data,
    datasets,
    dataset_colors,
    ratio,
    mode,
    xlim,
    ylim,
):
    """Compare directional cross and joint additional degradation."""
    for dataset in datasets:
        subset = data[data["target_dataset"] == dataset]

        ax.scatter(
            subset["cross_absolute_drop"],
            subset["joint_absolute_drop"],
            color=dataset_colors[dataset],
            s=48,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )

    rho_absolute = _spearman(
        data["cross_absolute_drop"],
        data["joint_absolute_drop"],
    )

    rho_relative = _spearman(
        data["cross_relative_drop"],
        data["joint_relative_drop"],
    )

    line_min = max(xlim[0], ylim[0])
    line_max = min(xlim[1], ylim[1])

    if line_min < line_max:
        ax.plot(
            [line_min, line_max],
            [line_min, line_max],
            linestyle="--",
            linewidth=1.1,
            color="#777777",
            alpha=0.8,
            zorder=1,
        )

    ax.axhline(
        0,
        color="#888888",
        linewidth=0.8,
        alpha=0.6,
        zorder=1,
    )

    ax.axvline(
        0,
        color="#888888",
        linewidth=0.8,
        alpha=0.6,
        zorder=1,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    ax.set_title(
        f"Retention {ratio:.2f} — {mode.title()} — Cross vs. joint",
        fontsize=11,
    )

    ax.set_xlabel("Cross additional degradation (pp)")
    ax.set_ylabel("Joint additional degradation (pp)")

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.3,
    )

    absolute_label = f"{rho_absolute:.3f}" if np.isfinite(rho_absolute) else "undefined"

    relative_label = f"{rho_relative:.3f}" if np.isfinite(rho_relative) else "undefined"

    ax.text(
        0.04,
        0.96,
        (
            "Spearman correlation\n"
            f"ρ absolute = {absolute_label}\n"
            f"ρ relative = {relative_label}\n"
            f"N = {len(data)}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        zorder=4,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "#cccccc",
            "alpha": 0.9,
        },
    )


def _plot_joint_aggregation(
    pdf,
    summary,
    backbone,
    datasets,
    aggregation,
    modes,
    heatmap_limits,
    scatter_limits,
    dataset_colors,
):
    """Plot joint heatmaps and cross-versus-joint correlations."""
    data = summary[summary["aggregation_method"] == aggregation]

    n_rows = len(COMPRESSION_RATIOS) * len(modes)

    fig = plt.figure(
        figsize=(20, 5.5 * n_rows + 0.8),
        layout="constrained",
    )

    grid = fig.add_gridspec(
        n_rows + 1,
        3,
        height_ratios=[1] * n_rows + [0.10],
    )

    axes = np.array(
        [[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(n_rows)]
    )

    fig.suptitle(
        f"{backbone} — Joint compression — "
        f"{AGGREGATION_LABELS[aggregation]}\n"
        "SVD-LLM + FACTS",
        fontsize=16,
    )

    for ratio_idx, ratio in enumerate(COMPRESSION_RATIOS):
        start = ratio_idx * len(modes)
        end = start + len(modes)

        for col, (metric, label) in enumerate(JOINT_METRICS.items()):
            limit = heatmap_limits[ratio, metric]

            for mode_idx, mode in enumerate(modes):
                row = start + mode_idx

                subset = data[(data["mode"] == mode) & (data["ratio"] == ratio)]

                image = _plot_drop_heatmap(
                    ax=axes[row, col],
                    data=subset,
                    datasets=datasets,
                    metric=metric,
                    limit=limit,
                    title=(f"Retention {ratio:.2f} — {mode.title()} — {label}"),
                    ylabel="Partner dataset",
                    show_max=True,
                )

            fig.colorbar(
                image,
                ax=axes[start:end, col],
                orientation="horizontal",
                fraction=0.05,
                pad=0.02,
                label=f"Additional degradation — {label}",
            )

        for mode_idx, mode in enumerate(modes):
            row = start + mode_idx

            subset = data[(data["mode"] == mode) & (data["ratio"] == ratio)]

            xlim, ylim = scatter_limits[ratio]

            _plot_cross_joint_scatter(
                ax=axes[row, 2],
                data=subset,
                datasets=datasets,
                dataset_colors=dataset_colors,
                ratio=ratio,
                mode=mode,
                xlim=xlim,
                ylim=ylim,
            )

    legend_ax = fig.add_subplot(grid[-1, :])
    legend_ax.axis("off")

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=8,
            markerfacecolor=dataset_colors[dataset],
            markeredgecolor="none",
            label=dataset,
        )
        for dataset in datasets
    ]

    legend_ax.legend(
        handles=handles,
        title="Evaluation target",
        loc="center",
        ncol=min(8, len(datasets)),
        frameon=False,
        fontsize=10,
    )

    pdf.savefig(fig)
    plt.close(fig)


def _joint_report(
    summary,
    datasets,
    backbone,
    aggregations,
    path,
):
    """Generate two comparison pages per mode and one page per aggregation method."""
    modes = [mode for mode in ("best", "random") if mode in summary["mode"].unique()]

    cmap = plt.get_cmap("tab10")

    dataset_colors = {dataset: cmap(i % cmap.N) for i, dataset in enumerate(datasets)}

    heatmap_limits = {}
    scatter_limits = {}

    for ratio in COMPRESSION_RATIOS:
        subset = summary[summary["ratio"] == ratio]

        for metric in JOINT_METRICS:
            heatmap_limits[ratio, metric] = subset[metric].abs().max() or 1.0

        scatter_limits[ratio] = (
            _scatter_limits(subset["cross_absolute_drop"]),
            _scatter_limits(subset["joint_absolute_drop"]),
        )

    with PdfPages(path) as pdf:
        _plot_aggregation_comparison(
            pdf=pdf,
            summary=summary,
            backbone=backbone,
            aggregations=aggregations,
            modes=modes,
        )

        for aggregation in aggregations:
            _plot_joint_aggregation(
                pdf=pdf,
                summary=summary,
                backbone=backbone,
                datasets=datasets,
                aggregation=aggregation,
                modes=modes,
                heatmap_limits=heatmap_limits,
                scatter_limits=scatter_limits,
                dataset_colors=dataset_colors,
            )


def evaluate_joint_pair_compression_runs(
    dataset_name_or_group: str = "all",
    backbone_name_or_group: str = "all",
    ft_name_or_group: str = "all",
    aggregation_name_or_group: str = "all",
    mode_name_or_group: str = "best",
    random_seed: int = 0,
):
    """Evaluate joint compression and its relationship to cross compression."""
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

    aggregations = list(
        _resolve_names(
            aggregation_name_or_group,
            AGGREGATION_METHOD_GROUPS,
            AGGREGATION_METHODS,
            "aggregation method",
        )
    )

    if len(datasets) < 2:
        raise ValueError("Joint pair compression requires at least two datasets")

    root = Path(os.getenv("EXPERIMENTS_DIR", "./experiments")).expanduser().resolve()

    output = root / "joint_compression_eval"
    output.mkdir(parents=True, exist_ok=True)

    for backbone in backbones:
        cross = _collect_cross_results(
            root=root,
            backbone=backbone,
            datasets=datasets,
            methods=methods,
            modes=modes,
            random_seed=random_seed,
        )

        raw = _collect_joint_results(
            root=root,
            backbone=backbone,
            cross=cross,
            aggregations=aggregations,
        )

        summary = _summarize_joint_results(raw)

        stem = output / f"{backbone}_joint_pair_compression_results"
        csv_path = Path(f"{stem}.csv")
        pdf_path = Path(f"{stem}.pdf")

        pd.concat([raw, summary], ignore_index=True).to_csv(
            csv_path,
            index=False,
            float_format="%.6f",
        )

        _joint_report(
            summary=summary,
            datasets=datasets,
            backbone=backbone,
            aggregations=aggregations,
            path=pdf_path,
        )

        print(f"Saved: {csv_path}\nSaved: {pdf_path}")

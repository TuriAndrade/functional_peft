"""Shared importance aggregation and low-rank linear algebra."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import floor, isfinite

import torch
import torch.nn as nn

Importance = dict[str, torch.Tensor]
GroupedImportance = dict[str, dict[str, Importance]]


@dataclass
class SVDDecomposition:
    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    scale: torch.Tensor | None = None


class LowRankLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(rank, out_features, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def _importance_keys(importance: GroupedImportance) -> tuple[str, ...]:
    if not importance or any(not groups for groups in importance.values()):
        raise ValueError("importance must contain nonempty model/group dictionaries")
    first = next(iter(next(iter(importance.values())).values()))
    if not first:
        raise ValueError("importance dictionaries cannot be empty")
    keys = tuple(first)
    for groups in importance.values():
        for values in groups.values():
            if set(values) != set(keys):
                raise ValueError(
                    "all model/group estimates must have identical matrix keys"
                )
            for key in keys:
                if values[key].shape != first[key].shape:
                    raise ValueError(f"importance shape mismatch for {key}")
    return keys


def aggregate_avg(importance: GroupedImportance) -> Importance:
    """Equal weight per model, then per group within each model."""
    keys = _importance_keys(importance)
    first = next(iter(next(iter(importance.values())).values()))
    result = {key: torch.zeros_like(first[key]) for key in keys}
    for groups in importance.values():
        weight = 1.0 / (len(importance) * len(groups))
        for values in groups.values():
            for key in keys:
                result[key].add_(values[key], alpha=weight)
    return result


def aggregate_max(importance: GroupedImportance) -> Importance:
    """Elementwise maximum across all model/group pairs."""
    keys = _importance_keys(importance)
    first = next(iter(next(iter(importance.values())).values()))
    result = {key: first[key].clone() for key in keys}
    for groups in importance.values():
        for values in groups.values():
            for key in keys:
                torch.maximum(result[key], values[key], out=result[key])
    return result


AGGREGATIONS: dict[str, Callable[..., Importance]] = {
    "avg": aggregate_avg,
    "max": aggregate_max,
}


def get_aggregation_fn(mode: str) -> Callable[..., Importance]:
    try:
        return AGGREGATIONS[mode]
    except KeyError as exc:
        raise ValueError(
            f"Unknown aggregation mode {mode!r}; choose 'avg' or 'max'"
        ) from exc


def uniform_rank(in_features: int, out_features: int, ratio: float) -> int:
    if not isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    rank = floor(ratio * in_features * out_features / (in_features + out_features))
    if ratio < 1 and rank < 1:
        raise ValueError("ratio is too small: at least one matrix would have rank zero")
    return rank


@torch.no_grad()
def compute_svd(
    weight: torch.Tensor, scale: torch.Tensor | None = None
) -> SVDDecomposition:
    matrix = weight.detach().to(dtype=torch.float32)
    if scale is not None:
        scale = scale.detach().to(device=matrix.device, dtype=matrix.dtype)
        if (
            scale.shape != (matrix.shape[1],)
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError(
                "scale must contain one finite positive value per input feature"
            )
        matrix = matrix * scale.unsqueeze(0)
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    return SVDDecomposition(
        u.cpu(), s.cpu(), vh.cpu(), None if scale is None else scale.cpu()
    )


@torch.no_grad()
def make_low_rank_linear(
    original: nn.Linear, decomposition: SVDDecomposition, rank: int
) -> LowRankLinear:
    if not 1 <= rank <= decomposition.s.numel():
        raise ValueError("invalid factorization rank")
    layer = LowRankLinear(
        original.in_features,
        original.out_features,
        rank,
        bias=original.bias is not None,
        device=original.weight.device,
        dtype=original.weight.dtype,
    )
    singular = decomposition.s[:rank].sqrt()
    left = decomposition.u[:, :rank] * singular
    right = singular[:, None] * decomposition.vh[:rank]
    if decomposition.scale is not None:
        right = right / decomposition.scale[None, :]
    layer.down.weight.copy_(right)
    layer.up.weight.copy_(left)
    if original.bias is not None:
        layer.up.bias.copy_(original.bias)
        layer.up.bias.requires_grad_(original.bias.requires_grad)
    layer.down.weight.requires_grad_(original.weight.requires_grad)
    layer.up.weight.requires_grad_(original.weight.requires_grad)
    layer.train(original.training)
    return layer


def progress(items, verbose: bool, desc: str):
    if not verbose:
        return items
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return items
    return tqdm(items, desc=desc, leave=False)


@contextmanager
def eval_mode(model):
    """Temporarily evaluate a PEFT model and its otherwise skipped backbone."""
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    model.backbone.eval()
    try:
        yield
    finally:
        for module, training in states:
            module.training = training

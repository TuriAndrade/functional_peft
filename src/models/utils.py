"""Compression, calibration, sample weighting and task aggregation utilities."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import floor, isfinite, log
from torch.utils.data import DataLoader, Subset
import torch
import torch.nn as nn
import torch.nn.functional as F


Importance = dict[str, list[torch.Tensor]]


# General utilities
# -----------------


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
    """Evaluate model and its backbone, restoring training flags."""
    modules = list(model.modules())
    states = [module.training for module in modules]

    try:
        model.eval()
        model.backbone.eval()
        yield
    finally:
        for module, training in zip(modules, states):
            module.training = training


# Importance estimation and validation
# ------------------------------------


def clone_importance(importance: Importance) -> Importance:
    return {
        name: [
            value.detach().to(device="cpu", dtype=torch.float32, copy=True)
            for value in values
        ]
        for name, values in importance.items()
    }


def validate_nonnegative_tensor(
    value: torch.Tensor,
    shape: tuple[int, ...],
) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or tuple(value.shape) != shape
        or not torch.isfinite(value).all()
        or (value < 0).any()
    ):
        raise ValueError(f"Expected a finite nonnegative tensor of shape {shape}")


def validate_symmetric_matrix(
    value: torch.Tensor,
    size: int,
) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or value.shape != (size, size)
        or not torch.isfinite(value).all()
        or not torch.allclose(
            value,
            value.mT,
            rtol=1e-5,
            atol=1e-7 * value.abs().amax().item(),
        )
    ):
        raise ValueError(f"Expected a finite symmetric matrix of shape {(size, size)}")


@torch.no_grad()
def accumulate_gram(
    target: torch.Tensor,
    x: torch.Tensor,
) -> None:
    """Accumulate X.T @ X without moving the token matrix off its device."""
    if target.device == x.device:
        target.addmm_(x.mT, x)
    else:
        target.add_((x.mT @ x).to(target.device))


# Low-rank linear algebra
# -----------------------


@dataclass
class SVDScale:
    """Optional diagonal or triangular transformations: left upper, right lower."""

    left: torch.Tensor | None = None
    right: torch.Tensor | None = None


@dataclass
class SVDDecomposition:
    """Unscaled factors and singular values of the transformed weight."""

    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor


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


def uniform_rank(
    in_features: int,
    out_features: int,
    ratio: float,
) -> int:
    if not isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")

    rank = floor(ratio * in_features * out_features / (in_features + out_features))
    if rank < 1:
        raise ValueError("ratio is too small: factorization rank would be zero")

    return rank


@torch.no_grad()
def compute_cholesky(
    matrix: torch.Tensor,
    alpha: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    if not isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("Expected a nonempty square matrix")

    matrix = matrix.detach().double()
    matrix = (matrix + matrix.mT) * 0.5

    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite importance matrix")

    magnitude = matrix.abs().amax()

    if magnitude == 0:
        return torch.eye(
            matrix.shape[0],
            device=matrix.device,
            dtype=torch.float32,
        )

    if alpha:
        mean_diag = matrix.diagonal().mean()
        matrix.mul_(1 - alpha)
        matrix.diagonal().add_(alpha * mean_diag)

    factor, info = torch.linalg.cholesky_ex(matrix)
    factor = factor.float()

    if info.item() != 0 or not torch.isfinite(factor).all():
        device = matrix.device
        matrix = matrix.cpu()

        shift = (-torch.linalg.eigvalsh(matrix)[0]).clamp_min(0) + eps * magnitude.cpu()

        matrix.diagonal().add_(shift)

        factor = torch.linalg.cholesky(matrix).float().to(device)

        if not torch.isfinite(factor).all():
            raise RuntimeError("Nonfinite Cholesky factor after regularization")

    return factor


def _prepare_scale(
    scale: torch.Tensor | None,
    matrix: torch.Tensor,
    size: int,
    upper: bool,
) -> torch.Tensor | None:
    if scale is None:
        return None

    scale = scale.detach().to(
        device=matrix.device,
        dtype=matrix.dtype,
    )

    if not torch.isfinite(scale).all():
        raise ValueError("Nonfinite SVD transformation")

    if scale.shape == (size,):
        if (scale <= 0).any():
            raise ValueError("Diagonal scaling must be positive")

    elif scale.shape == (size, size):
        triangular = scale.triu() if upper else scale.tril()

        if not torch.equal(scale, triangular) or (scale.diagonal() <= 0).any():
            raise ValueError(
                "Expected a triangular transformation with positive diagonal"
            )

    else:
        raise ValueError(f"Invalid SVD transformation shape: {tuple(scale.shape)}")

    return scale


@torch.no_grad()
def compute_svd(
    weight: torch.Tensor,
    scale: SVDScale | None = None,
) -> SVDDecomposition:
    matrix = weight.detach().float()
    m, n = matrix.shape

    left = _prepare_scale(scale.left, matrix, m, True) if scale else None
    right = _prepare_scale(scale.right, matrix, n, False) if scale else None

    with torch.autocast(device_type=matrix.device.type, enabled=False):
        if left is not None:
            matrix = left[:, None] * matrix if left.ndim == 1 else left @ matrix

        if right is not None:
            matrix = matrix * right[None, :] if right.ndim == 1 else matrix @ right

        u, s, vh = torch.linalg.svd(
            matrix,
            full_matrices=False,
        )

        if left is not None:
            u = (
                u / left[:, None]
                if left.ndim == 1
                else torch.linalg.solve_triangular(left, u, upper=True)
            )

        if right is not None:
            vh = (
                vh / right[None, :]
                if right.ndim == 1
                else torch.linalg.solve_triangular(right.mT, vh.mT, upper=True).mT
            )

    return SVDDecomposition(u.cpu(), s.cpu(), vh.cpu())


@torch.inference_mode(False)
@torch.no_grad()
def make_low_rank_linear(
    original: nn.Linear,
    decomposition: SVDDecomposition,
    rank: int,
) -> LowRankLinear:
    if not 1 <= rank <= decomposition.s.numel():
        raise ValueError("Invalid factorization rank")

    layer = LowRankLinear(
        original.in_features,
        original.out_features,
        rank,
        bias=original.bias is not None,
        device=original.weight.device,
        dtype=original.weight.dtype,
    )

    root = decomposition.s[:rank].sqrt()

    layer.up.weight.copy_(decomposition.u[:, :rank] * root)
    layer.down.weight.copy_(root[:, None] * decomposition.vh[:rank])

    if original.bias is not None:
        layer.up.bias.copy_(original.bias)
        layer.up.bias.requires_grad_(original.bias.requires_grad)

    layer.down.weight.requires_grad_(original.weight.requires_grad)
    layer.up.weight.requires_grad_(original.weight.requires_grad)

    layer.train(original.training)

    return layer


# Classification scores and sample weighting
# ------------------------------------------


def _split_logits(
    logits: torch.Tensor,
    y_true: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate target logits from competing logits."""
    indices = y_true[:, None]

    target = logits.gather(1, indices).squeeze(1)
    others = logits.scatter(1, indices, float("-inf"))

    return target, others


def compute_log_odds(
    logits: torch.Tensor,
    y_true: torch.Tensor,
) -> torch.Tensor:
    """Compute correct-class log-odds against all competing classes."""
    target, others = _split_logits(logits, y_true)

    return target - others.logsumexp(dim=1)


def compute_margin(
    logits: torch.Tensor,
    y_true: torch.Tensor,
) -> torch.Tensor:
    """Compute the signed margin against the strongest competitor."""
    target, others = _split_logits(logits, y_true)

    return target - others.amax(dim=1)


def _validate_gamma(gamma: float) -> None:
    if not isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")


def uniform_weight(
    logits: torch.Tensor,
    y_true: torch.Tensor,
) -> torch.Tensor:
    """Assign equal weight to all samples."""
    return logits.new_ones(logits.shape[:1])


def error_weight(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Prioritize samples with low correct-class probability."""
    _validate_gamma(gamma)

    log_odds = compute_log_odds(logits, y_true)

    return torch.sigmoid(-log_odds).pow(gamma)


def confidence_weight(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Prioritize samples with high correct-class probability."""
    _validate_gamma(gamma)

    log_odds = compute_log_odds(logits, y_true)

    return torch.sigmoid(log_odds).pow(gamma)


def margin_weight(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Prioritize samples with large positive classification margins."""
    _validate_gamma(gamma)

    margin = compute_margin(logits, y_true)

    return torch.sigmoid(gamma * margin)


def boundary_weight(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    gamma: float = 1.0,
    rho: float = 1.0,
) -> torch.Tensor:
    """Prioritize samples near the boundary with optional asymmetry."""
    _validate_gamma(gamma)

    if not isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")

    margin = compute_margin(logits, y_true)
    correct = logits.argmax(dim=1) == y_true

    weights = torch.exp(-gamma * margin.abs())

    return weights * torch.where(correct, 1.0, rho)


def get_sample_weight_fn(name: str) -> Callable:
    """Return a sample weighting function by name."""
    functions = {
        "uniform": uniform_weight,
        "error": error_weight,
        "confidence": confidence_weight,
        "margin": margin_weight,
        "boundary": boundary_weight,
    }

    if name not in functions:
        raise ValueError(
            f"Unknown sample weighting function {name!r}. "
            f"Available functions: {', '.join(functions)}"
        )

    return functions[name]


# Task importance aggregation
# ---------------------------


@dataclass
class AggregationContext:
    backbone: nn.Module
    models: list
    calibration_loaders: list
    task_model_indices: list
    compressor_cls: type
    compression_config: dict
    device: str
    compress: Callable

    @property
    def task_models(self):
        return [self.models[i] for i in self.task_model_indices]


@torch.no_grad()
def _prepare_importance_factor(value, device, normalize):
    value = value.detach().to(device, dtype=torch.float32)
    is_matrix = (
        value.ndim == 2
        and value.shape[0] == value.shape[1]
        and torch.allclose(value, value.mT, rtol=1e-5, atol=1e-7)
    )
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite importance")

    if is_matrix:
        value = (value + value.mT) * 0.5
        scale = value.trace()
    else:
        if (value < 0).any():
            raise ValueError("Negative elementwise importance")
        scale = value.sum()

    if normalize:
        if scale > 0:
            value = value / scale
        elif torch.count_nonzero(value):
            raise ValueError("Invalid importance normalization")
        # Zero importance remains zero.

    return value, is_matrix


class PowerAggregator:
    """Cache the factor-wise power mean of task importances."""

    @torch.no_grad()
    def __init__(self, importances, context, power=1, normalize=True):
        if not isfinite(power) or power < 1:
            raise ValueError("power must be finite and at least 1")

        sums = {}
        matrix_types = {}
        count = 0

        # Stream task importances, keeping only their running power sums.
        for importance in importances:
            if count == 0:
                sums = {name: [] for name in importance}
                matrix_types = {name: [] for name in importance}
            elif importance.keys() != sums.keys():
                raise ValueError("Task importance keys must match")

            for name, values in importance.items():
                if count and len(values) != len(sums[name]):
                    raise ValueError(f"Importance factor counts differ for {name}")

                for i, value in enumerate(values):
                    value, is_matrix = _prepare_importance_factor(
                        value, context.device, normalize
                    )

                    if power != 1:
                        value = self._power(value, power, is_matrix)

                    if count == 0:
                        sums[name].append(value.clone())
                        matrix_types[name].append(is_matrix)
                    else:
                        if (
                            sums[name][i].shape != value.shape
                            or matrix_types[name][i] != is_matrix
                        ):
                            raise ValueError(
                                f"Incompatible importance factors for {name}"
                            )
                        sums[name][i].add_(value)
            count += 1

        if count == 0:
            raise ValueError("At least one task importance is required")

        # Apply the inverse power to the arithmetic mean of the powers.
        for name, values in sums.items():
            for i, value in enumerate(values):
                value.div_(count)
                if power != 1:
                    values[i] = self._power(value, 1 / power, matrix_types[name][i])
        self.importance = sums

    @staticmethod
    def _power(value, exponent, is_matrix):
        if not is_matrix:
            return value.pow(exponent)
        value = (value + value.mT) * 0.5
        if exponent >= 1 and float(exponent).is_integer():
            result = torch.linalg.matrix_power(value, int(exponent))
        else:
            eigenvalues, eigenvectors = torch.linalg.eigh(value)
            result = (
                eigenvectors * eigenvalues.clamp_min(0).pow(exponent)
            ) @ eigenvectors.mT
        return (result + result.mT) * 0.5

    def __call__(self, ratio):
        return self.importance


def _weighted_mean(importances, weights, device):
    """Aggregate matching tensor trees; FACTS factors are averaged separately."""

    def combine(values):
        first = values[0]
        if isinstance(first, dict):
            return {key: combine([value[key] for value in values]) for key in first}
        if isinstance(first, list):
            return [combine([value[i] for value in values]) for i in range(len(first))]
        if isinstance(first, tuple):
            return tuple(
                combine([value[i] for value in values]) for i in range(len(first))
            )
        if not isinstance(first, torch.Tensor):
            raise TypeError(f"Unsupported importance value: {type(first)}")
        result = torch.zeros_like(first, device=device)
        for value, weight in zip(values, weights):
            result.add_(value.to(device), alpha=float(weight))
        return result

    return combine(importances)


def _to_cpu(value):
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value.detach().cpu()


# Compression feedback
# --------------------


@torch.no_grad()
def _effective_weight(module, reference, chunk_size=128):
    """Recover the effective weight of a compressed affine module."""
    if isinstance(module, LowRankLinear):
        return module.up.weight.detach().float() @ module.down.weight.detach().float()

    weight = getattr(module, "weight", None)

    if isinstance(weight, torch.Tensor) and weight.shape == reference.shape:
        return weight.detach().to(reference).float()

    device, dtype = reference.device, reference.dtype
    n_out, n_in = reference.shape

    bias = module(torch.zeros(1, n_in, device=device, dtype=dtype))
    result = torch.empty(n_out, n_in, device=device, dtype=torch.float32)

    for start in range(0, n_in, chunk_size):
        stop = min(start + chunk_size, n_in)
        basis = torch.zeros(stop - start, n_in, device=device, dtype=dtype)
        rows = torch.arange(stop - start, device=device)
        basis[rows, rows + start] = 1
        result[:, start:stop] = (module(basis) - bias).T.float()

    return result


class Feedback:
    """Base class for absolute and relative compression feedback."""

    def __init__(self, n_tasks, relative=True, eps=1e-12):
        self.n_tasks = n_tasks
        self.relative = relative
        self.eps = eps
        self.normalizers = None

    def _scores(self, backbone, models, indices):
        raise NotImplementedError

    @torch.no_grad()
    def __call__(self, backbone, models, task_indices=None):
        indices = (
            list(range(self.n_tasks)) if task_indices is None else list(task_indices)
        )

        scores = self._scores(backbone, models, indices)

        if self.relative:
            scores = scores / self.normalizers[indices]

        return scores


class ReconstructionFeedback(Feedback):
    """Quadratic reconstruction error."""

    def __init__(
        self,
        context,
        importances,
        geometry,
        relative=True,
        eps=1e-12,
    ):
        super().__init__(len(importances), relative, eps)

        if geometry not in {"row", "column", "row_column"}:
            raise ValueError("Invalid reconstruction geometry")

        self.context = context
        self.importances = importances
        self.geometry = geometry
        self.names = tuple(importances[0])

        if relative:
            self.normalizers = self._scores(
                None, None, list(range(self.n_tasks))
            ).clamp_min(eps)

    @torch.no_grad()
    def _scores(self, backbone, models, indices):
        scores = torch.zeros(
            len(indices),
            dtype=torch.float64,
            device=self.context.device,
        )

        for name in self.names:
            weight = self.context.backbone.get_submodule(name).weight.detach()
            delta = weight.float()

            if backbone is not None:
                layer = backbone.get_submodule(name)
                delta = delta - _effective_weight(layer, weight)

            for j, task in enumerate(indices):
                factors = [factor.to(delta) for factor in self.importances[task][name]]

                if self.geometry == "row":
                    (row,) = factors
                    error = ((row @ delta) * delta).sum()

                elif self.geometry == "column":
                    (column,) = factors
                    error = ((delta @ column) * delta).sum()

                else:
                    row, column = factors
                    error = ((row @ delta @ column) * delta).sum()

                scores[j] += error.double().clamp_min(0)

        return scores.cpu()


class FunctionalFeedback(Feedback):
    """Loss or accuracy evaluated on fixed, device-cached calibration subsets."""

    def __init__(
        self,
        context,
        metric="loss",
        n_feedback_samples=None,
        feedback_seed=0,
        eps=1e-12,
    ):
        super().__init__(
            len(context.calibration_loaders),
            relative=False,
            eps=eps,
        )

        if metric not in ("loss", "acc"):
            raise ValueError("metric must be 'loss' or 'acc'")

        if n_feedback_samples is not None and n_feedback_samples < 1:
            raise ValueError("n_feedback_samples must be positive or None")

        self.context = context
        self.metric = metric
        self.batches = []

        generator = torch.Generator().manual_seed(feedback_seed)

        for loader in context.calibration_loaders:
            # Respect the original calibration partition and sampler.
            indices = sorted(
                {int(index) for batch in loader.batch_sampler for index in batch}
            )

            if not indices:
                raise ValueError("Empty calibration loader")

            if n_feedback_samples is not None:
                permutation = torch.randperm(
                    len(indices),
                    generator=generator,
                )[:n_feedback_samples]

                indices = [indices[i] for i in permutation.tolist()]

            # Load and preprocess each feedback sample only once.
            feedback_loader = DataLoader(
                Subset(loader.dataset, indices),
                batch_size=loader.batch_size,
                shuffle=False,
                num_workers=loader.num_workers,
                collate_fn=loader.collate_fn,
                pin_memory=loader.pin_memory,
                persistent_workers=False,
                drop_last=False,
            )

            # Cache batches on the evaluation device for all DRO iterations.
            batches = [
                (
                    inputs.to(context.device, non_blocking=True),
                    targets.to(context.device, non_blocking=True),
                )
                for inputs, targets in feedback_loader
            ]

            self.batches.append(batches)

    @torch.inference_mode()
    def _scores(self, backbone, models, indices):
        scores = []

        for i in indices:
            model = models[self.context.task_model_indices[i]]

            total = torch.zeros(
                (),
                device=self.context.device,
                dtype=torch.float64,
            )
            count = 0

            with eval_mode(model):
                for inputs, targets in self.batches[i]:
                    logits = model(inputs)

                    if self.metric == "loss":
                        total += F.cross_entropy(
                            logits,
                            targets,
                            reduction="sum",
                        ).double()

                    else:
                        total += (logits.argmax(dim=1) == targets).sum()

                    count += targets.shape[0]

            scores.append(total / count)

        return torch.stack(scores).cpu()


# Adaptive task aggregation
# -------------------------


def _normalize_functional_importances(importances):
    # Functional feedback has no exact quadratic equivalent.
    # Preserve factor-wise importance normalization.
    return [
        {
            name: [
                _prepare_importance_factor(value, "cpu", True)[0] for value in values
            ]
            for name, values in importance.items()
        }
        for importance in importances
    ]


def _single_task_scores(context, feedback, importances, ratio):
    """Evaluate each task under its independently compressed backbone."""
    scores = []

    for i, importance in enumerate(importances):
        importance = _weighted_mean(
            [importance],
            [1.0],
            context.device,
        )

        backbone, models = context.compress(
            ratio,
            importance,
            task_index=i,
        )

        scores.append(feedback(backbone, models, [i]).item())

        del backbone, models, importance

    return torch.tensor(scores, dtype=torch.float64)


class DROAggregator:
    """Minimax task reweighting using Hedge or AdaHedge."""

    def __init__(
        self,
        importances,
        context,
        iterations=10,
        eta=None,
        feedback="reconstruction",
        regret=True,
        relative=True,
        geometry=None,
        normalize=True,
        n_feedback_samples=None,
        feedback_seed=0,
        patience=None,
        metric="loss",
        baseline="single",
    ):
        if iterations < 1:
            raise ValueError("iterations must be positive")

        if eta is not None and (not isfinite(eta) or eta <= 0):
            raise ValueError("eta must be finite and positive or None")

        if patience is not None and (not isinstance(patience, int) or patience < 1):
            raise ValueError("patience must be a positive integer or None")

        if baseline not in ("single", "original"):
            raise ValueError("baseline must be 'single' or 'original'")

        self.context = context
        self.importances = [_to_cpu(importance) for importance in importances]

        if not self.importances:
            raise ValueError("At least one task importance is required")

        self.iterations = iterations
        self.eta = eta
        self.regret = regret
        self.relative = relative
        self.patience = patience
        self.baseline = baseline

        self.cache = {}
        self.history = {}
        self.references = {}
        self.original_reference = None

        if feedback == "reconstruction":
            self.feedback = ReconstructionFeedback(
                context,
                self.importances,
                geometry,
                relative=relative,
            )

        elif feedback == "loss":
            self.feedback = FunctionalFeedback(
                context,
                metric=metric,
                n_feedback_samples=n_feedback_samples,
                feedback_seed=feedback_seed,
            )

        else:
            raise ValueError(f"Unknown DRO feedback: {feedback}")

        if self.feedback.n_tasks != len(self.importances):
            raise ValueError("Feedback and importance task counts differ")

        self.aggregation_importances = self._prepare_importances(
            feedback, geometry, normalize
        )

    def _prepare_importances(self, feedback, geometry, normalize):
        """Prepare importance factors consistently with the feedback."""
        if not normalize:
            return self.importances

        if feedback == "reconstruction":
            if not self.relative:
                return self.importances

            # Normalize each task's complete reconstruction geometry.
            exponent = 0.5 if geometry == "row_column" else 1.0

            return [
                {
                    name: [value / float(normalizer) ** exponent for value in values]
                    for name, values in importance.items()
                }
                for importance, normalizer in zip(
                    self.importances,
                    self.feedback.normalizers,
                )
            ]

        return _normalize_functional_importances(self.importances)

    def _single_reference(self, ratio):
        return _single_task_scores(self.context, self.feedback, self.importances, ratio)

    def _get_reference(self, ratio):
        """Compute the reference required for regret and normalization."""
        if isinstance(self.feedback, ReconstructionFeedback):
            # Reconstruction feedback handles its own normalization.
            return self._single_reference(ratio) if self.regret else None

        if not self.regret and not self.relative:
            return None

        if self.baseline == "single":
            return self._single_reference(ratio)

        # Original model performance is independent of the retention ratio.
        if self.original_reference is None:
            self.original_reference = self.feedback(
                self.context.backbone,
                self.context.models,
            )

        return self.original_reference

    def _compute_scores(self, backbone, models, reference):
        """Convert feedback into per-task costs for Hedge."""
        scores = self.feedback(backbone, models)

        if isinstance(self.feedback, ReconstructionFeedback):
            return scores - reference if self.regret else scores

        accuracy = self.feedback.metric == "acc"

        if self.regret:
            scores = reference - scores if accuracy else scores - reference

        elif accuracy:
            scores = 1.0 - scores

        if self.relative:
            scores = scores / reference.clamp_min(self.feedback.eps)

        return scores

    @staticmethod
    def _get_weights(cumulative_scores, eta):
        """Compute Hedge weights, including the infinite-rate limit."""
        if eta is None:
            leaders = cumulative_scores == cumulative_scores.max()
            return leaders.double() / leaders.sum()

        return (eta * cumulative_scores).softmax(dim=0)

    @staticmethod
    def _mixability_gap(cumulative_scores, scores, weights, eta):
        """Compute the AdaHedge mixability gap."""
        centered = scores - torch.dot(weights, scores)

        if eta is None:
            gap = (cumulative_scores + centered).max() - cumulative_scores.max()

        else:
            log_weights = (eta * cumulative_scores).log_softmax(dim=0)

            gap = (
                torch.logsumexp(
                    log_weights + eta * centered,
                    dim=0,
                )
                / eta
            )

        return gap.clamp_min(0).item()

    def __call__(self, ratio):
        if ratio in self.cache:
            return _weighted_mean(
                self.aggregation_importances,
                self.cache[ratio],
                self.context.device,
            )

        n = len(self.importances)
        cumulative_scores = torch.zeros(n, dtype=torch.float64)
        cumulative_gap = 0.0

        reference = self._get_reference(ratio)

        if reference is not None and not torch.isfinite(reference).all():
            raise RuntimeError("Nonfinite DRO reference")

        self.references[ratio] = reference

        best_weights = None
        best_score = float("inf")
        no_improvement = 0
        history = []

        for iteration in range(self.iterations):
            eta = self.eta

            if eta is None and cumulative_gap > 0 and n > 1:
                eta = log(n) / cumulative_gap

            weights = self._get_weights(cumulative_scores, eta)

            importance = _weighted_mean(
                self.aggregation_importances,
                weights,
                self.context.device,
            )

            backbone, models = self.context.compress(ratio, importance)

            scores = self._compute_scores(
                backbone,
                models,
                reference,
            )

            del backbone, models, importance

            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite DRO feedback")

            worst = scores.max().item()

            if worst < best_score:
                best_score = worst
                best_weights = weights.clone()
                no_improvement = 0
            else:
                no_improvement += 1

            centered_scores = scores - scores.max()

            gap = None

            if self.eta is None:
                gap = self._mixability_gap(
                    cumulative_scores,
                    centered_scores,
                    weights,
                    eta,
                )

                cumulative_gap += gap

            cumulative_scores += centered_scores
            cumulative_scores -= cumulative_scores.max()

            history.append(
                {
                    "weights": weights.tolist(),
                    "scores": scores.tolist(),
                    "max_score": worst,
                    "eta": eta,
                    "mixability_gap": gap,
                }
            )

            eta_str = "inf" if eta is None else f"{eta:.6g}"

            print(
                f"DRO ratio={ratio:g}, "
                f"iteration={iteration + 1}: "
                f"max score={worst:.6g}, "
                f"best score={best_score:.6g}, "
                f"eta={eta_str}",
                flush=True,
            )

            if self.patience is not None and no_improvement >= self.patience:
                print(
                    f"DRO ratio={ratio:g}: early stopping at iteration {iteration + 1}",
                    flush=True,
                )
                break

        self.cache[ratio] = best_weights
        self.history[ratio] = history

        return _weighted_mean(
            self.aggregation_importances,
            best_weights,
            self.context.device,
        )

    def diagnostics(self, ratio):
        reference = self.references[ratio]

        return {
            "weights": self.cache[ratio].tolist(),
            "reference": reference.tolist() if reference is not None else None,
            "iterations": self.history[ratio],
        }


class ERMAggregator:
    """Minimize mean calibration risk over task weights with SPSA and Adam.

    Each ratio starts from uniform weights and evaluates two perturbations
    per step. Only the best evaluated weights are returned. No gradients
    through the compressor or task models are required.
    """

    def __init__(
        self,
        importances,
        context,
        iterations=24,
        lr=0.1,
        perturbation=0.1,
        metric="loss",
        baseline="single",
        relative=True,
        normalize=True,
        n_feedback_samples=None,
        feedback_seed=0,
        seed=0,
        patience=None,
    ):
        if type(iterations) is not int or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("patience must be a positive integer or None")
        for name, value in (("lr", lr), ("perturbation", perturbation)):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if baseline not in ("single", "original"):
            raise ValueError("baseline must be 'single' or 'original'")

        self.context = context
        self.iterations = iterations
        self.lr = lr
        self.perturbation = perturbation
        self.baseline = baseline
        self.relative = relative
        self.seed = seed
        self.patience = patience

        self.importances = [_to_cpu(value) for value in importances]
        if not self.importances or len(self.importances) != len(
            context.calibration_loaders
        ):
            raise ValueError("Expected one importance per task and at least one task")
        self.aggregation_importances = (
            _normalize_functional_importances(self.importances)
            if normalize
            else self.importances
        )
        self.feedback = FunctionalFeedback(
            context,
            metric=metric,
            n_feedback_samples=n_feedback_samples,
            feedback_seed=feedback_seed,
        )
        self.cache = {}
        self.references = {}
        self.original_reference = None
        self.history = {}

    def _get_reference(self, ratio):
        if not self.relative:
            return None
        if self.baseline == "single":
            return _single_task_scores(
                self.context, self.feedback, self.importances, ratio
            )
        if self.original_reference is None:
            self.original_reference = self.feedback(
                self.context.backbone, self.context.models
            )
        return self.original_reference

    def _evaluate(self, ratio, weights, reference):
        importance = _weighted_mean(
            self.aggregation_importances, weights, self.context.device
        )
        backbone, models = self.context.compress(ratio, importance)
        values = self.feedback(backbone, models)
        accuracy = self.feedback.metric == "acc"
        if reference is None:
            scores = 1.0 - values if accuracy else values
        else:
            delta = reference - values if accuracy else values - reference
            scores = delta / reference.clamp_min(self.feedback.eps)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Nonfinite ERM feedback")
        return scores

    @torch.no_grad()
    def _search(self, ratio):
        n = len(self.importances)
        reference = self._get_reference(ratio)
        if reference is not None and not torch.isfinite(reference).all():
            raise RuntimeError("Nonfinite ERM reference")

        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        logits = torch.zeros(n, dtype=torch.float64, device="cpu")
        history = []

        def evaluate(candidate, step, direction):
            weights = candidate.softmax(dim=0)
            scores = self._evaluate(ratio, weights, reference)
            risk = scores.mean().item()
            history.append(
                {
                    "step": step,
                    "direction": direction,
                    "weights": weights.tolist(),
                    "scores": scores.tolist(),
                    "avg_score": risk,
                    "max_score": scores.max().item(),
                }
            )
            return risk, weights

        best_score, best_weights = evaluate(logits, 0, "uniform")
        optimizer = torch.optim.Adam([logits], lr=self.lr)
        stale = 0
        for step in range(1, self.iterations + 1):
            if n == 1:
                break
            # A constant shift of all logits has no effect on softmax.
            # Redraw those directions instead of spending two compressions.
            while True:
                delta = torch.empty_like(logits).bernoulli_(0.5, generator=generator)
                delta.mul_(2).sub_(1)
                if delta.min() != delta.max():
                    break

            shift = self.perturbation * delta
            plus = evaluate(logits + shift, step, "plus")
            minus = evaluate(logits - shift, step, "minus")
            score, weights = min(plus, minus, key=lambda pair: pair[0])
            if score < best_score:
                best_score, best_weights = score, weights
                stale = 0
            else:
                stale += 1

            print(
                f"ERM ratio={ratio:g}, step={step}, "
                f"mean risk (+/-)={plus[0]:.6g}/{minus[0]:.6g}, "
                f"best={best_score:.6g}",
                flush=True,
            )
            if self.patience is not None and stale >= self.patience:
                break

            # Restore the expectation of the original Rademacher estimator
            # after conditioning on a nonconstant direction. Overwrite the
            # entire gradient each step. Adam only updates the task logits.
            scale = (1.0 - 2.0 ** (1 - n)) / (2.0 * self.perturbation)
            logits.grad = delta * ((plus[0] - minus[0]) * scale)
            optimizer.step()

        self.cache[ratio] = best_weights
        self.references[ratio] = reference
        self.history[ratio] = history

    def __call__(self, ratio):
        if ratio not in self.cache:
            self._search(ratio)
        return _weighted_mean(
            self.aggregation_importances, self.cache[ratio], self.context.device
        )

    def diagnostics(self, ratio):
        reference = self.references[ratio]
        return {
            "weights": self.cache[ratio].tolist(),
            "reference": reference.tolist() if reference is not None else None,
            "iterations": self.history[ratio],
            "n_evaluations": len(self.history[ratio]),
        }


AGGREGATORS = {
    "power": PowerAggregator,
    "dro": DROAggregator,
    "erm": ERMAggregator,
}

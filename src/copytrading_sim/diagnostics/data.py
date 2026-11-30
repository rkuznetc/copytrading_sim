"""Fixed worlds and efficiently sampled, whole-slate choice observations.

Models receive only ``ObservedChoices``. Probabilities and generating utilities
are evaluator diagnostics, never training targets. Domain formulas and random
distributions match the existing simulator; vectorised sampling deliberately
does not promise bit-for-bit equality with its older pandas loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from copytrading_sim.config import resolve_config
from copytrading_sim.randomness import make_rng
from copytrading_sim.simulator.compatibility import compute_compatibility
from copytrading_sim.simulator.copy_decision import (
    HORIZON_TO_LIQUIDITY_LOCK,
    LIQUIDITY_NEED_TO_SCORE,
)
from copytrading_sim.simulator.strategy_generator import generate_strategies
from copytrading_sim.simulator.user_generator import generate_users


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(value: Any, name: str, *, positive: bool = False,
            nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    value = float(value)
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def _integer_array(value: Any, ndim: int, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or (array.size and array.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a {ndim}-dimensional integer array")
    return np.ascontiguousarray(array, dtype=np.int64)


def _selector(value: Any) -> Any:
    return [value] if isinstance(value, Integral) else value


@dataclass
class ObservedChoices:
    """One row per slate; ``chosen == K`` denotes the no-copy option.

    User and item IDs are zero-based indices in the parent world. A subset may
    contain only some of those IDs; it must not renumber them.
    """

    users: np.ndarray
    items: np.ndarray
    chosen: np.ndarray

    def __post_init__(self) -> None:
        self.users = _integer_array(self.users, 1, "users")
        self.items = _integer_array(self.items, 2, "items")
        self.chosen = _integer_array(self.chosen, 1, "chosen")
        if self.items.shape[0] != self.size or self.chosen.shape != (self.size,):
            raise ValueError("Observed arrays must have the same number of slates")
        if self.items.shape[1] < 1:
            raise ValueError("A slate must contain at least one item")
        if np.any(self.users < 0) or np.any(self.items < 0):
            raise ValueError("User and item indices must be non-negative")
        if np.any(self.chosen < 0) or np.any(self.chosen > self.items.shape[1]):
            raise ValueError("chosen must index a shown item or the no-copy option K")
        if np.any(np.diff(np.sort(self.items, axis=1), axis=1) == 0):
            raise ValueError("A slate cannot repeat an item")

    @property
    def size(self) -> int:
        return len(self.users)

    def subset(self, mask_or_indices: Any) -> ObservedChoices:
        selected = _selector(mask_or_indices)
        return ObservedChoices(
            self.users[selected], self.items[selected], self.chosen[selected],
        )


@dataclass
class DiagnosticLog:
    observed: ObservedChoices
    probabilities: np.ndarray
    utilities: np.ndarray
    timestamps: np.ndarray
    slate_ids: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n, k = self.observed.items.shape
        self.probabilities = np.asarray(self.probabilities, dtype=float)
        self.utilities = np.asarray(self.utilities, dtype=float)
        self.timestamps = _integer_array(self.timestamps, 1, "timestamps")
        if self.probabilities.shape != (n, k + 1) or self.utilities.shape != (n, k):
            raise ValueError("Diagnostic probabilities/utilities must align with complete slates")
        if self.timestamps.shape != (n,):
            raise ValueError("timestamps must contain one value per slate")
        if (not np.all(np.isfinite(self.probabilities))
                or np.any(self.probabilities < 0)
                or not np.allclose(self.probabilities.sum(axis=1), 1, atol=1e-8, rtol=0)):
            raise ValueError("Each slate's probabilities must be finite, nonnegative and sum to one")
        if not np.all(np.isfinite(self.utilities)):
            raise ValueError("Utilities must be finite")
        if self.slate_ids is not None:
            self.slate_ids = np.asarray(self.slate_ids)
            if self.slate_ids.shape != (n,):
                raise ValueError("slate_ids must contain one value per slate")

    @property
    def size(self) -> int:
        return self.observed.size

    def subset(self, mask_or_indices: Any) -> DiagnosticLog:
        selected = _selector(mask_or_indices)
        observed = self.observed.subset(selected)
        return DiagnosticLog(
            observed, self.probabilities[selected], self.utilities[selected],
            self.timestamps[selected],
            None if self.slate_ids is None else self.slate_ids[selected],
            {**self.metadata, "subset_size": observed.size},
        )


@dataclass
class World:
    users: pd.DataFrame
    strategies: pd.DataFrame
    compatibility: np.ndarray
    utility: np.ndarray
    logging_scores: np.ndarray
    config: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for table, column in ((self.users, "user_id"), (self.strategies, "strategy_id")):
            if column not in table or not np.array_equal(table[column], np.arange(len(table))):
                raise ValueError(f"World {column} must be ordered, contiguous, zero-based IDs")
        for name in ("compatibility", "utility", "logging_scores"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (self.n_users, self.n_items) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite users-by-items matrix")
            setattr(self, name, value)

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.strategies)


def _config(seed: int, n_users: int, n_items: int) -> dict[str, Any]:
    return resolve_config({
        "project": {"name": "copytrading_simulator", "version": "0.1.0"},
        "random": {"seed": seed},
        "simulation": {
            "n_users": n_users, "n_strategies": n_items,
            "exposures_per_user": 1, "slate_size": min(5, n_items),
        },
        "output": {"dir": "artifacts/diagnostics", "format": "csv"},
    })


def make_domain_world(seed: int, n_users: int, n_items: int) -> World:
    """Use the original generators, named RNG streams and default coefficients."""
    config = _config(seed, n_users, n_items)
    users = generate_users(config, make_rng(seed, "users"))
    strategies = generate_strategies(config, make_rng(seed, "strategies"))
    pairs = compute_compatibility(users, strategies, config["compatibility"]["weights"])
    compatibility = pairs.pivot(
        index="user_id", columns="strategy_id", values="compatibility_score",
    ).to_numpy()
    social = users["social_sensitivity"].to_numpy()[:, None]
    popularity = strategies["popularity_score"].to_numpy()[None, :]
    drawdown = strategies["max_drawdown_proxy"].to_numpy()[None, :]
    returns = strategies["return_proxy"].to_numpy()[None, :]
    need = users["liquidity_need"].map(LIQUIDITY_NEED_TO_SCORE).to_numpy()[:, None]
    lock = strategies["horizon_type"].map(HORIZON_TO_LIQUIDITY_LOCK).to_numpy()[None, :]
    liquidity = np.clip(.5 * need * lock + .5 * need * drawdown, 0, 1)
    params = config["copy_decision"]
    # Store the unperturbed expression: clipping occurs AFTER Gaussian noise,
    # exactly as in _compute_decision_scores of the original simulator.
    utility = (
        params["compatibility_weight"] * compatibility
        + params["social_popularity_weight"] * social * popularity
        + params["return_weight"] * returns
        - params["drawdown_penalty_weight"] * drawdown
        - params["liquidity_penalty_weight"] * liquidity
    )
    exposure = config["exposure_policy"]
    logging = (
        exposure["compatibility_weight"] * compatibility
        + exposure["popularity_weight"] * popularity
        + exposure["social_popularity_weight"] * social * popularity
    )
    return World(users, strategies, compatibility, utility, logging, config, {
        "kind": "domain", "clip_behavior": True, "clip_logging": True,
        "formula_source": "original generators and resolved default parameters",
    })


def make_control_world(seed: int, n_users: int, n_items: int, factors: int = 3) -> World:
    """Planted low-rank preferences with no explicit shared popularity offset.

    Double-centred latent factors give zero row/column means of utility. Its
    standard deviation is 0.3; utility remains unbounded and is NOT clipped.
    Nonlinear choice probabilities may still produce unequal marginal item
    frequencies; centring is not a guarantee of uniform observed popularity.
    Compatibility is only an affine diagnostic rescaling, not financial truth.
    """
    _integer(n_users, "n_users", 2)
    _integer(n_items, "n_items", 2)
    _integer(factors, "factors", 1)
    config = _config(seed, n_users, n_items)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(41,)))
    user_factors = rng.normal(size=(n_users, factors))
    item_factors = rng.normal(size=(n_items, factors))
    user_factors -= user_factors.mean(axis=0)
    item_factors -= item_factors.mean(axis=0)
    utility = user_factors @ item_factors.T
    utility *= .3 / utility.std()
    compatibility = .5 + .5 * utility / np.abs(utility).max()
    users = pd.DataFrame({"user_id": np.arange(n_users), "user_type": "control"})
    strategies = pd.DataFrame({
        "strategy_id": np.arange(n_items), "strategy_type": "control",
        "popularity_score": np.zeros(n_items),
    })
    # The primary control uses uniform exposure. If mixed is requested, its
    # only systematic component is .65 * compatibility: popularity is zero.
    logging = config["exposure_policy"]["compatibility_weight"] * compatibility
    return World(users, strategies, compatibility, utility, logging, config, {
        "kind": "control", "clip_behavior": False, "clip_logging": True,
        "planted_factors": factors, "utility_std": .3,
        "compatibility_definition": "global affine rescaling of latent utility",
        "public_popularity": "constant zero",
    })


def _row_softmax(values: np.ndarray, temperature: float) -> np.ndarray:
    shifted = (values - values.max(axis=1, keepdims=True)) / temperature
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def _categorical(probabilities: np.ndarray, draws: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=1)
    cumulative[:, -1] = 1.0
    return np.sum(cumulative <= draws[:, None], axis=1).astype(np.int64)


def sample_logs(
    world: World, n_steps: int, slate_size: int, policy: str = "uniform", *,
    seed: int, temperature: float = .25, noise_std: float = .04,
    no_copy_bias: float = .35, start_step: int = 0,
) -> DiagnosticLog:
    """Sample a fixed world in time-major order, with one slate/user/step.

    Mixed exposure draws fresh Gaussian score noise ONCE per slate, clips it,
    then samples sequential softmax without replacement at the original logging
    temperature (default .25). Behavioural ``temperature`` is independent.

    Independent streams make same-seed shorter histories exact prefixes of
    longer ones when K and other arguments are fixed. Train/validation/test
    should use independently specified seeds. ``start_step`` only labels time;
    it does not advance RNGs, so it must not be used to continue an RNG stream.
    """
    n_steps = _integer(n_steps, "n_steps")
    slate_size = _integer(slate_size, "slate_size", 1)
    start_step = _integer(start_step, "start_step")
    seed = _integer(seed, "seed")
    if slate_size > world.n_items:
        raise ValueError("slate_size cannot exceed the catalogue size")
    if policy not in {"uniform", "mixed"}:
        raise ValueError("policy must be 'uniform' or 'mixed'")
    temperature = _number(temperature, "temperature", positive=True)
    noise_std = _number(noise_std, "noise_std", nonnegative=True)
    no_copy_bias = _number(no_copy_bias, "no_copy_bias")
    exposure = world.config["exposure_policy"]
    logging_temperature = _number(exposure["temperature"], "logging temperature", positive=True)
    logging_noise = _number(exposure["noise_std"], "logging noise", nonnegative=True)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(
        seed, spawn_key=(51,),
    ).spawn(4)]
    exposure_noise, exposure_choice, behavior_noise, choice_rng = streams
    users = np.tile(np.arange(world.n_users, dtype=np.int64), n_steps)
    timestamps = np.repeat(np.arange(start_step, start_step + n_steps), world.n_users)
    n = len(users)
    if policy == "uniform":
        weights = np.ones((n, world.n_items))
    else:
        scores = world.logging_scores[users] + exposure_noise.normal(
            0, logging_noise, size=(n, world.n_items),
        )
        if world.metadata.get("clip_logging", True):
            scores = np.clip(scores, 0, 1)
        weights = _row_softmax(scores, logging_temperature)
    # All position draws are allocated row-wise so the RNG prefix does not
    # depend on how many total slates will subsequently be generated.
    position_draws = exposure_choice.random((n, slate_size))
    items = np.empty((n, slate_size), dtype=np.int64)
    rows = np.arange(n)
    for position in range(slate_size):
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        selected = _categorical(probabilities, position_draws[:, position])
        items[:, position] = selected
        weights[rows, selected] = 0
    del weights
    noises = behavior_noise.normal(0, noise_std, size=(n, slate_size + 1))
    utilities = world.utility[users[:, None], items] + noises[:, :-1]
    if world.metadata.get("clip_behavior", True):
        utilities = np.clip(utilities, 0, 1)
    scores = np.column_stack((utilities, no_copy_bias + noises[:, -1]))
    probabilities = _row_softmax(scores, temperature)
    chosen = _categorical(probabilities, choice_rng.random(n))
    return DiagnosticLog(
        ObservedChoices(users, items, chosen), probabilities, utilities, timestamps,
        metadata={
            "world_kind": world.metadata.get("kind", "unspecified"),
            "rng_scheme": "diagnostic-seedsequence-pcg64-v1",
            "policy": policy, "seed": seed, "n_steps": n_steps,
            "start_step": start_step, "slate_size": slate_size,
            "temperature": temperature, "noise_std": noise_std, "no_copy_bias": no_copy_bias,
            "clip_behavior": world.metadata.get("clip_behavior", True),
            "logging_temperature": logging_temperature, "logging_noise_std": logging_noise,
            "clip_logging": world.metadata.get("clip_logging", True),
            "logging_noise_active": policy == "mixed",
        },
    )


def from_legacy_decisions(
    frame: pd.DataFrame, *, step_min: int | None = None, step_max: int | None = None,
) -> DiagnosticLog:
    """Read complete original CSV slates; step_min inclusive, step_max exclusive."""
    required = {
        "slate_id", "user_id", "strategy_id", "timestamp_step", "position",
        "copied", "copy_probability", "no_copy_probability", "decision_score",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing legacy columns: {sorted(missing)}")
    frame = frame.copy()
    if step_min is not None:
        frame = frame[frame["timestamp_step"] >= step_min]
    if step_max is not None:
        frame = frame[frame["timestamp_step"] < step_max]
    if frame.empty:
        raise ValueError("Legacy selection contains no slates")
    frame = frame.sort_values(["timestamp_step", "user_id", "slate_id", "position"])
    sizes = frame.groupby("slate_id").size()
    if sizes.nunique() != 1:
        raise ValueError("Legacy logs must have one common slate size")
    k = int(sizes.iloc[0])
    n = len(sizes)
    items = frame["strategy_id"].to_numpy().reshape(n, k)
    users = frame["user_id"].to_numpy().reshape(n, k)
    timestamps = frame["timestamp_step"].to_numpy().reshape(n, k)
    slate_ids = frame["slate_id"].to_numpy().reshape(n, k)
    positions = frame["position"].to_numpy().reshape(n, k)
    if (np.any(users != users[:, :1]) or np.any(timestamps != timestamps[:, :1])
            or np.any(slate_ids != slate_ids[:, :1])
            or not np.array_equal(positions, np.tile(np.arange(1, k + 1), (n, 1)))):
        raise ValueError("Legacy slates are incomplete or internally inconsistent")
    copied = frame["copied"].to_numpy().reshape(n, k)
    if not np.all(np.isin(copied, [0, 1])) or np.any(copied.sum(axis=1) > 1):
        raise ValueError("Legacy slates must have zero or one copied strategy")
    no_copy = frame["no_copy_probability"].to_numpy().reshape(n, k)
    if not np.allclose(no_copy, no_copy[:, :1], rtol=0, atol=1e-10):
        raise ValueError("A slate's no-copy probability must be constant")
    chosen = np.where(copied.sum(axis=1) == 1, copied.argmax(axis=1), k)
    probabilities = np.column_stack((
        frame["copy_probability"].to_numpy().reshape(n, k), no_copy[:, 0],
    ))
    return DiagnosticLog(
        ObservedChoices(users[:, 0], items, chosen), probabilities,
        frame["decision_score"].to_numpy().reshape(n, k), timestamps[:, 0], slate_ids[:, 0],
        {"source": "legacy_decisions", "step_min": step_min, "step_max": step_max},
    )

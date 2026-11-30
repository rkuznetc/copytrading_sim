"""Diagnostic evaluation with separate ranking, behaviour and probability targets.

Truth in ``DiagnosticLog`` and ``World`` is used only here, never as an observed
training feature.  A realised positive-slate cohort and an all-slate cohort are
reported separately; their expected metrics must not be silently interchanged.
All summaries average within a user first and then across users.

The arguments follow the lightweight diagnostics data protocol and deliberately
do not import its concrete dataclasses.  This also makes independent metric
checks possible without a generator or a trained model.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def analytical_random_ndcg(slate_size: int, k: int = 3) -> float:
    """Exact mean single-positive NDCG for a uniform random slate permutation.

    The one-item case has no ranking problem and returns NaN, consistently with
    the evaluator.  ``k`` is capped at the number of shown items.
    """
    size = _positive_integer(slate_size, "slate_size")
    k = _positive_integer(k, "k")
    if size == 1:
        return float("nan")
    return float(np.sum(1.0 / np.log2(np.arange(2, min(k, size) + 2))) / size)


def _probabilities(values: Any, shape: tuple[int, int] | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or (shape is not None and values.shape != shape):
        raise ValueError("Choice probabilities must have shape (n_slates, slate_size + 1)")
    if (not np.all(np.isfinite(values)) or np.any(values < 0)
            or not np.allclose(values.sum(axis=1), 1.0, rtol=1e-8, atol=1e-10)):
        raise ValueError("Choice probabilities must be finite, nonnegative and sum to one")
    return values


def choice_upper_bound(probabilities: np.ndarray, k: int = 3,
                       conditional: bool = True) -> np.ndarray:
    """Best expected NDCG within each fixed shown list, given true probabilities.

    The final probability column is no-copy.  ``conditional=True`` conditions
    on a copy occurring in that list; otherwise no-copy contributes zero. This
    is an omniscient behavioural reference, not the compatibility oracle.
    """
    p = _probabilities(probabilities)
    k = _positive_integer(k, "k")
    size = p.shape[1] - 1
    if size == 1:
        return np.full(len(p), np.nan)
    item_p = p[:, :size]
    if conditional:
        total = item_p.sum(axis=1, keepdims=True)
        item_p = np.divide(item_p, total, out=np.full_like(item_p, np.nan), where=total > 0)
    discount = 1.0 / np.log2(np.arange(2, min(k, size) + 2))
    return np.sort(item_p, axis=1)[:, ::-1][:, :len(discount)] @ discount


def _integer_array(values: Any, name: str, ndim: int) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != ndim or not np.issubdtype(result.dtype, np.integer):
        raise ValueError(f"{name} must be a {ndim}-dimensional integer array")
    return result.astype(np.int64, copy=False)


def _inputs(log: Any, world: Any) -> tuple[np.ndarray, ...]:
    users = _integer_array(log.observed.users, "users", 1)
    items = _integer_array(log.observed.items, "items", 2)
    chosen = _integer_array(log.observed.chosen, "chosen", 1)
    if items.shape[0] != len(users) or len(chosen) != len(users) or items.shape[1] < 1:
        raise ValueError("Observed user, item and chosen arrays have inconsistent shapes")
    compatibility = np.asarray(world.compatibility, dtype=float)
    utility = np.asarray(world.utility, dtype=float)
    if (compatibility.ndim != 2 or 0 in compatibility.shape
            or utility.shape != compatibility.shape):
        raise ValueError("World compatibility and utility must be matching nonempty matrices")
    if (not np.all(np.isfinite(compatibility)) or np.any(compatibility < 0)
            or not np.all(np.isfinite(utility))):
        raise ValueError("World arrays must be finite and compatibility nonnegative")
    if (np.any(users < 0) or np.any(users >= len(compatibility)) or np.any(items < 0)
            or np.any(items >= compatibility.shape[1])):
        raise ValueError("Observed identifiers are outside the world matrices")
    if np.any(chosen < 0) or np.any(chosen > items.shape[1]):
        raise ValueError("chosen must be a slate position, with slate_size denoting no-copy")
    if items.shape[1] > 1 and np.any(np.diff(np.sort(items, axis=1), axis=1) == 0):
        raise ValueError("A shown list cannot contain duplicate items")
    probabilities = _probabilities(log.probabilities, (len(users), items.shape[1] + 1))
    return users, items, chosen, probabilities, compatibility, utility


def _rank(scores: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
    """Descending score, with ascending catalogue identifier breaking all ties."""
    return np.lexsort((np.broadcast_to(item_ids, scores.shape), -scores), axis=1)


def scores_to_choice_probabilities(scores: np.ndarray, log: Any, *,
                                   temperature: float = 1.0,
                                   outside_score: float | np.ndarray = 0.0) -> np.ndarray:
    """Explicitly interpret scores as slate-choice logits and append no-copy.

    This conversion is a modelling assumption. A pointwise Bernoulli logit is
    not automatically a calibrated multinomial choice logit. Callers deciding
    to use this assumption must label it accordingly in reports.
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    scores = np.asarray(scores, dtype=float)
    users = np.asarray(log.observed.users)
    items = np.asarray(log.observed.items)
    item_scores = scores[users[:, None], items]
    outside = np.broadcast_to(np.asarray(outside_score, dtype=float), (len(users),))
    logits = np.column_stack((item_scores, outside)) / temperature
    if not np.all(np.isfinite(logits)):
        raise ValueError("Scores used for probabilities must be finite")
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def _entropy(probabilities: np.ndarray) -> np.ndarray:
    terms = np.zeros_like(probabilities)
    np.log(probabilities, out=terms, where=probabilities > 0)
    return -(probabilities * terms).sum(axis=1)


def _mean_by_user(values: np.ndarray, users: np.ndarray, n_users: int) -> np.ndarray:
    valid = np.isfinite(values)
    totals = np.bincount(users[valid], weights=values[valid], minlength=n_users)
    counts = np.bincount(users[valid], minlength=n_users)
    return np.divide(totals, counts, out=np.full(n_users, np.nan), where=counts > 0)


def _evaluate_orders(catalog_order: np.ndarray, slate_order: np.ndarray, log: Any,
                     world: Any, k: int, catalog_k: int,
                     choice_probabilities: np.ndarray | None,
                     *, random_expectation: bool = False) -> tuple[dict[str, float], pd.DataFrame]:
    users, items, chosen, p, compatibility, utility = _inputs(log, world)
    n_users, n_items = compatibility.shape
    size = items.shape[1]
    k = _positive_integer(k, "k")
    catalog_k = _positive_integer(catalog_k, "catalog_k")
    actual_k, actual_catalog_k = min(k, size), min(catalog_k, n_items)
    positive = chosen < size
    copy_probability = p[:, :size].sum(axis=1)
    conditional_p = np.divide(p[:, :size], copy_probability[:, None],
                              out=np.full((len(users), size), np.nan),
                              where=copy_probability[:, None] > 0)
    nan_rows = np.full(len(users), np.nan)
    row_metrics: dict[str, np.ndarray] = {
        "expected_copy_rate": copy_probability,
        "realized_copy_rate": positive.astype(float),
        "true_chosen_probability": p[np.arange(len(users)), chosen],
        "response_entropy": _entropy(p) / np.log(size + 1),
        "choice_nll": nan_rows.copy(),
        "choice_expected_nll": nan_rows.copy(),
        "predicted_chosen_probability": nan_rows.copy(),
    }
    positive_conditional_probability = nan_rows.copy()
    positive_conditional_probability[positive] = conditional_p[
        np.flatnonzero(positive), chosen[positive]]
    row_metrics["true_chosen_conditional_probability"] = positive_conditional_probability

    if choice_probabilities is not None:
        predicted = _probabilities(choice_probabilities, p.shape)
        log_predicted = np.log(np.clip(predicted, 1e-15, 1.0))
        row_metrics["choice_nll"] = -log_predicted[np.arange(len(users)), chosen]
        row_metrics["choice_expected_nll"] = -(p * log_predicted).sum(axis=1)
        row_metrics["predicted_chosen_probability"] = predicted[np.arange(len(users)), chosen]

    suffix = f"ndcg{k}"
    metric_pairs = ((suffix, actual_k), ("hr1", 1))
    for metric_name, cutoff in metric_pairs:
        if size == 1:
            realised = expected_conditional = expected_joint = oracle_conditional = nan_rows.copy()
            oracle_joint = nan_rows.copy()
        else:
            discount = (1.0 / np.log2(np.arange(2, cutoff + 2))
                        if metric_name.startswith("ndcg") else np.ones(1))
            # Sorting the original positions allows chosen labels to stay fixed.
            selected = slate_order[:, :cutoff]
            hits = (selected == chosen[:, None]) * discount
            realised = np.where(positive, hits.sum(axis=1), np.nan)
            expected_conditional = np.take_along_axis(conditional_p, selected, axis=1) @ discount
            expected_joint = np.take_along_axis(p[:, :size], selected, axis=1) @ discount
            oracle_conditional = np.sort(conditional_p, axis=1)[:, ::-1][:, :cutoff] @ discount
            oracle_joint = np.sort(p[:, :size], axis=1)[:, ::-1][:, :cutoff] @ discount
            if random_expectation:
                baseline = float(discount.sum() / size)
                expected_conditional = np.where(copy_probability > 0, baseline, np.nan)
                expected_joint = copy_probability * baseline

        row_metrics[f"choice_{metric_name}"] = realised
        row_metrics[f"expected_choice_{metric_name}"] = np.where(
            positive, expected_conditional, np.nan)
        row_metrics[f"conditional_allslates_{metric_name}"] = expected_conditional
        row_metrics[f"expected_allslates_{metric_name}"] = expected_joint
        row_metrics[f"oracle_expected_choice_{metric_name}"] = np.where(
            positive, oracle_conditional, np.nan)
        row_metrics[f"oracle_conditional_allslates_{metric_name}"] = oracle_conditional
        row_metrics[f"oracle_expected_allslates_{metric_name}"] = oracle_joint
        row_metrics[f"expected_choice_gap_{metric_name}"] = np.where(
            positive, np.maximum(0.0, oracle_conditional - expected_conditional), np.nan)
        row_metrics[f"expected_allslates_gap_{metric_name}"] = np.maximum(
            0.0, oracle_joint - expected_joint)

    row_metrics["choice_entropy"] = (_entropy(conditional_p) / np.log(size)
                                     if size > 1 else nan_rows.copy())
    row_metrics["analytical_random_ndcg"] = np.full(len(users), analytical_random_ndcg(size, k))
    row_metrics["analytical_random_hr1"] = np.full(len(users), 1.0 / size if size > 1 else np.nan)
    per_user = pd.DataFrame({
        "user_id": np.arange(n_users),
        "n_slates": np.bincount(users, minlength=n_users),
        "n_positive_slates": np.bincount(users[positive], minlength=n_users),
    })
    for name, values in row_metrics.items():
        per_user[name] = _mean_by_user(values, users, n_users)

    selected_catalog = catalog_order[:, :actual_catalog_k]
    selected_c = np.take_along_axis(compatibility, selected_catalog, axis=1)
    selected_u = np.take_along_axis(utility, selected_catalog, axis=1)
    ideal_c = np.sort(compatibility, axis=1)[:, ::-1][:, :actual_catalog_k]
    ideal_u = np.sort(utility, axis=1)[:, ::-1][:, :actual_catalog_k]
    discount = 1.0 / np.log2(np.arange(2, actual_catalog_k + 2))
    c_mean = selected_c.mean(axis=1)
    u_mean = selected_u.mean(axis=1)
    dcg = selected_c @ discount
    if random_expectation:
        c_mean = compatibility.mean(axis=1)
        u_mean = utility.mean(axis=1)
        dcg = c_mean * discount.sum()
    idcg = ideal_c @ discount
    # An all-zero compatibility row has no relevant item and no defined NDCG.
    ndcg = np.divide(dcg, idcg, out=np.full(n_users, np.nan), where=idcg > 0)
    catalog_metrics = {
        f"compatibility_at_{catalog_k}": c_mean,
        f"compatibility_ndcg_at_{catalog_k}": ndcg,
        f"compatibility_regret_at_{catalog_k}": np.maximum(0.0, ideal_c.mean(axis=1) - c_mean),
        f"utility_at_{catalog_k}": u_mean,
        f"utility_regret_at_{catalog_k}": np.maximum(0.0, ideal_u.mean(axis=1) - u_mean),
    }
    for name, values in catalog_metrics.items():
        per_user[name] = values
    metric_names = [*row_metrics, *catalog_metrics]
    macro = {name: float(per_user[name].mean()) for name in metric_names}
    macro.update({
        "n_users": n_users,
        "n_users_with_slates": int(np.count_nonzero(per_user.n_slates)),
        "n_positive_users": int(np.count_nonzero(per_user.n_positive_slates)),
        "n_slates": len(users),
        "n_positive_slates": int(positive.sum()),
    })
    return macro, per_user


def evaluate_scores(scores: np.ndarray, log: Any, world: Any, k: int = 3,
                    catalog_k: int = 10, *,
                    choice_probabilities: np.ndarray | None = None
                    ) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate a fixed user-by-item score matrix without fitting or sampling.

    ``expected_choice_*`` uses exactly the realised-positive cohort used by
    ``choice_*``; ``expected_allslates_*`` is an unconditional expectation and
    gives zero gain to no-copy. ``conditional_allslates_*`` averages conditional
    choice expectations over *all* requests. NLL is defined only when the caller
    supplies an explicit joint prediction including the no-copy alternative.

    All ranking metrics within a one-item slate are NaN. Catalogue metrics and
    probability losses remain meaningful. Catalogue cutoffs larger than the
    catalogue are capped; column names retain the requested cutoff.
    """
    users, items, _, _, compatibility, _ = _inputs(log, world)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != compatibility.shape or not np.all(np.isfinite(scores)):
        raise ValueError("scores must be a finite user-by-item matrix matching the world")
    catalog_order = _rank(scores, np.arange(scores.shape[1]))
    slate_order = _rank(scores[users[:, None], items], items)
    return _evaluate_orders(catalog_order, slate_order, log, world, k, catalog_k,
                            choice_probabilities)


def evaluate_random(log: Any, world: Any, seed: int, k: int = 3,
                    catalog_k: int = 10) -> tuple[dict[str, float], pd.DataFrame]:
    """Uniform random ordering: sampled realised, exact expected metrics.

    Realised slate ranks use independent per-user/time random streams and are
    invariant to log row order and the input order of items inside a slate.
    Expected ranking and catalogue metrics are analytical, avoiding avoidable
    Monte Carlo uncertainty. Random ranking alone does not define a calibrated
    prediction of copying or refusal, so its NLL columns remain NaN.
    """
    users, items, _, _, compatibility, _ = _inputs(log, world)
    timestamps = _integer_array(log.timestamps, "timestamps", 1)
    if len(timestamps) != len(users) or np.any(timestamps < 0):
        raise ValueError("timestamps must contain one nonnegative value per slate")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    catalog_order = np.broadcast_to(np.arange(compatibility.shape[1]), compatibility.shape)
    slate_order = np.empty_like(items)
    for row, (user, timestamp) in enumerate(zip(users, timestamps)):
        # The namespace separates these draws from generation and model streams.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 5903, int(user), int(timestamp)]))
        canonical = np.argsort(items[row], kind="stable")
        slate_order[row] = canonical[rng.permutation(items.shape[1])]
    return _evaluate_orders(catalog_order, slate_order, log, world, k, catalog_k,
                            None, random_expectation=True)

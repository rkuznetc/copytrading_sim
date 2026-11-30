"""Re-evaluate saved first-comparison artifacts without generating logs or fitting.

The original catalogue rankings are read from disk. Original stochastic slate
rankings are reconstructed using the original policies and per-request RNGs;
their realised metrics must reproduce the saved results before the audit is
accepted. New probability-based diagnostics therefore concern the SAME world,
test cohort, and recommendations, rather than a newly sampled experiment.

Example::

    python -m copytrading_sim.diagnostics.legacy --input artifacts/old/standard \
        --output artifacts/diagnostics/legacy
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd
import yaml

from copytrading_sim.baselines.oracle_proxy import OracleCompatibilityScorer
from copytrading_sim.baselines.popularity_policy import PopularityScorer
from copytrading_sim.baselines.random_policy import RandomPolicy
from copytrading_sim.diagnostics.data import World, from_legacy_decisions, make_domain_world
from copytrading_sim.diagnostics.evaluation import _evaluate_orders, evaluate_scores
from copytrading_sim.models.mf import LogisticMF
from copytrading_sim.policies.base import ScorePolicy
from copytrading_sim.policies.mixed import MixedLoggingPolicy
from copytrading_sim.simulator.environment import request_rng


ORIGINAL_METHODS = (
    "random", "popularity_public", "popularity_train", "compatibility_oracle",
    "mixed_logger", "mf",
)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _world_from_saved(folder: Path, seed: int) -> tuple[World, dict[str, pd.DataFrame]]:
    tables = {name: pd.read_csv(folder / "dataset" / "tables" / f"{name}.csv")
              for name in ("users", "strategies", "compatibility")}
    users = tables["users"].sort_values("user_id").reset_index(drop=True)
    strategies = tables["strategies"].sort_values("strategy_id").reset_index(drop=True)
    regenerated = make_domain_world(seed, len(users), len(strategies))
    # CSV round trips need a numerical tolerance, not a fresh model of the world.
    pd.testing.assert_frame_equal(users, regenerated.users, check_dtype=False,
                                  check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(strategies, regenerated.strategies, check_dtype=False,
                                  check_exact=False, rtol=1e-12, atol=1e-12)
    compatibility = tables["compatibility"].pivot(
        index="user_id", columns="strategy_id", values="compatibility_score",
    ).reindex(index=users.user_id, columns=strategies.strategy_id).to_numpy()
    np.testing.assert_allclose(compatibility, regenerated.compatibility, rtol=0, atol=1e-12)
    config = yaml.safe_load((folder / "dataset" / "config.resolved.yaml").read_text())
    for section in ("compatibility", "copy_decision", "exposure_policy"):
        if config[section] != regenerated.config[section]:
            raise ValueError(f"Saved {section} does not match the supported original formulas")
    world = World(users, strategies, compatibility, regenerated.utility,
                  regenerated.logging_scores, config,
                  {"source": "saved original CSVs; regenerated deterministic formulas verified",
                   "seed": seed, "regenerated_world_matches": True})
    return world, tables


def _policy(name: str, world: World, tables: dict[str, pd.DataFrame],
            train: pd.DataFrame, model: LogisticMF):
    if name == "random":
        return RandomPolicy()
    if name == "popularity_public":
        return ScorePolicy(PopularityScorer.from_public_catalog(world.strategies), name)
    if name == "popularity_train":
        # Only observed copying counts, as in the original comparator.
        scorer = PopularityScorer.from_training(
            train[["user_id", "strategy_id", "copied"]], world.strategies.strategy_id.to_numpy())
        return ScorePolicy(scorer, name)
    if name == "compatibility_oracle":
        return ScorePolicy(OracleCompatibilityScorer(tables["compatibility"]), name)
    if name == "mixed_logger":
        return MixedLoggingPolicy(world.users, world.strategies, tables["compatibility"],
                                  world.config["exposure_policy"])
    if name == "mf":
        return ScorePolicy(model, name)
    raise ValueError(f"Unknown legacy method {name}")


def _catalog_order(path: Path, world: World) -> np.ndarray:
    ranking = pd.read_csv(path).sort_values(["user_id", "rank"])
    expected = world.n_users * 10
    if len(ranking) != expected or not np.array_equal(
            ranking["rank"].to_numpy(), np.tile(np.arange(1, 11), world.n_users)):
        raise ValueError("Legacy audit expects a saved top-ten catalogue ranking for every user")
    if not np.array_equal(ranking.user_id.to_numpy(), np.repeat(np.arange(world.n_users), 10)):
        raise ValueError("Catalogue ranking users do not match the saved world")
    top = ranking.strategy_id.to_numpy().reshape(world.n_users, 10)
    order = np.empty((world.n_users, world.n_items), dtype=np.int64)
    ids = np.arange(world.n_items)
    for user in range(world.n_users):
        if len(np.unique(top[user])) != 10:
            raise ValueError("Duplicate item in a saved catalogue ranking")
        order[user] = np.concatenate((top[user], ids[~np.isin(ids, top[user])]))
    return order


def _original_slate_order(policy: Any, log: Any, seed: int) -> np.ndarray:
    order = np.empty_like(log.observed.items)
    size = order.shape[1]
    if size <= 3:
        raise ValueError("This audit reproduces the original top-three, five-item evaluation")
    for row, (user, timestamp) in enumerate(zip(log.observed.users, log.timestamps)):
        items = log.observed.items[row]
        canonical = np.argsort(items, kind="stable")
        result = policy.select(int(user), items[canonical], 3,
                               request_rng(seed, 202, int(user), int(timestamp)))
        chosen = canonical[result.indices]
        remaining = canonical[~np.isin(canonical, chosen)]
        order[row] = np.concatenate((chosen, remaining))
    return order


def _macro_rows(values: np.ndarray, users: np.ndarray) -> float:
    return float(pd.DataFrame({"user": users, "value": values})
                 .groupby("user")["value"].mean().mean())


def _model_evidence(model: LogisticMF, train: pd.DataFrame, log: Any, seed: int
                    ) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    # Constructor only: never call fit, generate an epoch, or select a new model.
    initial = LogisticMF(model.user_ids, model.strategy_ids, model.config, seed=model.seed)
    train_rate = float(train.copied.mean())
    initial.params["b0"][0] = np.log(train_rate / (1 - train_rate))
    parameter_rows = []
    exact_initial = True
    for name, array in model.params.items():
        delta = array - initial.params[name]
        same = bool(np.allclose(delta, 0, rtol=0, atol=1e-13))
        exact_initial &= same
        parameter_rows.append({
            "seed": seed, "parameter": name,
            "saved_norm": float(np.linalg.norm(array)),
            "initial_norm": float(np.linalg.norm(initial.params[name])),
            "max_abs_change": float(np.abs(delta).max()),
            "matches_initialization": same,
        })
    scores = np.vstack([model.score(int(u), model.strategy_ids) for u in model.user_ids])
    observed = log.observed
    logits = scores[observed.users[:, None], observed.items]
    labels = np.zeros_like(logits)
    positive = observed.chosen < logits.shape[1]
    labels[np.flatnonzero(positive), observed.chosen[positive]] = 1
    actual_bce = (np.logaddexp(0, logits) - labels * logits).mean(axis=1)
    expected_bce = (np.logaddexp(0, logits) - log.probabilities[:, :-1] * logits).mean(axis=1)
    evidence = {
        "seed": seed, "best_epoch": int(model.best_epoch),
        "model_seed": model.seed, "saved_checkpoint_matches_initialization": exact_initial,
        "user_factor_norm": float(np.linalg.norm(model.params["P"])),
        "item_factor_norm": float(np.linalg.norm(model.params["Q"])),
        "user_bias_norm": float(np.linalg.norm(model.params["bu"])),
        "item_bias_norm": float(np.linalg.norm(model.params["bi"])),
        "global_bias": float(model.params["b0"][0]),
        "interaction_score_std": float((model.params["P"] @ model.params["Q"].T).std()),
        "pointwise_test_bce": _macro_rows(actual_bce, observed.users),
        "pointwise_expected_test_bce": _macro_rows(expected_bce, observed.users),
        "train_item_copy_rate": train_rate,
    }
    return evidence, parameter_rows, scores


def _world_evidence(seed: int, decisions: pd.DataFrame, train: pd.DataFrame,
                    test: pd.DataFrame, log: Any, model_evidence: dict[str, Any]) -> dict[str, Any]:
    size = log.observed.items.shape[1]
    conditional = log.probabilities[:, :-1] / log.probabilities[:, :-1].sum(axis=1, keepdims=True)
    entropy = -(conditional * np.log(np.clip(conditional, 1e-15, 1))).sum(axis=1) / np.log(size)
    positives_per_user = train.groupby("user_id").copied.sum()
    pair_counts = train.groupby(["user_id", "strategy_id"]).size()
    return {
        "seed": seed, "regenerated_world_matches": True,
        "n_users": int(decisions.user_id.nunique()),
        "n_items": int(decisions.strategy_id.nunique()), "slate_size": size,
        "train_rows": len(train), "train_slates": int(train.slate_id.nunique()),
        "train_copy_events": int(train.copied.sum()),
        "train_positive_events_per_user_mean": float(positives_per_user.mean()),
        "train_positive_events_per_user_min": int(positives_per_user.min()),
        "train_positive_events_per_user_max": int(positives_per_user.max()),
        "train_distinct_user_item_pairs": len(pair_counts),
        "train_observations_per_observed_pair_mean": float(pair_counts.mean()),
        "test_rows": len(test), "test_slates": log.size,
        "test_positive_slates": int((log.observed.chosen < size).sum()),
        "expected_copy_rate": _macro_rows(1 - log.probabilities[:, -1], log.observed.users),
        "conditional_choice_entropy": _macro_rows(entropy, log.observed.users),
        "maximum_conditional_choice_probability": _macro_rows(conditional.max(axis=1),
                                                               log.observed.users),
        "within_slate_utility_std_mean": float(log.utilities.std(axis=1).mean()),
        "within_slate_utility_range_mean": float(np.ptp(log.utilities, axis=1).mean()),
        "best_epoch": model_evidence["best_epoch"],
        "saved_checkpoint_matches_initialization":
            model_evidence["saved_checkpoint_matches_initialization"],
    }


def audit_legacy_results(input_root: str | Path, output_dir: str | Path) -> Path:
    """Write an immutable-input audit; fail if original metrics cannot be reproduced.

    This supports the original standard experiment's five-item slates and
    catalogue cutoff ten. The saved manifest determines train/test membership.
    Returned path contains separate original metrics, re-evaluated metrics,
    initialization evidence, reproduction checks and a hashed input manifest.
    """
    source, output = Path(input_root).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output == source or source in output.parents:
        raise ValueError("Audit output must not be inside the original artifact directory")
    seed_folders = sorted(source.glob("seed_*"), key=lambda p: int(p.name.removeprefix("seed_")))
    if not seed_folders:
        raise ValueError("No seed_* result folders found")
    original = pd.read_csv(source / "metrics_per_seed.csv")
    metric_rows, users_rows, world_rows, model_rows, parameter_rows, checks = [], [], [], [], [], []
    input_paths: set[Path] = {source / "metrics_per_seed.csv"}
    for folder in seed_folders:
        seed = int(folder.name.removeprefix("seed_"))
        world, tables = _world_from_saved(folder, seed)
        if world.n_items < 10:
            raise ValueError("Original standard audit requires at least ten catalogue items")
        data_path = folder / "dataset" / "tables" / "copy_decisions.csv"
        decisions = pd.read_csv(data_path)
        split_path = folder / "split_manifest.csv"
        split = pd.read_csv(split_path)
        if split.slate_id.duplicated().any():
            raise ValueError("Split manifest repeats a slate")
        annotated = decisions.merge(split[["slate_id", "split"]], on="slate_id",
                                     how="left", validate="many_to_one")
        if annotated["split"].isna().any():
            raise ValueError("A saved slate is missing from the original split manifest")
        train = annotated[annotated["split"].eq("train")]
        test = annotated[annotated["split"].eq("test")]
        log = from_legacy_decisions(test)
        if log.observed.items.shape[1] != 5:
            raise ValueError("This audit expects the original five-item lists")
        model = LogisticMF.load(folder / "mf.npz")
        if (not np.array_equal(model.user_ids, np.arange(world.n_users))
                or not np.array_equal(model.strategy_ids, np.arange(world.n_items))):
            raise ValueError("Saved MF identifiers do not match the world")
        model_info, parameters, _ = _model_evidence(model, train, log, seed)
        model_rows.append(model_info)
        parameter_rows.extend(parameters)
        world_rows.append(_world_evidence(seed, decisions, train, test, log, model_info))
        saved_mf_summary = json.loads((folder / "mf_summary.json").read_text())
        np.testing.assert_allclose(model_info["pointwise_test_bce"], saved_mf_summary["test_bce"],
                                   rtol=0, atol=1e-12)
        if saved_mf_summary["best_epoch"] != model.best_epoch:
            raise ValueError("Saved MF summary and checkpoint disagree about best epoch")
        original_orders = {}
        for method in ORIGINAL_METHODS:
            catalog_path = folder / method / "catalog_recommendations.csv"
            catalog_order = _catalog_order(catalog_path, world)
            slate_order = _original_slate_order(_policy(method, world, tables, train, model), log, seed)
            original_orders[method] = catalog_order, slate_order
            macro, per_user = _evaluate_orders(catalog_order, slate_order, log, world, 3, 10, None)
            # Exact old-vs-new realised metrics guard against changed random keys,
            # cohort definitions, tie breaking, or an accidental policy substitution.
            mapping = {
                "choice_ndcg3": ("heldout_choice", 3, "ndcg_at_k"),
                "choice_hr1": ("heldout_choice", 1, "hit_rate_at_k"),
                "compatibility_at_10": ("catalog", 10, "compatibility_at_k"),
                "compatibility_ndcg_at_10": ("catalog", 10, "compatibility_ndcg_at_k"),
                "compatibility_regret_at_10": ("catalog", 10, "oracle_regret_at_k"),
            }
            for audited_name, (protocol, cutoff, old_name) in mapping.items():
                row = original[(original.seed == seed) & (original.method == method)
                               & (original.protocol == protocol) & (original.k == cutoff)
                               & (original.metric == old_name)]
                if len(row) != 1:
                    raise ValueError(f"Missing unique original metric {seed}/{method}/{old_name}")
                expected = float(row.value.iloc[0])
                actual = macro[audited_name]
                difference = actual - expected
                checks.append({"seed": seed, "method": method, "metric": audited_name,
                               "original": expected, "audited": actual,
                               "difference": difference, "matches": bool(abs(difference) < 1e-12)})
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12,
                                           err_msg=f"Legacy reproduction failed: {seed}/{method}/{old_name}")
            if method == "mf":
                macro["pointwise_test_bce"] = model_info["pointwise_test_bce"]
                macro["pointwise_expected_test_bce"] = model_info["pointwise_expected_test_bce"]
            metric_rows.append({"seed": seed, "method": method,
                                "protocol": "reproduced_original", **macro})
            users_rows.append(per_user.assign(seed=seed, method=method,
                                              protocol="reproduced_original"))
            input_paths.add(catalog_path)

        # Same random realised ranks, but analytically integrate the random policy
        # for expected within-list and full-catalogue metrics.
        macro, per_user = _evaluate_orders(*original_orders["random"], log, world, 3, 10, None,
                                           random_expectation=True)
        metric_rows.append({"seed": seed, "method": "random_analytical",
                            "protocol": "analytical_reference", **macro})
        users_rows.append(per_user.assign(seed=seed, method="random_analytical",
                                          protocol="analytical_reference"))

        macro, per_user = evaluate_scores(world.utility, log, world)
        metric_rows.append({"seed": seed, "method": "noise_free_utility_oracle",
                            "protocol": "privileged_diagnostic", **macro})
        users_rows.append(per_user.assign(seed=seed, method="noise_free_utility_oracle",
                                          protocol="privileged_diagnostic"))

        # Privileged true probabilities also reveal each request's Gaussian
        # shock. This ceiling is unavailable to a model at recommendation time.
        slate_oracle = np.lexsort((log.observed.items, -log.probabilities[:, :-1]), axis=1)
        catalog_placeholder = np.argsort(-world.utility, axis=1, kind="stable")
        macro, per_user = _evaluate_orders(catalog_placeholder, slate_oracle, log, world,
                                           3, 10, log.probabilities)
        for name in [c for c in per_user if c.startswith(("compatibility_", "utility_"))]:
            per_user[name] = np.nan
            macro[name] = np.nan
        metric_rows.append({"seed": seed, "method": "omniscient_realized_choice_oracle",
                            "protocol": "privileged_diagnostic", **macro})
        users_rows.append(per_user.assign(seed=seed, method="omniscient_realized_choice_oracle",
                                          protocol="privileged_diagnostic"))
        input_paths.update({data_path, split_path, folder / "mf.npz", folder / "mf_summary.json",
                            folder / "dataset" / "config.resolved.yaml"})
        input_paths.update(folder / "dataset" / "tables" / f"{name}.csv" for name in tables)

    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output / "legacy_metrics_per_seed.csv", index=False, float_format="%.17g")
    pd.concat(users_rows, ignore_index=True).to_csv(output / "legacy_per_user.csv", index=False,
                                                   float_format="%.17g")
    numeric = [name for name in metrics.select_dtypes(include="number") if name != "seed"]
    aggregate = metrics.melt(id_vars=["seed", "method", "protocol"], value_vars=numeric,
                              var_name="metric", value_name="value")
    aggregate = aggregate.groupby(["method", "protocol", "metric"]).value.agg(
        mean="mean", std="std", n_seeds="count").reset_index()
    aggregate.to_csv(output / "legacy_metrics_aggregate.csv", index=False, float_format="%.17g")
    pd.DataFrame(world_rows).to_csv(output / "legacy_world_diagnostics.csv", index=False)
    pd.DataFrame(model_rows).to_csv(output / "legacy_model_diagnostics.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(output / "legacy_parameter_evidence.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "legacy_reproduction_checks.csv", index=False,
                               float_format="%.17g")
    for name in ("metrics_per_seed.csv", "metrics_aggregate.csv", "mf_training.csv"):
        original_path = source / name
        if original_path.is_file():
            shutil.copyfile(original_path, output / f"original_{name}")
            input_paths.add(original_path)
    input_manifest = [{"path": str(path.relative_to(source)), "size_bytes": path.stat().st_size,
                       "sha256": _digest(path)} for path in sorted(input_paths)]
    _write_json(output / "legacy_audit_manifest.json", {
        "input_root": str(source), "training_performed": False,
        "new_log_sampling_performed": False,
        "seeds": [int(p.name.removeprefix("seed_")) for p in seed_folders],
        "reproduction_checks_passed": len(checks), "inputs": input_manifest,
        "mf_config": asdict(model.config),
        "notes": [
            "Original metrics and original test membership are preserved.",
            "World users/strategies/compatibility are read from the original CSVs; regeneration is only a formula check.",
            "Original stochastic rankings are replayed with the original per-request random seeds.",
            "Random analytical expected metrics integrate permutations; realised metrics retain original random ranks.",
            "Omniscient choice oracle sees realised Gaussian utility shocks and has no full-catalogue metric.",
            "No learning, retraining, hyperparameter selection or new response generation is performed.",
            "Standard deviations are across saved worlds, not confidence intervals.",
        ],
    })
    (output / "README.md").write_text(
        "# Повторный анализ сохранённых экспериментов\n\n"
        "Обучение и генерация новых откликов не выполнялись. Исходные файлы не изменялись. "
        "Пригодность, показ и выбор сохраняют прежние определения.\n\n"
        "`legacy_metrics_per_seed.csv` содержит воспроизведённые исходные результаты и "
        "ожидаемые метрики на тех же тестовых списках. `expected_choice_*` условны на "
        "копирование и используют ту же положительную когорту, что `choice_*`. "
        "`expected_allslates_*` учитывают все запросы, с нулевым вкладом отказа.\n\n"
        "`random_analytical` интегрирует случайный порядок для ожидаемых показателей; "
        "реализованные показатели остаются исходными. `noise_free_utility_oracle` знает "
        "структурную привлекательность, а `omniscient_realized_choice_oracle` дополнительно "
        "знает реализованный случайный шум. Последний служит привилегированным ориентиром, "
        "его нельзя считать доступным рекомендательным методом.\n\n"
        "`legacy_model_diagnostics.csv` и `legacy_parameter_evidence.csv` проверяют, "
        "совпадает ли сохранённая модель с инициализацией после настройки общего смещения. "
        "Нулевой номер лучшей эпохи сам по себе не означает ошибку; совпадение параметров "
        "показывает, что выбранная по валидации модель ещё не выучила персональные факторы.\n\n"
        "`legacy_reproduction_checks.csv` проверяет исходные реализованные метрики для "
        "всех методов и миров. Копии исходных таблиц имеют префикс `original_`. "
        "Хеши использованных файлов записаны в `legacy_audit_manifest.json`.\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, dest="input_root")
    parser.add_argument("--output", required=True, type=Path, dest="output_dir")
    args = parser.parse_args()
    output = audit_legacy_results(args.input_root, args.output_dir)
    print(f"Legacy audit completed without training: {output}")


if __name__ == "__main__":
    main()

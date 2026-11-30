"""Analytical checks of the diagnostic estimands, independent of trained models."""
from types import SimpleNamespace

import numpy as np
import pytest

from copytrading_sim.diagnostics.evaluation import (
    analytical_random_ndcg,
    choice_upper_bound,
    evaluate_random,
    evaluate_scores,
    scores_to_choice_probabilities,
)


def make_world(compatibility=None, utility=None):
    if compatibility is None:
        compatibility = [[0.1, 0.9, 0.4, 0.3, 0.7], [0.8, 0.2, 0.1, 0.9, 0.5]]
    compatibility = np.asarray(compatibility, dtype=float)
    return SimpleNamespace(
        compatibility=compatibility,
        utility=compatibility if utility is None else np.asarray(utility, dtype=float),
        logging_scores=compatibility.copy(),
    )


def make_log(users=(0, 0, 1, 1), items=None, chosen=(0, 5, 2, 1), probabilities=None):
    users = np.asarray(users, dtype=np.int64)
    if items is None:
        items = np.tile(np.arange(5), (len(users), 1))
    items = np.asarray(items, dtype=np.int64)
    if probabilities is None:
        probabilities = np.tile([0.1, 0.3, 0.05, 0.1, 0.25, 0.2], (len(users), 1))
    return SimpleNamespace(
        observed=SimpleNamespace(users=users, items=items,
                                 chosen=np.asarray(chosen, dtype=np.int64)),
        probabilities=np.asarray(probabilities, dtype=float),
        utilities=np.zeros_like(items, dtype=float),
        timestamps=np.arange(len(users), dtype=np.int64),
    )


def test_analytical_five_item_random_baseline():
    assert analytical_random_ndcg(5, 3) == pytest.approx((1 + 1 / np.log2(3) + 0.5) / 5)
    assert analytical_random_ndcg(5, 3) == pytest.approx(0.4261859507)
    assert analytical_random_ndcg(5, 1) == pytest.approx(0.2)
    assert np.isnan(analytical_random_ndcg(1, 3))
    with pytest.raises(ValueError):
        analytical_random_ndcg(0, 3)


def test_compatibility_oracle_has_unit_ndcg_and_zero_regret():
    world, log = make_world(), make_log()
    macro, per_user = evaluate_scores(world.compatibility, log, world, catalog_k=3)
    assert macro["compatibility_ndcg_at_3"] == pytest.approx(1.0)
    assert macro["compatibility_regret_at_3"] == pytest.approx(0.0)
    assert np.allclose(per_user.compatibility_ndcg_at_3, 1)
    assert np.allclose(per_user.compatibility_regret_at_3, 0)
    bad, _ = evaluate_scores(-world.compatibility, log, world, catalog_k=3)
    assert bad["compatibility_ndcg_at_3"] < 1
    assert bad["compatibility_regret_at_3"] > 0


def test_behavioural_oracle_matches_bound_and_competitor_cannot_exceed_it():
    world, log = make_world(), make_log()
    # The behavioural and compatibility truths intentionally have different orderings.
    scores = np.tile(log.probabilities[0, :-1], (2, 1))
    oracle, _ = evaluate_scores(scores, log, world)
    competitor, _ = evaluate_scores(-scores, log, world)
    conditional_bound = choice_upper_bound(log.probabilities, k=3, conditional=True)
    joint_bound = choice_upper_bound(log.probabilities, k=3, conditional=False)
    assert oracle["expected_choice_ndcg3"] == pytest.approx(conditional_bound.mean())
    assert oracle["expected_allslates_ndcg3"] == pytest.approx(joint_bound.mean())
    assert oracle["expected_choice_gap_ndcg3"] == pytest.approx(0)
    assert oracle["expected_allslates_gap_ndcg3"] == pytest.approx(0)
    assert competitor["expected_choice_ndcg3"] < oracle["expected_choice_ndcg3"]
    assert competitor["expected_choice_gap_ndcg3"] > 0


def test_expected_positive_and_all_request_cohorts_stay_separate():
    world = make_world()
    log = make_log(
        users=[0, 0, 1, 1], chosen=[0, 5, 0, 5],
        probabilities=[[0.8, 0.01, 0.01, 0.01, 0.01, 0.16],
                       [0.01, 0.1, 0.1, 0.1, 0.1, 0.59],
                       [0.6, 0.05, 0.05, 0.05, 0.05, 0.2],
                       [0.02, 0.04, 0.04, 0.04, 0.04, 0.82]],
    )
    scores = np.tile([5, 4, 3, 2, 1], (2, 1))
    macro, per_user = evaluate_scores(scores, log, world)
    expected_positive = (0.8 / 0.84 + 0.6 / 0.8) / 2
    expected_all_joint = np.mean([0.8, 0.01, 0.6, 0.02])
    expected_all_conditional = np.mean([0.8 / 0.84, 0.01 / 0.41, 0.6 / 0.8, 0.02 / 0.18])
    assert macro["expected_choice_hr1"] == pytest.approx(expected_positive)
    assert macro["expected_allslates_hr1"] == pytest.approx(expected_all_joint)
    assert macro["conditional_allslates_hr1"] == pytest.approx(expected_all_conditional)
    assert macro["choice_hr1"] == pytest.approx(1)
    assert per_user.n_positive_slates.tolist() == [1, 1]


def test_summary_is_macro_over_users_not_rows():
    world = make_world()
    log = make_log(users=[0, 0, 0, 1], chosen=[0, 1, 2, 0])
    scores = np.tile([5, 4, 3, 2, 1], (2, 1))
    macro, per_user = evaluate_scores(scores, log, world)
    assert per_user.choice_hr1.tolist() == pytest.approx([1 / 3, 1])
    assert macro["choice_hr1"] == pytest.approx(2 / 3)
    assert macro["n_slates"] == 4


def test_no_positive_slates_produce_nan_not_zero_for_positive_cohort():
    world, log = make_world(), make_log(chosen=[5, 5, 5, 5])
    macro, per_user = evaluate_scores(world.compatibility, log, world)
    for metric in ("choice_ndcg3", "choice_hr1", "expected_choice_ndcg3",
                   "expected_choice_gap_ndcg3"):
        assert np.isnan(macro[metric])
        assert per_user[metric].isna().all()
    assert np.isfinite(macro["expected_allslates_ndcg3"])
    assert macro["n_positive_slates"] == macro["n_positive_users"] == 0


def test_one_item_slates_have_probability_and_catalogue_tasks_but_no_ranking_task():
    world = make_world()
    log = make_log(users=[0, 1], items=[[1], [3]], chosen=[0, 1],
                   probabilities=[[0.8, 0.2], [0.7, 0.3]])
    macro, _ = evaluate_scores(world.compatibility, log, world,
                                choice_probabilities=log.probabilities)
    for name in ("choice_ndcg3", "choice_hr1", "expected_choice_ndcg3",
                 "expected_allslates_ndcg3", "choice_entropy", "analytical_random_hr1"):
        assert np.isnan(macro[name])
    assert macro["choice_nll"] == pytest.approx((-np.log(0.8) - np.log(0.3)) / 2)
    assert macro["choice_expected_nll"] == pytest.approx(
        -np.mean(np.sum(log.probabilities * np.log(log.probabilities), axis=1)))
    assert np.isfinite(macro["compatibility_ndcg_at_10"])
    assert np.isnan(choice_upper_bound(log.probabilities)).all()


def test_probability_loss_requires_an_explicit_choice_prediction():
    world, log = make_world(), make_log()
    no_probabilities, _ = evaluate_scores(world.compatibility, log, world)
    calibrated, _ = evaluate_scores(world.compatibility, log, world,
                                    choice_probabilities=log.probabilities)
    uniform, _ = evaluate_scores(world.compatibility, log, world,
                                 choice_probabilities=np.full_like(log.probabilities, 1 / 6))
    assert np.isnan(no_probabilities["choice_nll"])
    assert calibrated["choice_expected_nll"] <= uniform["choice_expected_nll"]
    assert uniform["choice_nll"] == pytest.approx(np.log(6))


def test_explicit_softmax_is_numerically_stable_and_matches_outside_option():
    world, log = make_world(), make_log()
    predictions = scores_to_choice_probabilities(np.full_like(world.compatibility, 1000), log,
                                                 outside_score=1000)
    assert np.allclose(predictions, 1 / 6)
    assert np.allclose(predictions.sum(axis=1), 1)
    with pytest.raises(ValueError):
        scores_to_choice_probabilities(world.compatibility, log, temperature=0)


def test_random_expected_metrics_are_analytical_and_have_identical_schema():
    world, log = make_world(), make_log()
    random, per_user = evaluate_random(log, world, seed=12, catalog_k=3)
    fixed, fixed_per_user = evaluate_scores(world.compatibility, log, world, catalog_k=3)
    assert random.keys() == fixed.keys()
    assert per_user.columns.tolist() == fixed_per_user.columns.tolist()
    assert random["expected_choice_ndcg3"] == pytest.approx(analytical_random_ndcg(5, 3))
    assert random["expected_choice_hr1"] == pytest.approx(0.2)
    assert random["expected_allslates_ndcg3"] == pytest.approx(
        0.8 * analytical_random_ndcg(5, 3))
    assert random["compatibility_at_3"] == pytest.approx(world.compatibility.mean())
    assert random["utility_at_3"] == pytest.approx(world.utility.mean())
    ideal = np.sort(world.compatibility, axis=1)[:, -3:].mean(axis=1)
    assert random["compatibility_regret_at_3"] == pytest.approx(
        np.mean(ideal - world.compatibility.mean(axis=1)))


def reorder_log(log, rows=None, item_order=None):
    rows = np.arange(len(log.observed.users)) if rows is None else np.asarray(rows)
    item_order = (np.arange(log.observed.items.shape[1]) if item_order is None
                  else np.asarray(item_order))
    chosen = log.observed.chosen[rows].copy()
    size = log.observed.items.shape[1]
    positive = chosen < size
    chosen[positive] = np.argsort(item_order)[chosen[positive]]
    result = make_log(log.observed.users[rows], log.observed.items[rows][:, item_order],
                      chosen, np.column_stack((log.probabilities[rows][:, item_order],
                                                log.probabilities[rows, -1])))
    result.timestamps = log.timestamps[rows]
    return result


def test_ties_and_random_requests_are_invariant_to_input_row_and_item_order():
    world, log = make_world(), make_log()
    reordered = reorder_log(log, rows=[3, 1, 0, 2], item_order=[4, 0, 3, 1, 2])
    for evaluate in (lambda data: evaluate_scores(np.zeros_like(world.compatibility), data, world),
                     lambda data: evaluate_random(data, world, seed=982)):
        original, original_users = evaluate(log)
        changed, changed_users = evaluate(reordered)
        for name in original:
            assert changed[name] == pytest.approx(original[name], nan_ok=True)
        assert np.allclose(original_users, changed_users, equal_nan=True)


def test_users_without_test_requests_do_not_turn_into_zero_accuracy():
    world = make_world()
    log = make_log(users=[0], chosen=[1])
    macro, per_user = evaluate_scores(world.compatibility, log, world)
    assert per_user.loc[1, "n_slates"] == 0
    assert np.isnan(per_user.loc[1, "choice_hr1"])
    assert macro["choice_hr1"] == pytest.approx(1)
    assert macro["n_users_with_slates"] == 1
    assert np.isfinite(per_user.loc[1, "compatibility_at_10"])


def test_invalid_truth_and_duplicate_slate_items_fail_loudly():
    world, log = make_world(), make_log()
    log.probabilities[0, 0] = 0.9
    with pytest.raises(ValueError, match="sum to one"):
        evaluate_scores(world.compatibility, log, world)
    log = make_log()
    log.observed.items[0, 1] = log.observed.items[0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_scores(world.compatibility, log, world)

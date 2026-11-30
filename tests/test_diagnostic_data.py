"""Data diagnostics must retain the original mechanism and prevent truth leakage."""

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from copytrading_sim.diagnostics.data import (
    DiagnosticLog,
    ObservedChoices,
    World,
    from_legacy_decisions,
    make_control_world,
    make_domain_world,
    sample_logs,
)
from copytrading_sim.randomness import make_rng
from copytrading_sim.simulator.compatibility import compute_compatibility
from copytrading_sim.simulator.copy_decision import _compute_decision_scores
from copytrading_sim.simulator.exposure_policy import (
    _build_candidate_table,
    _compute_logging_scores,
)
from copytrading_sim.simulator.pipeline import run_pipeline
from copytrading_sim.simulator.strategy_generator import generate_strategies
from copytrading_sim.simulator.user_generator import generate_users


def test_domain_world_preserves_original_generators_and_score_formulas():
    world = make_domain_world(17, 7, 13)
    users = generate_users(world.config, make_rng(17, "users"))
    strategies = generate_strategies(world.config, make_rng(17, "strategies"))
    pd.testing.assert_frame_equal(world.users, users, check_exact=True)
    pd.testing.assert_frame_equal(world.strategies, strategies, check_exact=True)
    pairs = compute_compatibility(users, strategies, world.config["compatibility"]["weights"])
    candidates = _build_candidate_table(users, strategies, pairs)
    u = candidates.user_id.to_numpy()
    i = candidates.strategy_id.to_numpy()
    expected_choice = _compute_decision_scores(
        candidates, {**world.config["copy_decision"], "noise_std": 0},
        np.random.default_rng(9),
    )
    expected_logging = _compute_logging_scores(
        candidates, {**world.config["exposure_policy"], "noise_std": 0},
        np.random.default_rng(9),
    )
    np.testing.assert_allclose(world.compatibility[u, i], candidates.compatibility_score)
    np.testing.assert_allclose(np.clip(world.utility[u, i], 0, 1), expected_choice)
    np.testing.assert_allclose(np.clip(world.logging_scores[u, i], 0, 1), expected_logging)


def test_control_world_has_balanced_low_rank_signal_without_public_popularity():
    world = make_control_world(19, 20, 17, factors=3)
    np.testing.assert_allclose(world.utility.mean(axis=0), 0, atol=1e-15)
    np.testing.assert_allclose(world.utility.mean(axis=1), 0, atol=1e-15)
    assert np.linalg.matrix_rank(world.utility, tol=1e-10) == 3
    assert world.utility.std() == pytest.approx(.3)
    assert np.all(world.strategies.popularity_score == 0)
    assert not world.metadata["clip_behavior"]
    assert np.all((world.compatibility >= 0) & (world.compatibility <= 1))
    repeat = make_control_world(19, 20, 17, factors=3)
    np.testing.assert_array_equal(world.utility, repeat.utility)


@pytest.mark.parametrize("slate_size", [1, 5])
@pytest.mark.parametrize("policy", ["uniform", "mixed"])
def test_logs_preserve_whole_slates_and_exact_nested_prefixes(slate_size, policy):
    world = make_domain_world(11, 5, 9)
    kwargs = {"slate_size": slate_size, "policy": policy, "seed": 71, "start_step": 20}
    short = sample_logs(world, 3, **kwargs)
    long = sample_logs(world, 7, **kwargs)
    prefix = long.subset(long.timestamps < 23)
    for name in ("users", "items", "chosen"):
        np.testing.assert_array_equal(getattr(short.observed, name), getattr(prefix.observed, name))
    np.testing.assert_array_equal(short.probabilities, prefix.probabilities)
    np.testing.assert_array_equal(short.utilities, prefix.utilities)
    assert short.size == 15
    assert np.all(np.diff(np.sort(short.observed.items, axis=1), axis=1) != 0)
    assert np.all(short.observed.chosen <= slate_size)
    np.testing.assert_array_equal(short.observed.users, np.tile(np.arange(5), 3))
    np.testing.assert_array_equal(short.timestamps, np.repeat(np.arange(20, 23), 5))
    np.testing.assert_allclose(short.probabilities.sum(axis=1), 1)


@pytest.mark.parametrize("slate_size", [1, 5])
def test_equal_utilities_include_no_copy_as_one_more_option(slate_size):
    base = make_domain_world(13, 3, 6)
    world = World(
        base.users, base.strategies, base.compatibility,
        np.full((3, 6), .35), base.logging_scores, base.config, base.metadata,
    )
    log = sample_logs(world, 4, slate_size, seed=13, noise_std=0, no_copy_bias=.35)
    np.testing.assert_allclose(log.probabilities, 1 / (slate_size + 1))
    np.testing.assert_allclose(log.utilities, .35)


def test_behavior_noise_and_temperature_do_not_change_exposures():
    world = make_domain_world(14, 3, 8)
    a = sample_logs(world, 7, 5, "mixed", seed=51)
    b = sample_logs(world, 7, 5, "mixed", seed=51, noise_std=.17, temperature=.7)
    np.testing.assert_array_equal(a.observed.items, b.observed.items)
    assert not np.array_equal(a.probabilities, b.probabilities)


def test_control_utilities_are_not_clipped_and_domain_utilities_are():
    control = make_control_world(17, 5, 9)
    control_log = sample_logs(control, 3, 9, seed=17, noise_std=0)
    expected = control.utility[control_log.observed.users[:, None], control_log.observed.items]
    np.testing.assert_array_equal(control_log.utilities, expected)
    assert np.any(control_log.utilities < 0)
    domain = make_domain_world(17, 5, 9)
    domain_log = sample_logs(domain, 3, 9, seed=17, noise_std=4)
    assert np.all((domain_log.utilities >= 0) & (domain_log.utilities <= 1))
    assert np.any(domain_log.utilities == 0)
    assert np.any(domain_log.utilities == 1)


def test_observed_api_excludes_simulator_truth_and_subsets_do_not_renumber_users():
    assert {f.name for f in fields(ObservedChoices)} == {"users", "items", "chosen"}
    observed = ObservedChoices(
        np.array([0, 3, 7]), np.array([[2, 1], [0, 2], [3, 1]]), np.array([0, 2, 1]),
    )
    result = observed.subset(np.array([False, True, True]))
    assert result.size == 2
    np.testing.assert_array_equal(result.users, [3, 7])
    assert observed.subset([2, 0]).items.shape == (2, 2)
    assert observed.subset(1).items.shape == (1, 2)


def test_legacy_conversion_preserves_probabilities_and_choices(tiny_config):
    original = run_pipeline(tiny_config)["copy_decisions"]
    log = from_legacy_decisions(original, step_min=1, step_max=3)
    assert log.size == tiny_config["simulation"]["n_users"] * 2
    for row, slate_id in enumerate(log.slate_ids):
        source = original[original.slate_id == slate_id].sort_values("position")
        np.testing.assert_array_equal(log.observed.items[row], source.strategy_id)
        np.testing.assert_allclose(log.probabilities[row, :-1], source.copy_probability)
        np.testing.assert_allclose(log.utilities[row], source.decision_score)
        chosen = log.observed.chosen[row]
        if chosen == len(source):
            assert source.copied.sum() == 0
        else:
            assert source.iloc[chosen].copied == 1
    truncated = original.drop(original.index[0])
    with pytest.raises(ValueError, match="slate size"):
        from_legacy_decisions(truncated)


def test_invalid_observed_rows_and_diagnostic_probabilities_fail_early():
    with pytest.raises(ValueError, match="repeat"):
        ObservedChoices(np.array([0]), np.array([[1, 1]]), np.array([0]))
    with pytest.raises(ValueError, match="chosen"):
        ObservedChoices(np.array([0]), np.array([[1, 2]]), np.array([3]))
    with pytest.raises(ValueError, match="integer"):
        ObservedChoices(np.array([.2]), np.array([[1, 2]]), np.array([0]))
    with pytest.raises(ValueError, match="sum to one"):
        DiagnosticLog(
            ObservedChoices(np.array([0]), np.array([[1]]), np.array([0])),
            np.array([[.8, .8]]), np.array([[.1]]), np.array([0]),
        )


@pytest.mark.parametrize("kwargs", [
    {"temperature": 0}, {"noise_std": -1}, {"n_steps": -1},
    {"slate_size": 10}, {"policy": "typo"},
])
def test_invalid_sampling_settings_fail_early(kwargs):
    world = make_domain_world(11, 3, 6)
    with pytest.raises(ValueError):
        sample_logs(world, **{"n_steps": 2, "slate_size": 5, "seed": 11, **kwargs})

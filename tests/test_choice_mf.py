"""Numerical and generalisation checks for the matched observed-choice models."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from copytrading_sim.models.choice_mf import ChoiceMF, ChoiceMFConfig


def observed(users, items, chosen):
    return SimpleNamespace(users=np.asarray(users), items=np.asarray(items),
                           chosen=np.asarray(chosen))


def example(k=3):
    # Repeated users/pairs must accumulate gradients, not overwrite them.
    if k == 1:
        return observed([0, 0, 1, 0, 1], [[1], [1], [2], [0], [2]], [0, 1, 0, 0, 1])
    return observed([0, 0, 1, 0, 1],
                    [[0, 1, 2], [1, 2, 3], [3, 0, 1], [0, 1, 2], [3, 2, 0]],
                    [1, 3, 0, 3, 2])


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
@pytest.mark.parametrize('k', [1, 3])
@pytest.mark.parametrize('factors', [0, 2])
def test_gradients_include_repeated_pairs_and_outside(objective, k, factors):
    model = ChoiceMF(2, 4, ChoiceMFConfig(factors=factors, objective=objective,
                                       regularization=.03), seed=7)
    model.params['bu'][:] = [.2, -.4]
    model.params['bi'][:] = [-.2, .1, .4, -.3]
    model.params['b0'][0] = .15
    data = example(k)
    analytic_loss, gradients = model._loss_and_gradients(data)
    assert analytic_loss == pytest.approx(model.loss(data, regularized=True))
    for name, values in model.params.items():
        for index in np.ndindex(values.shape):
            saved = values[index]
            values[index] = saved + 1e-6
            right = model.loss(data, regularized=True)
            values[index] = saved - 1e-6
            left = model.loss(data, regularized=True)
            values[index] = saved
            assert gradients[name][index] == pytest.approx((right-left) / 2e-6, abs=2e-8)


def test_k1_objectives_losses_and_gradients_are_equal():
    point = ChoiceMF(2, 4, ChoiceMFConfig(objective='pointwise', factors=2,
                                        regularization=.01), seed=11)
    choice = ChoiceMF(2, 4, ChoiceMFConfig(objective='listwise', factors=2,
                                         regularization=.01), seed=11)
    point.params['b0'][0] = choice.params['b0'][0] = -.7
    ploss, pgrad = point._loss_and_gradients(example(1))
    closs, cgrad = choice._loss_and_gradients(example(1))
    assert ploss == pytest.approx(closs, abs=1e-14)
    for name in pgrad:
        np.testing.assert_allclose(pgrad[name], cgrad[name], atol=1e-14, rtol=0)


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
def test_observation_and_item_permutations_preserve_loss_and_gradients(objective):
    data = example()
    model = ChoiceMF(2, 4, ChoiceMFConfig(objective=objective, factors=2), seed=3)
    reference_loss, reference_grad = model._loss_and_gradients(data)
    row_order = np.array([3, 1, 4, 0, 2])
    item_order = np.array([2, 0, 1])
    inverse = np.argsort(item_order)
    changed_chosen = data.chosen.copy()
    copied = changed_chosen < 3
    changed_chosen[copied] = inverse[changed_chosen[copied]]
    permuted = observed(data.users[row_order], data.items[row_order][:, item_order],
                        changed_chosen[row_order])
    loss, gradients = model._loss_and_gradients(permuted)
    assert loss == pytest.approx(reference_loss, abs=1e-14)
    for name in gradients:
        np.testing.assert_allclose(gradients[name], reference_grad[name], atol=1e-14, rtol=0)


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
def test_replicating_observations_preserves_mean_loss_and_penalty(objective):
    data = example()
    duplicated = observed(np.tile(data.users, 3), np.tile(data.items, (3, 1)),
                          np.tile(data.chosen, 3))
    model = ChoiceMF(2, 4, ChoiceMFConfig(objective=objective, regularization=.03))
    loss, gradients = model._loss_and_gradients(data)
    repeated_loss, repeated_gradients = model._loss_and_gradients(duplicated)
    assert repeated_loss == pytest.approx(loss, abs=1e-14)
    for name in gradients:
        np.testing.assert_allclose(gradients[name], repeated_gradients[name], atol=1e-14, rtol=0)


def test_outside_is_part_of_listwise_normaliser_and_intercept_gradient():
    model = ChoiceMF(1, 3, ChoiceMFConfig(factors=0, regularization=0))
    no_copy = observed([0], [[0, 1, 2]], [3])
    copied = observed([0], [[0, 1, 2]], [1])
    no_copy_loss, no_copy_grad = model._loss_and_gradients(no_copy)
    copy_loss, copy_grad = model._loss_and_gradients(copied)
    assert no_copy_loss == pytest.approx(np.log(4))
    assert copy_loss == pytest.approx(np.log(4))
    assert no_copy_grad['b0'][0] == pytest.approx(.75)
    assert copy_grad['b0'][0] == pytest.approx(-.25)


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
def test_extreme_logits_stay_finite(objective):
    model = ChoiceMF(2, 4, ChoiceMFConfig(objective=objective, factors=0, regularization=0))
    model.params['bi'][:] = [1000., -1000., 800., -800.]
    loss, gradients = model._loss_and_gradients(example())
    assert np.isfinite(loss)
    assert all(np.isfinite(value).all() for value in gradients.values())


def independent_choices(seed, n, k=3):
    """A low-rank preference world; train/validation responses use different seeds."""
    rng = np.random.default_rng(seed)
    users = rng.integers(0, 4, n)
    items = np.asarray([rng.choice(6, k, replace=False) for _ in range(n)])
    logits = np.where(users[:, None] % 2 == items % 2, 2.5, -2.5) - .5
    masses = np.column_stack([np.exp(logits), np.ones(n)])
    probabilities = masses / masses.sum(axis=1, keepdims=True)
    chosen = np.sum(rng.random(n)[:, None] > probabilities.cumsum(axis=1), axis=1)
    return observed(users, items, chosen)


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
def test_learns_personal_signal_on_independent_validation(objective):
    train = independent_choices(101, 1200)
    validation = independent_choices(202, 1000)
    model = ChoiceMF(4, 6, ChoiceMFConfig(objective=objective, factors=2, epochs=200,
                                        learning_rate=.05, regularization=.0001,
                                        patience=35), seed=13).fit(train, validation)
    assert model.best_epoch > 0
    assert model.loss(validation) < model.history.iloc[0].validation_loss - .05
    scores = model.score_matrix()
    for user in range(4):
        preferred = np.arange(6) % 2 == user % 2
        assert scores[user, preferred].min() > scores[user, ~preferred].max()
    assert model.loss(validation) == pytest.approx(
        model.history.loc[model.history.epoch.eq(model.best_epoch), 'validation_loss'].iloc[0])


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
def test_epoch_zero_can_be_selected_without_hiding_failed_generalisation(objective):
    items = np.tile(np.array([[0], [1]]), (20, 1))
    train = observed(np.zeros(len(items), dtype=int), items, items[:, 0])
    validation = observed(train.users, items, 1 - train.chosen)
    model = ChoiceMF(1, 2, ChoiceMFConfig(objective=objective, factors=0, epochs=20,
                                        learning_rate=.1, regularization=0, patience=3))
    model.fit(train, validation)
    assert model.best_epoch == 0
    assert model.history.epoch.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(model.score_matrix(), model.initial_score_matrix)
    with pytest.raises(ValueError, match='fresh model'):
        model.fit(train, validation)


@pytest.mark.parametrize('objective', ['pointwise', 'listwise'])
def test_epoch_zero_intercept_uses_training_rate_and_score_is_available_before_fit(objective):
    train = observed(np.zeros(10, dtype=int), np.tile([0, 1], (10, 1)),
                     [0, 1, 0, 1, 2, 2, 2, 2, 2, 2])
    validation = observed([0, 0], [[0, 1], [0, 1]], [2, 2])
    model = ChoiceMF(1, 2, ChoiceMFConfig(factors=0, objective=objective, epochs=0))
    np.testing.assert_array_equal(model.score_matrix(), np.zeros((1, 2)))
    model.fit(train, validation)
    expected = np.log(.2/.8) if objective == 'pointwise' else np.log(.4/.6/2)
    assert model.params['b0'][0] == pytest.approx(expected)
    assert model.history.epoch.tolist() == [0]
    np.testing.assert_allclose(model.score(0, np.array([1, 0, 1])), expected)


def test_checkpoint_roundtrip_preserves_scores_initial_state_and_history(tmp_path):
    model = ChoiceMF(2, 4, ChoiceMFConfig(factors=2, epochs=4, patience=4))
    model.fit(example(), example(1))
    target = tmp_path/'choice-mf.npz'
    model.save(target)
    loaded = ChoiceMF.load(target)
    np.testing.assert_array_equal(loaded.score_matrix(), model.score_matrix())
    np.testing.assert_array_equal(loaded.initial_score_matrix, model.initial_score_matrix)
    pd.testing.assert_frame_equal(loaded.history, model.history)
    assert loaded.config == model.config and loaded.best_epoch == model.best_epoch
    assert loaded.loss(example()) == pytest.approx(model.loss(example()))
    with pytest.raises(FileExistsError):
        model.save(target)
    with pytest.raises(ValueError, match='Fit the model'):
        ChoiceMF(2, 4).save(tmp_path/'unfitted.npz')


@pytest.mark.parametrize('changes', [
    {'users': [0., 1.]}, {'users': [False, True]}, {'users': [-1, 1]},
    {'users': [0, 2]}, {'items': [[0., 1.], [1., 2.]]},
    {'items': [[0, 0], [1, 2]]}, {'items': [[0, -1], [1, 2]]},
    {'items': [[0, 4], [1, 2]]}, {'items': [[0, 1]]},
    {'chosen': [0., 1.]}, {'chosen': [False, True]}, {'chosen': [-1, 2]},
    {'chosen': [0, 3]}, {'chosen': [[0], [1]]},
])
def test_observations_reject_invalid_identifiers_positions_and_slates(changes):
    kwargs = {'users': [0, 1], 'items': [[0, 1], [1, 2]], 'chosen': [0, 2]}
    kwargs.update(changes)
    with pytest.raises(ValueError):
        ChoiceMF(2, 4).loss(observed(**kwargs))


def test_empty_missing_and_bad_shapes_are_rejected():
    model = ChoiceMF(2, 4)
    for data in (SimpleNamespace(), observed([], [], []), observed([0], [[]], [0]),
                 observed([0], [1], [0])):
        with pytest.raises(ValueError):
            model.loss(data)
    with pytest.raises(ValueError):
        model.score(True, np.array([0]))
    with pytest.raises(ValueError):
        model.score(0, np.array([.5]))


@pytest.mark.parametrize('kwargs', [
    {'factors': -1}, {'factors': True}, {'epochs': -1}, {'epochs': .5},
    {'patience': 0}, {'objective': 'ranking'}, {'learning_rate': 0},
    {'learning_rate': float('nan')}, {'regularization': -1}, {'min_delta': 'zero'},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ChoiceMFConfig(**kwargs)


def test_reproducibility_and_no_access_to_diagnostic_fields():
    class ObservedOnly:
        users, items, chosen = example().users, example().items, example().chosen

        def __getattr__(self, name):
            raise AssertionError(f'Model tried reading a non-observed field: {name}')

    config = ChoiceMFConfig(factors=2, epochs=3)
    first = ChoiceMF(2, 4, config, seed=12).fit(ObservedOnly(), example(1))
    second = ChoiceMF(2, 4, config, seed=12).fit(example(), example(1))
    np.testing.assert_array_equal(first.score_matrix(), second.score_matrix())
    pd.testing.assert_frame_equal(first.history, second.history)

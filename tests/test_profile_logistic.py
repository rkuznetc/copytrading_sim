"""Check profile features, exact event compression and absence of truth leakage."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from copytrading_sim.diagnostics.data import ObservedChoices
from copytrading_sim.models.profile_logistic import FEATURE_NAMES, ProfileLogistic


@pytest.fixture
def profiles():
    users = pd.DataFrame({
        'user_id': [0, 1, 2],
        'risk_tolerance': [.2, .5, .8],
        'drawdown_tolerance': [.3, .5, .7],
        'investment_horizon': ['long', 'medium', 'short'],
        'preferred_asset_class': ['stocks', 'mixed', 'forex'],
        'experience_level': ['beginner', 'intermediate', 'advanced'],
        'social_sensitivity': [.2, .4, .9],
        'liquidity_need': ['low', 'medium', 'high'],
    })
    strategies = pd.DataFrame({
        'strategy_id': [0, 1, 2, 3],
        'risk_score': [.1, .4, .7, .9],
        'max_drawdown_proxy': [.2, .3, .6, .8],
        'horizon_type': ['long', 'short', 'medium', 'long'],
        'main_asset_class': ['stocks', 'forex', 'mixed', 'stocks'],
        'complexity_score': [.1, .4, .6, .9],
        'popularity_score': [.3, .8, .6, .2],
        'return_proxy': [.2, .7, .6, .8],
    })
    return users, strategies


@pytest.fixture
def choices():
    return ObservedChoices(
        np.tile([0, 1, 2, 0, 1, 2], 5),
        np.tile([[0, 1, 2], [1, 2, 3], [0, 2, 3],
                 [1, 0, 3], [3, 0, 2], [1, 3, 2]], (5, 1)),
        np.tile([0, 1, 3, 2, 0, 3], 5),
    )


def raw_learning_rows(model, observed):
    n, k = observed.items.shape
    pair_indices = observed.users[:, None] * model.n_items + observed.items
    labels = np.zeros((n, k))
    copied = np.flatnonzero(observed.chosen < k)
    labels[copied, observed.chosen[copied]] = 1.
    return model.features[pair_indices.ravel()], labels.ravel(), pair_indices


def test_compressed_counts_match_raw_event_logistic_regression(profiles, choices):
    users, strategies = profiles
    compressed = ProfileLogistic(users, strategies, C=.7).fit(choices)
    raw_features, raw_labels, _ = raw_learning_rows(compressed, choices)
    reference = LogisticRegression(C=.7, max_iter=500, solver='lbfgs', tol=1e-8)
    reference.fit(raw_features, raw_labels)
    np.testing.assert_allclose(compressed.model.coef_, reference.coef_, atol=1e-7, rtol=0)
    np.testing.assert_allclose(compressed.model.intercept_, reference.intercept_,
                               atol=1e-7, rtol=0)
    np.testing.assert_allclose(compressed.score_matrix().ravel(),
                               reference.decision_function(compressed.features),
                               atol=1e-7, rtol=0)


def test_sigmoid_scores_equal_model_probabilities_and_observed_bce(profiles, choices):
    model = ProfileLogistic(*profiles).fit(choices)
    scores = model.score_matrix()
    assert scores.shape == (3, 4)
    probabilities = np.exp(-np.logaddexp(0., -scores))
    np.testing.assert_allclose(probabilities.ravel(),
                               model.model.predict_proba(model.features)[:, 1], atol=1e-14)
    raw_features, labels, _ = raw_learning_rows(model, choices)
    raw_probabilities = model.model.predict_proba(raw_features)[:, 1]
    manual_bce = -np.mean(labels*np.log(raw_probabilities)
                          + (1-labels)*np.log1p(-raw_probabilities))
    assert model.loss(choices) == pytest.approx(manual_bce, abs=1e-13)


def test_pair_feature_meaning_and_order_are_explicit(profiles):
    model = ProfileLogistic(*profiles)
    assert model.features.shape == (3*4, len(FEATURE_NAMES))
    # User0 / strategy0, in the documented FEATURE_NAMES order.
    expected = [.1, .1, 0., 1., 0., .15, .06, .2, .2, .16, .04]
    np.testing.assert_allclose(model.features[0], expected, atol=1e-14)
    # A mixed-asset match is neither equality nor an unrecognised category.
    both = dict(zip(FEATURE_NAMES, model.features[1*4 + 2]))
    assert both['same_asset_class'] == 1
    assert both['one_mixed_asset_class'] == 0
    one = dict(zip(FEATURE_NAMES, model.features[0*4 + 2]))
    assert one['same_asset_class'] == 0
    assert one['one_mixed_asset_class'] == 1


def test_diagnostic_truth_columns_cannot_change_features_or_predictions(profiles, choices):
    users, strategies = profiles
    original = ProfileLogistic(users, strategies).fit(choices)
    changed_users, changed_items = users.copy(), strategies.copy()
    for table, label in ((changed_users, 'user_type'), (changed_items, 'strategy_type')):
        table[label] = ['deliberately_changed'] * len(table)
        table['generation_archetype'] = ['another_archetype'] * len(table)
        table['compatibility_score'] = np.arange(len(table))*1000.
        table['decision_score'] = -np.arange(len(table))*1000.
        table['copy_probability'] = np.linspace(0, 1, len(table))
        table['latent_vector'] = [np.array([999., -999.]) for _ in range(len(table))]
    changed = ProfileLogistic(changed_users, changed_items).fit(choices)
    np.testing.assert_array_equal(changed.features, original.features)
    np.testing.assert_array_equal(changed.score_matrix(), original.score_matrix())
    assert changed.loss(choices) == original.loss(choices)


def test_profile_row_order_is_restored_by_ids(profiles, choices):
    users, strategies = profiles
    ordered = ProfileLogistic(users, strategies).fit(choices)
    shuffled = ProfileLogistic(users.iloc[[2, 0, 1]], strategies.iloc[[1, 3, 0, 2]])
    shuffled.fit(choices)
    np.testing.assert_array_equal(shuffled.features, ordered.features)
    np.testing.assert_array_equal(shuffled.score_matrix(), ordered.score_matrix())


@pytest.mark.parametrize('table,column,ids', [
    (0, 'user_id', [0, 1, 3]), (0, 'user_id', [0, 0, 2]),
    (1, 'strategy_id', [0, 1, 2, 4]), (1, 'strategy_id', [0, 1, 1, 3]),
])
def test_noncontiguous_or_duplicate_ids_are_rejected(profiles, table, column, ids):
    changed = [frame.copy() for frame in profiles]
    changed[table][column] = ids
    with pytest.raises(ValueError):
        ProfileLogistic(*changed)


@pytest.mark.parametrize('table,column', [(0, 'user_id'), (1, 'strategy_id')])
def test_identifiers_must_be_integer_not_merely_equal_to_integers(profiles, table, column):
    changed = [frame.copy() for frame in profiles]
    changed[table][column] = changed[table][column].astype(float)
    with pytest.raises(ValueError):
        ProfileLogistic(*changed)


@pytest.mark.parametrize('table', [0, 1])
def test_empty_catalogue_is_rejected(profiles, table):
    changed = [frame.copy() for frame in profiles]
    changed[table] = changed[table].iloc[:0]
    with pytest.raises(ValueError):
        ProfileLogistic(*changed)


@pytest.mark.parametrize('unknown', ['item', 'user'])
def test_bounds_are_checked_before_flattening_observations(profiles, unknown):
    model = ProfileLogistic(*profiles)
    # item4 would alias user1/item0 if flattened before checking item bounds.
    observed = (ObservedChoices([0, 0], [[4, 1], [0, 2]], [0, 2]) if unknown == 'item'
                else ObservedChoices([3, 0], [[0, 1], [0, 2]], [0, 2]))
    with pytest.raises(ValueError):
        model.fit(observed)


def test_unknown_profile_categories_are_rejected(profiles):
    users, strategies = (frame.copy() for frame in profiles)
    users.loc[0, 'investment_horizon'] = 'unknown'
    with pytest.raises(ValueError, match='missing/unknown'):
        ProfileLogistic(users, strategies)


def test_no_fit_access_to_probabilities_or_other_diagnostics(profiles, choices):
    class ObservedOnly:
        users, items, chosen = choices.users, choices.items, choices.chosen

        def __getattr__(self, name):
            raise AssertionError(f'Non-observed learning field accessed: {name}')

    model = ProfileLogistic(*profiles).fit(ObservedOnly())
    assert np.isfinite(model.loss(ObservedOnly()))


def test_both_response_classes_are_required(profiles):
    no_copies = ObservedChoices([0, 1], [[0, 1], [1, 2]], [2, 2])
    all_copies_k1 = ObservedChoices([0, 1], [[0], [1]], [0, 0])
    for observed in (no_copies, all_copies_k1):
        with pytest.raises(ValueError, match='Both response classes'):
            ProfileLogistic(*profiles).fit(observed)


def test_invalid_regression_strength_is_rejected(profiles):
    for value in (0., -1., float('nan'), float('inf')):
        with pytest.raises(ValueError):
            ProfileLogistic(*profiles, C=value)

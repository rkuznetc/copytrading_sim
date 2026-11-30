"""Small feature baseline trained only on observable profiles and actions.

This diagnostic uses hand-designed pair differences rather than ID embeddings.
The compatibility score, archetype labels, simulator utilities/probabilities and
latent generator vectors are never accepted as learning features. The feature
map is deliberately aligned with the stated profile semantics, which is a
strong inductive bias in this synthetic environment, not external validation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


FEATURE_NAMES = [
    'risk_difference', 'drawdown_difference', 'horizon_difference',
    'same_asset_class', 'one_mixed_asset_class', 'experience_complexity_difference',
    'social_popularity', 'return_proxy', 'max_drawdown_proxy',
    'liquidity_horizon_interaction', 'liquidity_drawdown_interaction',
]


class ProfileLogistic:
    """Regularised logistic regression, repeated events compressed by exact counts."""

    def __init__(self, users: pd.DataFrame, strategies: pd.DataFrame, C: float = 1.):
        users = users.sort_values('user_id')
        strategies = strategies.sort_values('strategy_id')
        self.n_users, self.n_items = len(users), len(strategies)
        if (self.n_users == 0 or self.n_items == 0
                or users.user_id.dtype.kind not in 'iu'
                or strategies.strategy_id.dtype.kind not in 'iu'):
            raise ValueError('Nonempty catalogues with integer IDs are required')
        if not np.array_equal(users.user_id, np.arange(self.n_users)) or not np.array_equal(
            strategies.strategy_id, np.arange(self.n_items)
        ):
            raise ValueError('Diagnostic feature baseline requires consecutive IDs')
        if not np.isfinite(C) or C <= 0:
            raise ValueError('C must be positive')
        self.C = float(C)
        self.features = self._features(users, strategies)
        self.model = LogisticRegression(C=C, max_iter=500, solver='lbfgs', tol=1e-8)

    @staticmethod
    def _features(users, strategies):
        horizon = {'short': 0., 'medium': .5, 'long': 1.}
        experience = {'beginner': .25, 'intermediate': .5, 'advanced': .8}
        need = {'low': .2, 'medium': .5, 'high': .8}
        lock = {'short': .2, 'medium': .5, 'long': .8}
        u = lambda key: users[key].to_numpy(dtype=float)[:, None]
        i = lambda key: strategies[key].to_numpy(dtype=float)[None, :]
        um = lambda key, mapping: users[key].map(mapping).to_numpy(dtype=float)[:, None]
        im = lambda key, mapping: strategies[key].map(mapping).to_numpy(dtype=float)[None, :]
        ua = users.preferred_asset_class.to_numpy()[:, None]
        ia = strategies.main_asset_class.to_numpy()[None, :]
        shape = (len(users), len(strategies))
        arrays = [
            np.abs(u('risk_tolerance') - i('risk_score')),
            np.abs(u('drawdown_tolerance') - i('max_drawdown_proxy')),
            np.abs(um('investment_horizon', horizon) - im('horizon_type', horizon)),
            (ua == ia).astype(float),
            ((ua != ia) & ((ua == 'mixed') | (ia == 'mixed'))).astype(float),
            np.abs(um('experience_level', experience) - i('complexity_score')),
            u('social_sensitivity') * i('popularity_score'),
            np.broadcast_to(i('return_proxy'), shape),
            np.broadcast_to(i('max_drawdown_proxy'), shape),
            um('liquidity_need', need) * im('horizon_type', lock),
            um('liquidity_need', need) * i('max_drawdown_proxy'),
        ]
        result = np.stack(arrays, axis=-1).reshape(-1, len(FEATURE_NAMES))
        if not np.isfinite(result).all():
            raise ValueError('Profiles contain missing/unknown feature values')
        return result

    def fit(self, observed):
        self._validate_observed(observed)
        n, k = observed.items.shape
        indices = observed.users[:, None] * self.n_items + observed.items
        totals = np.bincount(indices.ravel(), minlength=self.n_users*self.n_items)
        selected = observed.chosen < k
        positive = np.bincount(
            indices[np.arange(n)[selected], observed.chosen[selected]],
            minlength=len(totals),
        )
        negative = totals - positive
        pos, neg = np.flatnonzero(positive), np.flatnonzero(negative)
        if not len(pos) or not len(neg):
            raise ValueError('Both response classes are required')
        self.model.fit(
            self.features[np.concatenate([pos, neg])],
            np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]),
            sample_weight=np.concatenate([positive[pos], negative[neg]]),
        )
        return self

    def score_matrix(self):
        return self.model.decision_function(self.features).reshape(self.n_users, self.n_items)

    def loss(self, observed):
        self._validate_observed(observed)
        scores = self.score_matrix()[observed.users[:, None], observed.items]
        labels = np.zeros_like(scores)
        positive = observed.chosen < scores.shape[1]
        labels[np.arange(len(scores))[positive], observed.chosen[positive]] = 1.
        return float(np.mean(np.logaddexp(0., scores) - labels*scores))

    def _validate_observed(self, observed):
        # Use the common public validator, then enforce this catalogue's bounds.
        from copytrading_sim.diagnostics.data import ObservedChoices
        checked = ObservedChoices(observed.users, observed.items, observed.chosen)
        if (checked.size == 0 or np.any(checked.users >= self.n_users)
                or np.any(checked.items >= self.n_items)):
            raise ValueError('Observed IDs must be inside the known nonempty catalogues')

    def save(self, path):
        path = Path(path)
        path.write_text(json.dumps({
            'C': self.C, 'features': FEATURE_NAMES,
            'coef': self.model.coef_[0].tolist(),
            'intercept': float(self.model.intercept_[0]),
            'n_iter': int(self.model.n_iter_[0]),
        }, indent=2), encoding='utf-8')

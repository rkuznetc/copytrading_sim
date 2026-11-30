"""Matched matrix-factorisation models for observed recommendation slates.

Both objectives use the same scores, parameters and full-batch Adam updates::

    z[u, i] = b0 + bu[u] + bi[i] + P[u] @ Q[i]

``pointwise`` minimises binary cross-entropy averaged over the N*K shown rows.
``listwise`` minimises choice cross-entropy averaged over N whole slates; its
outside (no-copy) alternative has fixed logit zero. The two data losses are
identical for K=1. For K>1 their numerical scales are different, so they must not
be compared as if they were the same metric. Validation/checkpoint selection
uses the unregularised loss of the configured objective.

The training objective adds 0.5 * regularization * sum(parameter**2), summed
over P, Q, bu and bi, without division by sample count or parameter count. b0 is
not regularised. Equal regularization values therefore mean the same explicit
penalty, not necessarily the same effective strength across the two objectives.

Only observed users, displayed item IDs and chosen positions are read. No
simulator scores, choice probabilities or compatibility values enter fitting.
Gradients accumulate through a dense user-item matrix and bincount; no
N-by-K-by-factors intermediate is created. This intentionally small research
implementation assumes the complete user-item score matrix fits in memory.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChoiceMFConfig:
    factors: int = 8
    objective: str = 'listwise'
    epochs: int = 400
    learning_rate: float = .03
    regularization: float = .001
    patience: int = 40
    min_delta: float = 1e-6

    def __post_init__(self):
        for name, minimum in (('factors', 0), ('epochs', 0), ('patience', 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if self.objective not in ('pointwise', 'listwise'):
            raise ValueError("objective must be 'pointwise' or 'listwise'")
        for name in ('learning_rate', 'regularization', 'min_delta'):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < 0
                    or (name == 'learning_rate' and value == 0)):
                raise ValueError(f'{name} must be finite and nonnegative (learning_rate > 0)')


@dataclass(frozen=True)
class _ObservedChoices:
    users: np.ndarray
    items: np.ndarray
    chosen: np.ndarray
    pair_indices: np.ndarray
    counts: np.ndarray
    positives: np.ndarray

    @property
    def n(self):
        return len(self.users)

    @property
    def k(self):
        return self.items.shape[1]


def _sigmoid(values):
    return np.exp(-np.logaddexp(0., -values))


class ChoiceMF:
    """MF for contiguous integer user/item IDs and observed whole slates.

    ``data.users`` has shape (N,), ``data.items`` has shape (N, K), and
    ``data.chosen`` has shape (N,). A chosen position in 0..K-1 identifies the
    copied item; K means no copy. Item IDs must be unique within each slate.
    Repeated users, user-item pairs and whole slates across observations are
    allowed. Identifiers must be in 0..n_users-1 and 0..n_items-1.

    Scores are available before fitting for an explicit initialisation control.
    ``fit`` initialises b0 from the training choice rate only, retains that score
    matrix in ``initial_score_matrix``, includes epoch zero in history and restores
    the best validation checkpoint. An epoch-zero result is not hidden.
    ``factors=0`` is the same model with only b0, bu and bi.
    """

    _HISTORY_COLUMNS = ('epoch', 'train_loss', 'validation_loss', 'train_objective')

    def __init__(self, n_users: int, n_items: int,
                 config: ChoiceMFConfig | None = None, seed: int = 42):
        for name, value in (('n_users', n_users), ('n_items', n_items)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if config is not None and not isinstance(config, ChoiceMFConfig):
            raise ValueError('config must be a ChoiceMFConfig')
        self.n_users, self.n_items, self.seed = int(n_users), int(n_items), int(seed)
        self.config = config or ChoiceMFConfig()
        rng = np.random.default_rng(self.seed)
        self.params = {
            'P': rng.normal(0., .05, (self.n_users, self.config.factors)),
            'Q': rng.normal(0., .05, (self.n_items, self.config.factors)),
            'bu': np.zeros(self.n_users),
            'bi': np.zeros(self.n_items),
            'b0': np.zeros(1),
        }
        self.history = pd.DataFrame(columns=self._HISTORY_COLUMNS)
        self.best_epoch = 0
        self.best_validation_loss = None
        self.initial_score_matrix = None
        self.is_fitted = False

    def _prepare(self, data) -> _ObservedChoices:
        if isinstance(data, _ObservedChoices):
            if data.counts.shape != (self.n_users, self.n_items):
                raise ValueError('Prepared data has incompatible catalogue dimensions')
            return data
        try:
            users, items, chosen = (np.asarray(getattr(data, name))
                                    for name in ('users', 'items', 'chosen'))
        except AttributeError as exc:
            raise ValueError('Observed data must provide users, items and chosen arrays') from exc
        if users.ndim != 1 or len(users) == 0:
            raise ValueError('users must be a non-empty one-dimensional integer array')
        if items.ndim != 2 or items.shape[0] != len(users) or items.shape[1] < 1:
            raise ValueError('items must have shape (number of users, positive slate size)')
        if chosen.shape != users.shape:
            raise ValueError('chosen must have the same one-dimensional shape as users')
        for name, values in (('users', users), ('items', items), ('chosen', chosen)):
            if values.dtype.kind not in 'iu':
                raise ValueError(f'{name} must contain integers, not floats or booleans')
        if np.any(users < 0) or np.any(users >= self.n_users):
            raise ValueError('Observed user ID is outside the known catalogue')
        if np.any(items < 0) or np.any(items >= self.n_items):
            raise ValueError('Observed item ID is outside the known catalogue')
        k = items.shape[1]
        if np.any(chosen < 0) or np.any(chosen > k):
            raise ValueError('chosen must be a position in 0..K, with K denoting no copy')
        if k > 1 and np.any(np.diff(np.sort(items, axis=1), axis=1) == 0):
            raise ValueError('Item IDs must be unique within each observed slate')
        users, items, chosen = (values.astype(np.int64, copy=True)
                                for values in (users, items, chosen))
        pair_indices = users[:, None] * self.n_items + items
        counts = np.bincount(pair_indices.ravel(), minlength=self.n_users * self.n_items)
        copied = np.flatnonzero(chosen < k)
        positive_pairs = pair_indices[copied, chosen[copied]]
        positives = np.bincount(positive_pairs, minlength=self.n_users * self.n_items)
        return _ObservedChoices(users, items, chosen, pair_indices,
                                counts.reshape(self.n_users, self.n_items),
                                positives.reshape(self.n_users, self.n_items))

    def score_matrix(self) -> np.ndarray:
        """Return raw user-item logits, including before fitting."""
        p = self.params
        return p['P'] @ p['Q'].T + p['bu'][:, None] + p['bi'][None, :] + p['b0'][0]

    def score(self, user_id: int, strategy_ids: np.ndarray) -> np.ndarray:
        """Return raw scores in requested item order; no softmax is applied."""
        if (isinstance(user_id, bool) or not isinstance(user_id, Integral)
                or not 0 <= user_id < self.n_users):
            raise ValueError('user_id must be an integer in the known catalogue')
        ids = np.asarray(strategy_ids)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu'
                or np.any(ids < 0) or np.any(ids >= self.n_items)):
            raise ValueError('strategy_ids must be a one-dimensional array of known integer IDs')
        p = self.params
        return p['P'][user_id] @ p['Q'][ids].T + p['bu'][user_id] + p['bi'][ids] + p['b0'][0]

    def _data_loss(self, data: _ObservedChoices, scores: np.ndarray,
                   gradient: bool = False):
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite MF scores; inspect parameters and learning rate')
        if self.config.objective == 'pointwise':
            denominator = data.n * data.k
            loss = np.sum(data.counts * np.logaddexp(0., scores) - data.positives * scores)
            derivative = ((data.counts * _sigmoid(scores) - data.positives) / denominator
                          if gradient else None)
            return float(loss / denominator), derivative
        shown = scores.ravel()[data.pair_indices]
        # Include the outside score (zero) when stabilising the normaliser.
        maximum = np.maximum(shown.max(axis=1), 0.)
        masses = np.exp(shown - maximum[:, None])
        denominator = masses.sum(axis=1) + np.exp(-maximum)
        log_normaliser = maximum + np.log(denominator)
        picked = np.zeros(data.n)
        copied = np.flatnonzero(data.chosen < data.k)
        picked[copied] = shown[copied, data.chosen[copied]]
        loss = float(np.mean(log_normaliser - picked))
        derivative = None
        if gradient:
            probabilities = masses / denominator[:, None]
            expected = np.bincount(data.pair_indices.ravel(), weights=probabilities.ravel(),
                                   minlength=self.n_users * self.n_items)
            derivative = (expected.reshape(self.n_users, self.n_items) - data.positives) / data.n
        return loss, derivative

    def _penalty(self):
        return .5 * self.config.regularization * sum(
            float(np.sum(value**2)) for name, value in self.params.items() if name != 'b0')

    def loss(self, data, regularized: bool = False) -> float:
        """Evaluate the configured observed-data loss (no diagnostic truth needed)."""
        prepared = self._prepare(data)
        result, _ = self._data_loss(prepared, self.score_matrix())
        return result + self._penalty() if regularized else result

    def _loss_and_gradients(self, data):
        prepared = self._prepare(data)
        loss, derivative = self._data_loss(prepared, self.score_matrix(), gradient=True)
        p = self.params
        gradients = {
            'P': derivative @ p['Q'],
            'Q': derivative.T @ p['P'],
            'bu': derivative.sum(axis=1),
            'bi': derivative.sum(axis=0),
            'b0': np.asarray([derivative.sum()]),
        }
        for name, values in p.items():
            if name != 'b0':
                gradients[name] += self.config.regularization * values
        return loss + self._penalty(), gradients

    def fit(self, train, validation) -> 'ChoiceMF':
        """Fit once using whole observed slates and validation-only early stopping."""
        if self.is_fitted:
            raise ValueError('Create a fresh model for a new fit; incremental training is not implemented')
        train, validation = self._prepare(train), self._prepare(validation)
        any_copy = float(np.mean(train.chosen < train.k))
        if self.config.objective == 'pointwise':
            rate = np.clip(any_copy / train.k, 1e-6, 1. - 1e-6)
            self.params['b0'][0] = np.log(rate) - np.log1p(-rate)
        else:
            rate = np.clip(any_copy, 1e-6, 1. - 1e-6)
            self.params['b0'][0] = np.log(rate) - np.log1p(-rate) - np.log(train.k)
        self.initial_score_matrix = self.score_matrix().copy()
        moments = {name: np.zeros_like(value) for name, value in self.params.items()}
        squares = {name: np.zeros_like(value) for name, value in self.params.items()}
        history, wait = [], 0
        best_loss = float('inf')
        best = {name: value.copy() for name, value in self.params.items()}
        for epoch in range(self.config.epochs + 1):
            if epoch:
                _, gradients = self._loss_and_gradients(train)
                for name, grad in gradients.items():
                    moments[name] = .9 * moments[name] + .1 * grad
                    squares[name] = .999 * squares[name] + .001 * grad**2
                    corrected_m = moments[name] / (1. - .9**epoch)
                    corrected_v = squares[name] / (1. - .999**epoch)
                    self.params[name] -= (self.config.learning_rate * corrected_m
                                          / (np.sqrt(corrected_v) + 1e-8))
            scores = self.score_matrix()
            train_loss, _ = self._data_loss(train, scores)
            val_loss, _ = self._data_loss(validation, scores)
            objective = train_loss + self._penalty()
            if not np.isfinite([train_loss, val_loss, objective]).all():
                raise ValueError('Non-finite training loss; inspect data and learning rate')
            history.append({'epoch': epoch, 'train_loss': train_loss,
                            'validation_loss': val_loss, 'train_objective': objective})
            if val_loss < best_loss - self.config.min_delta:
                best_loss, wait, self.best_epoch = val_loss, 0, epoch
                best = {name: value.copy() for name, value in self.params.items()}
            else:
                wait += 1
            if wait >= self.config.patience:
                break
        self.params = best
        self.best_validation_loss = best_loss
        self.history = pd.DataFrame(history, columns=self._HISTORY_COLUMNS)
        self.is_fitted = True
        return self

    def save(self, path: str | Path) -> None:
        """Save the selected checkpoint and diagnostics without overwriting a file."""
        if not self.is_fitted:
            raise ValueError('Fit the model before saving a selected checkpoint')
        metadata = json.dumps({'format_version': 1, 'model': 'ChoiceMF',
                               'n_users': self.n_users, 'n_items': self.n_items,
                               'config': asdict(self.config), 'seed': self.seed,
                               'best_epoch': self.best_epoch,
                               'best_validation_loss': self.best_validation_loss})
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, **self.params, metadata=np.asarray(metadata),
                                history=self.history.to_numpy(dtype=float),
                                initial_score_matrix=self.initial_score_matrix)

    @classmethod
    def load(cls, path: str | Path) -> 'ChoiceMF':
        """Restore parameters, objective and best-checkpoint diagnostics."""
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved['metadata']))
            if metadata.get('format_version') != 1 or metadata.get('model') != 'ChoiceMF':
                raise ValueError('Unsupported ChoiceMF checkpoint version or model')
            model = cls(metadata['n_users'], metadata['n_items'],
                        ChoiceMFConfig(**metadata['config']), metadata['seed'])
            for name, expected in model.params.items():
                values = np.asarray(saved[name], dtype=float)
                if values.shape != expected.shape or not np.isfinite(values).all():
                    raise ValueError(f'Invalid checkpoint parameter: {name}')
                model.params[name] = values.copy()
            history = np.asarray(saved['history'], dtype=float)
            if (history.ndim != 2 or history.shape[1] != len(model._HISTORY_COLUMNS)
                    or len(history) == 0 or not np.isfinite(history).all()
                    or not np.array_equal(history[:, 0], np.arange(len(history)))):
                raise ValueError('Invalid checkpoint training history')
            best_epoch = metadata['best_epoch']
            best_loss = metadata['best_validation_loss']
            if (isinstance(best_epoch, bool) or not isinstance(best_epoch, Integral)
                    or not 0 <= best_epoch < len(history)
                    or not isinstance(best_loss, Real) or not np.isfinite(best_loss)
                    or not np.isclose(history[best_epoch, 2], best_loss)):
                raise ValueError('Invalid checkpoint selection metadata')
            initial = np.asarray(saved['initial_score_matrix'], dtype=float)
            if initial.shape != (model.n_users, model.n_items) or not np.isfinite(initial).all():
                raise ValueError('Invalid checkpoint initial scores')
        model.history = pd.DataFrame(history, columns=model._HISTORY_COLUMNS)
        model.history['epoch'] = model.history['epoch'].astype(int)
        model.best_epoch, model.best_validation_loss = int(best_epoch), float(best_loss)
        model.initial_score_matrix = initial.copy()
        model.is_fitted = True
        return model

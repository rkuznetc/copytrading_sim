"""Controlled, frozen-history diagnostics; no federated or closed-loop training.

Every model family selects its checkpoint and regularisation on observed
validation responses only. Evaluation probabilities never enter fitting.
The domain test population is an independent uniform-exposure sample, shared
by every history length and historical logging policy within a world.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import time

import numpy as np
import pandas as pd
import yaml

from copytrading_sim.diagnostics.data import (
    ObservedChoices, make_control_world, make_domain_world, sample_logs,
)
from copytrading_sim.diagnostics.evaluation import (
    evaluate_scores, evaluate_random, scores_to_choice_probabilities,
)
from copytrading_sim.models.choice_mf import ChoiceMF, ChoiceMFConfig
from copytrading_sim.models.mf import LogisticMF, MFConfig
from copytrading_sim.models.profile_logistic import ProfileLogistic
from copytrading_sim.provenance import environment_provenance, source_provenance, sha256_file


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(_jsonable(value), ensure_ascii=False,
                                   indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _save_log(path, log):
    np.savez_compressed(path, users=log.observed.users, items=log.observed.items,
                        chosen=log.observed.chosen, probabilities=log.probabilities,
                        utilities=log.utilities, timestamps=log.timestamps,
                        metadata=np.asarray(json.dumps(log.metadata)))


def _save_world(folder, world):
    folder.mkdir(exist_ok=True, parents=True)
    world.users.to_csv(folder/'users.csv', index=False)
    world.strategies.to_csv(folder/'strategies.csv', index=False)
    np.savez_compressed(folder/'world.diagnostic.npz', compatibility=world.compatibility,
                        utility=world.utility, logging_scores=world.logging_scores)
    _json(folder/'world.json', {'metadata': world.metadata, 'config': world.config})


def _frame(observed):
    n, k = observed.items.shape
    y = np.zeros((n,k), dtype=np.int64)
    positive = observed.chosen < k
    y[np.arange(n)[positive], observed.chosen[positive]] = 1
    return pd.DataFrame({'user_id': np.repeat(observed.users,k),
                         'strategy_id': observed.items.ravel(), 'copied': y.ravel()})


def _bce(scores, observed, truth=None):
    z = scores[observed.users[:, None], observed.items]
    if truth is None:
        y = np.zeros_like(z)
        selected = observed.chosen < z.shape[1]
        y[np.arange(len(z))[selected], observed.chosen[selected]] = 1.
    else:
        y = truth[:, :-1]
    per_slate = np.mean(np.logaddexp(0., z) - y*z, axis=1)
    sums = np.bincount(observed.users, weights=per_slate, minlength=len(scores))
    count = np.bincount(observed.users, minlength=len(scores))
    return float(np.mean(sums[count>0]/count[count>0]))


def _select_model(method, world, train, validation, cfg, seed, folder):
    folder.mkdir(exist_ok=True)
    trial_rows, history_rows = [], []
    best, best_loss = None, float('inf')
    started = time.monotonic()
    if method == 'profile_logistic':
        for trial, c in enumerate(cfg['feature_C']):
            model = ProfileLogistic(world.users, world.strategies, C=c).fit(train)
            loss = model.loss(validation)
            trial_rows.append({'trial': trial, 'C': c, 'validation_loss': loss,
                               'criterion': 'observed validation BCE'})
            if loss < best_loss:
                best, best_loss = model, loss
        best.save(folder/'model.json')
        summary = {'selected_C': best.C, 'best_epoch': None}
    else:
        objective = 'listwise' if method.endswith('slate') else 'pointwise'
        factors = 0 if method.startswith('bias') else cfg['factors']
        # Give nonpersonal and personalised models the same validation search budget.
        regularizations = cfg['regularizations']
        for trial, reg in enumerate(regularizations):
            params = ChoiceMFConfig(factors=factors, objective=objective,
                epochs=cfg['epochs'], learning_rate=cfg['learning_rate'],
                regularization=reg, patience=cfg['patience'], min_delta=cfg['min_delta'])
            model = ChoiceMF(world.n_users, world.n_items, params, seed=seed).fit(train, validation)
            loss = model.loss(validation)
            trial_rows.append({'trial': trial, 'regularization': reg,
                'validation_loss': loss, 'best_epoch': model.best_epoch,
                'epochs_executed': int(model.history.epoch.max()), 'objective': objective})
            hist = model.history.copy()
            hist['trial'], hist['regularization'] = trial, reg
            history_rows.append(hist)
            if loss < best_loss:
                best, best_loss = model, loss
        best.save(folder/'model.npz')
        pd.concat(history_rows, ignore_index=True).to_csv(folder/'training.csv', index=False)
        summary = {'best_epoch': best.best_epoch, 'selected_regularization': best.config.regularization,
                   'objective': objective, 'factors': factors,
                   'epochs_executed': int(best.history.epoch.max())}
    pd.DataFrame(trial_rows).to_csv(folder/'validation_trials.csv', index=False)
    summary.update({'validation_loss': best_loss, 'fit_seconds': time.monotonic()-started,
                    'selection': 'validation only; no simulator truth or test outcomes'})
    _json(folder/'selection.json', summary)
    return best, summary


def _baseline_scores(world, train):
    u, items, choices = train.users, train.items, train.chosen
    k = items.shape[1]
    shown = np.bincount(items.ravel(), minlength=world.n_items)
    positive = choices < k
    copied = np.bincount(items[np.arange(len(u))[positive], choices[positive]],
                         minlength=world.n_items)
    ctr = (copied+.5)/(shown+1.)
    broadcast = lambda values: np.broadcast_to(values, (world.n_users, world.n_items)).copy()
    return {
        'popularity_public': broadcast(world.strategies.sort_values('strategy_id').popularity_score.to_numpy()),
        'popularity_train': broadcast(copied),
        'item_ctr': broadcast(ctr),
        'compatibility_oracle': world.compatibility,
        'utility_oracle': world.utility,
        'mixed_score_topk': world.logging_scores,
    }


def _run_cell(folder, world, train_log, val_log, test_log, context, config,
              *, control=False, resume=False, progress=print):
    done = folder/'done.json'
    if resume and done.exists():
        progress(f"Resume completed cell: {folder.name}")
        return json.loads(done.read_text())['rows']
    folder.mkdir(exist_ok=True, parents=True)
    if (folder/'models').exists():
        raise ValueError(f'Incomplete cell exists: {folder}; use a new run ID or inspect it')
    (folder/'models').mkdir()
    cfg = config['model']
    train, validation, test = train_log.observed, val_log.observed, test_log.observed
    k, catalog_k = config['evaluation']['choice_k'], config['evaluation']['catalog_k']
    seed = context['seed']
    rows, per_user = [], []

    def evaluate(name, scores=None, model=None, selection=None, choice_prob=None, random=False):
        if random:
            metrics, users = evaluate_random(test_log, world, seed+50000, k=k, catalog_k=catalog_k)
        else:
            metrics, users = evaluate_scores(scores, test_log, world, k=k, catalog_k=catalog_k,
                                              choice_probabilities=choice_prob)
        if model is not None and hasattr(model, 'loss'):
            metrics['test_objective_loss'] = model.loss(test)
        if model is not None and (isinstance(model, ProfileLogistic)
                or (isinstance(model, ChoiceMF) and model.config.objective == 'pointwise')):
            metrics['test_bce'] = _bce(scores, test)
            metrics['expected_test_bce'] = _bce(scores, test, test_log.probabilities)
        row = {**context, 'method': name, **metrics, **(selection or {})}
        rows.append(row)
        for key, value in {**context, 'method': name}.items():
            users[key] = value
        per_user.append(users)

    evaluate('random', random=True)
    for name, scores in _baseline_scores(world, train).items():
        evaluate(name, scores)

    initial = ChoiceMF(world.n_users, world.n_items, ChoiceMFConfig(factors=cfg['factors'], epochs=0), seed=seed)
    evaluate('initial_mf', initial.score_matrix())
    methods = ['bias_bce', 'bias_slate', 'mf_bce', 'mf_slate']
    if not control:
        methods.append('profile_logistic')
    permutation = np.random.default_rng(seed+61000).permutation(world.n_users)
    for method in methods:
        progress(f"{context['scenario']} seed={seed} logger={context['logger']} "
                 f"history={context['train_steps']} method={method}")
        model, selection = _select_model(method, world, train, validation,
                                         cfg, seed, folder/'models'/method)
        scores = model.score_matrix()
        choice_prob = None
        if isinstance(model, ChoiceMF) and model.config.objective == 'listwise':
            choice_prob = scores_to_choice_probabilities(scores, test_log)
        elif test.items.shape[1] == 1:
            probability = np.exp(-np.logaddexp(0., -scores[test.users, test.items[:,0]]))
            choice_prob = np.column_stack([probability, 1-probability])
        evaluate(method, scores, model, selection, choice_prob)
        if method in ('mf_bce', 'mf_slate', 'profile_logistic'):
            evaluate(method+'_permuted_users', scores[permutation])

    if control:
        # Original delivered mini-batch implementation remains an explicit bridge.
        original = LogisticMF(np.arange(world.n_users), np.arange(world.n_items),
            MFConfig(factors=cfg['factors'], epochs=80, batch_size=512,
                     learning_rate=.015, regularization=.0001, patience=10), seed=seed)
        original.fit(_frame(train), _frame(validation))
        original.save(folder/'models'/'legacy_mf.npz')
        original.history.to_csv(folder/'models'/'legacy_training.csv', index=False)
        scores = np.array([original.score(u, np.arange(world.n_items)) for u in range(world.n_users)])
        evaluate('legacy_mf', scores, selection={'best_epoch': original.best_epoch,
                                                'test_bce': _bce(scores, test)})
        if test.items.shape[1] > 1:
            # Destroy user identity association in TRAIN only; test stays unchanged.
            rng = np.random.default_rng(seed+62000)
            scrambled = ObservedChoices(rng.permutation(train.users), train.items, train.chosen)
            negative, selection = _select_model('mf_slate', world, scrambled, validation,
                cfg, seed, folder/'models'/'negative_control')
            evaluate('negative_control', negative.score_matrix(), negative, selection,
                     scores_to_choice_probabilities(negative.score_matrix(), test_log))

    pd.DataFrame(rows).to_csv(folder/'metrics.csv', index=False)
    pd.concat(per_user, ignore_index=True).to_csv(folder/'per_user.csv.gz', index=False, compression='gzip')
    _json(folder/'done.json', {'context': context, 'rows': rows})
    return rows


def _sample(world, spec, count, k, policy, seed, start):
    return sample_logs(world, count, k, policy=policy, seed=seed,
        temperature=spec['temperature'], noise_std=spec['noise_std'],
        no_copy_bias=spec['no_copy_bias'], start_step=start)


def run_diagnostics(config: dict, output: str | Path, *, resume=False, progress=print):
    root = Path(output).resolve()
    canonical = json.dumps(config, sort_keys=True).encode()
    config_hash = hashlib.sha256(canonical).hexdigest()
    if root.exists():
        if not resume:
            raise FileExistsError(f'Output exists: {root}')
        old = json.loads((root/'protocol.json').read_text())
        if old['config_sha256'] != config_hash:
            raise ValueError('Resume requires identical protocol configuration')
        if old['source']['source_sha256'] != source_provenance()['source_sha256']:
            raise ValueError('Resume requires unchanged Python source; use a new output directory')
    else:
        root.mkdir(parents=True)
        (root/'config.resolved.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        _json(root/'protocol.json', {'config_sha256': config_hash,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'source': source_provenance(), 'environment': environment_provenance(),
            'seeds': config['seeds'], 'status': 'running',
            'test': 'Fixed independent uniform-exposure logs shared across all historical loggers and lengths',
            'selection': 'Minimum family-specific observed validation loss; simulator truth is evaluation-only',
            'old_comparison': 'New test population and optimiser: do not treat change from old report as isolated loss effect',
            'uncertainty': 'Mean and sample std over world seeds, not a confidence interval'})
    all_rows = []
    control, domain = config['control'], config['domain']
    for seed in config['seeds']:
        control_world = make_control_world(seed, control['n_users'], control['n_items'], control['latent_factors'])
        control_root = root/f'control_seed_{seed}'
        _save_world(control_root, control_world)
        for k in control['slate_sizes']:
            parent = control_root/f'k{k}'
            parent.mkdir(exist_ok=True)
            train_log = _sample(control_world, control, control['train_steps'], k, 'uniform', seed+1000+k, 0)
            val_log = _sample(control_world, control, control['validation_steps'], k, 'uniform', seed+2000+k, control['train_steps'])
            test_log = _sample(control_world, control, control['test_steps'], k, 'uniform', seed+3000+k,
                               control['train_steps']+control['validation_steps'])
            for name, log in [('train',train_log),('validation',val_log),('test',test_log)]:
                _save_log(parent/f'{name}.diagnostic.npz', log)
            context = {'scenario': f'control_k{k}', 'seed': seed, 'logger': 'uniform',
                       'train_steps': control['train_steps'], 'slate_size': k}
            all_rows += _run_cell(parent/'experiment', control_world, train_log, val_log, test_log,
                                  context, config, control=True, resume=resume, progress=progress)
            pd.DataFrame(all_rows).to_csv(root/'metrics_per_world.partial.csv', index=False)

        world = make_domain_world(seed, domain['n_users'], domain['n_items'])
        parent = root/f'domain_seed_{seed}'
        _save_world(parent, world)
        k = domain['slate_size']
        max_steps = max(domain['train_steps'])
        val_log = _sample(world, domain, domain['validation_steps'], k, domain['evaluation_policy'], seed+4000, max_steps)
        test_log = _sample(world, domain, domain['test_steps'], k, domain['evaluation_policy'], seed+5000,
                           max_steps+domain['validation_steps'])
        _save_log(parent/'validation.diagnostic.npz', val_log)
        _save_log(parent/'test.diagnostic.npz', test_log)
        for policy_number, policy in enumerate(domain['logging_policies']):
            train_log = _sample(world, domain, max_steps, k, policy, seed+6000+policy_number, 0)
            _save_log(parent/f'train_{policy}.diagnostic.npz', train_log)
            for history in domain['train_steps']:
                context = {'scenario': 'domain', 'seed': seed, 'logger': policy,
                           'train_steps': history, 'slate_size': k}
                subset = train_log.subset(train_log.timestamps < history)
                all_rows += _run_cell(parent/f'{policy}_{history}', world, subset, val_log, test_log,
                                      context, config, resume=resume, progress=progress)
                pd.DataFrame(all_rows).to_csv(root/'metrics_per_world.partial.csv', index=False)

    frame = pd.DataFrame(all_rows)
    frame.to_csv(root/'metrics_per_world.csv', index=False)
    keys = ['scenario', 'logger', 'train_steps', 'slate_size', 'method']
    excluded = set(keys + ['seed','objective','selection'])
    metric_columns = [c for c in frame if c not in excluded and pd.api.types.is_numeric_dtype(frame[c])]
    long = frame.melt(id_vars=keys+['seed'], value_vars=metric_columns, var_name='metric', value_name='value')
    aggregate = long.groupby(keys+['metric'], dropna=False).value.agg(['mean','std','count']).reset_index()
    aggregate.to_csv(root/'metrics_aggregate.csv', index=False)
    deltas = []
    for context, group in frame.groupby(['scenario','logger','train_steps','seed']):
        for reference in ('random','bias_slate','bias_bce'):
            ref = group[group.method.eq(reference)]
            if ref.empty:
                continue
            ref = ref.iloc[0]
            for _, row in group.iterrows():
                for metric in ['choice_ndcg3','expected_choice_ndcg3','compatibility_at_10','utility_at_10']:
                    if metric in row and pd.notna(row[metric]) and pd.notna(ref[metric]):
                        deltas.append({**dict(zip(['scenario','logger','train_steps','seed'],context)),
                            'method': row.method, 'reference': reference, 'metric': metric,
                            'difference': row[metric]-ref[metric]})
    pd.DataFrame(deltas).to_csv(root/'paired_differences.csv', index=False)
    manifest = json.loads((root/'protocol.json').read_text())
    manifest.update({'status': 'complete', 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
        'files': {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob('*'))
                  if p.is_file() and p.name != 'protocol.json'}})
    _json(root/'protocol.json', manifest)
    progress(f'Completed diagnostics: {root}')
    return root

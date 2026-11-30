#!/usr/bin/env python3
"""Render the five prespecified diagnostic figures from a completed result table.

Usage:
    python scripts/plot_diagnostics.py --input artifacts/diagnostics/run \
        --output artifacts/diagnostics/run/figures

Only metrics_per_world.csv is read: partial tables are never used. Every point
is a mean over the recorded world seeds; uncertainty is the sample standard
deviation (ddof=1), not a confidence interval. With one world, no error bar is
invented. The displayed methods are fixed below, never selected by test scores.
The script does not fit models, regenerate responses or alter experiment data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd


COLORS = {
    'random': '#707A89',
    'popularity_train': '#D28D00',
    'bias_slate': '#8B6BB1',
    'mf_bce': '#0072B2',
    'mf_slate': '#009E73',
    'profile_logistic': '#D55E00',
    'legacy_mf': '#4C617B',
    'negative_control': '#BA6C8F',
    'compatibility_oracle': '#202A37',
    'utility_oracle': '#9C755F',
    'behavior_oracle': '#202A37',
}
LABELS = {
    'random': 'Случайный порядок',
    'popularity_train': 'Популярность по истории',
    'bias_slate': 'Без скрытых факторов',
    'mf_bce': 'MF: бинарная цель',
    'mf_slate': 'MF: выбор из списка',
    'profile_logistic': 'По признакам профиля',
    'legacy_mf': 'Исходная MF',
    'negative_control': 'Перемешивание при обучении',
    'compatibility_oracle': 'Ориентир по совместимости',
    'utility_oracle': 'Заданные оценки без шума',
    'behavior_oracle': 'Ориентир с учётом шума',
}
HISTORY_METHODS = ('random', 'popularity_train', 'bias_slate',
                   'mf_bce', 'mf_slate', 'profile_logistic')
LOGGERS = (('uniform', 'Равномерные исторические показы'),
           ('mixed', 'Смешанные исторические показы'))
FORMAT_DECIMAL = FuncFormatter(lambda value, _position: f'{value:.2f}'.replace('.', ','))


def _style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.titleweight': 'semibold',
        'axes.labelsize': 11,
        'axes.edgecolor': '#AAB1B9',
        'axes.linewidth': .7,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'axes.facecolor': '#FFFFFF',
        'figure.facecolor': '#FFFFFF',
        'text.color': '#182230',
        'axes.labelcolor': '#344054',
        'xtick.color': '#475467',
        'ytick.color': '#475467',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9.5,
        'legend.frameon': False,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'savefig.dpi': 220,
    })


def _load(input_path: Path) -> pd.DataFrame:
    path = input_path / 'metrics_per_world.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Completed result table not found: {path}')
    table = pd.read_csv(path)
    required = {
        'scenario', 'seed', 'logger', 'train_steps', 'slate_size', 'method',
        'choice_ndcg3', 'expected_choice_ndcg3', 'oracle_expected_choice_ndcg3',
        'compatibility_at_10', 'utility_at_10', 'analytical_random_ndcg',
    }
    missing = required - set(table)
    if missing:
        raise ValueError(f'Result table lacks required columns: {sorted(missing)}')
    if table.empty:
        raise ValueError('Result table is empty')
    keys = ['scenario', 'seed', 'logger', 'train_steps', 'slate_size', 'method']
    if table.duplicated(keys).any():
        raise ValueError('Duplicate world/method rows would invalidate error bars')
    for name in required - {'scenario', 'logger', 'method'}:
        table[name] = pd.to_numeric(table[name], errors='raise')
    for name in ('seed', 'train_steps', 'slate_size'):
        if table[name].isna().any() or not np.equal(table[name], np.floor(table[name])).all():
            raise ValueError(f'{name} must contain finite integer values')
    return table


def _values(frame: pd.DataFrame, method: str, metric: str) -> pd.Series:
    rows = frame.loc[frame.method.eq(method), ['seed', metric]].copy()
    if rows.empty or rows.seed.duplicated().any():
        raise ValueError(f'Expected one row per world for {method}/{metric}')
    values = rows.set_index('seed')[metric].sort_index()
    expected_seeds = set(frame.seed.unique())
    if set(values.index) != expected_seeds or not np.isfinite(values).all():
        raise ValueError(f'Incomplete/nonfinite world values for {method}/{metric}')
    return values


def _stats(values: pd.Series) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else np.nan


def _error(sd: float):
    return sd if np.isfinite(sd) else None


def _n_text(frame: pd.DataFrame) -> str:
    count = int(frame.seed.nunique())
    if count == 1:
        return 'Один синтетический мир: разброс между мирами не оценён.'
    return (f'Средние по {count} синтетическим мирам; отрезки — ±1 выборочное '
            'стандартное отклонение, не доверительные интервалы.')


def _title(fig, title: str, subtitle: str = ''):
    fig.text(.055, .968, title, fontsize=17, fontweight='bold', va='top', ha='left')
    if subtitle:
        fig.text(.055, .919, subtitle, fontsize=10.5, color='#667085', va='top', ha='left')


def _caption(fig, paragraphs: list[str], y: float = .035):
    lines = []
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(paragraph, width=151, break_long_words=False))
    fig.text(.055, y, '\n'.join(lines), fontsize=9, color='#667085',
             ha='left', va='bottom', linespacing=1.4)


def _save(fig, output: Path, name: str):
    output.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        target = output / f'{name}.{extension}'
        fig.savefig(target, dpi=220, bbox_inches='tight', pad_inches=.13, facecolor='white')
        print(target)
    plt.close(fig)


def _axis(ax, *, horizontal=False):
    ax.grid(axis='x' if horizontal else 'y', color='#E7EBEF', linewidth=.75)
    if horizontal:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FORMAT_DECIMAL)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FORMAT_DECIMAL)


def _reference(ax, values: pd.Series, label: str, color: str, *, horizontal=False,
               linestyle='--', band=True):
    mean, sd = _stats(values)
    if horizontal:
        line = ax.axvline(mean, color=color, linestyle=linestyle, linewidth=1.5, label=label)
        if band and np.isfinite(sd) and sd > 0:
            ax.axvspan(mean-sd, mean+sd, color=color, alpha=.07, linewidth=0)
    else:
        line = ax.axhline(mean, color=color, linestyle=linestyle, linewidth=1.5, label=label)
        if band and np.isfinite(sd) and sd > 0:
            ax.axhspan(mean-sd, mean+sd, color=color, alpha=.07, linewidth=0)
    return line


def plot_control(table: pd.DataFrame, output: Path):
    methods = ('random', 'bias_slate', 'legacy_mf', 'mf_bce', 'mf_slate', 'negative_control')
    subsets = [table[table.scenario.eq(f'control_k{k}')] for k in (1, 5)]
    if any(frame.empty for frame in subsets):
        raise ValueError('The control figure requires control_k1 and control_k5 results')
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.1), sharey=True)
    fig.subplots_adjust(left=.265, right=.97, bottom=.285, top=.805, wspace=.21)
    _title(fig, 'Восстанавливается ли заданный персональный сигнал?',
           'Контрольная среда с известными скрытыми предпочтениями; MF — матричная факторизация')
    panels = [
        ('utility_at_10', 'Один кандидат и отказ: K = 1', 'Заданная полезность U@10'),
        ('expected_choice_ndcg3', 'Выбор из пяти стратегий: K = 5', 'Ожидаемая NDCG@3'),
    ]
    for ax, frame, (metric, title, xlabel) in zip(axes, subsets, panels):
        _axis(ax, horizontal=True)
        for position, method in enumerate(methods):
            if method == 'negative_control' and frame.slate_size.iloc[0] == 1:
                ax.text(.51, position, 'не предусмотрен при K = 1', fontsize=9,
                        color='#8C96A3', ha='center', va='center',
                        transform=ax.get_yaxis_transform())
                continue
            mean, sd = _stats(_values(frame, method, metric))
            ax.errorbar(mean, position, xerr=_error(sd), fmt='o', color=COLORS[method],
                        markersize=7.5, elinewidth=1.5, capsize=3.5, linewidth=0, zorder=3)
        if metric == 'utility_at_10':
            reference = _values(frame, 'utility_oracle', metric)
        else:
            reference = _values(frame, 'random', 'oracle_expected_choice_ndcg3')
        _reference(ax, reference, 'Ориентир по заданным предпочтениям',
                   COLORS['behavior_oracle'], horizontal=True)
        ax.set_title(title, pad=13)
        ax.set_xlabel(xlabel, labelpad=9)
        ax.set_yticks(np.arange(len(methods)), [LABELS[m] for m in methods])
        ax.set_ylim(len(methods)-.45, -.6)
        ax.margins(x=.09)
    axes[1].tick_params(axis='y', left=False)
    fig.legend([Line2D([0], [0], color=COLORS['behavior_oracle'], linestyle='--')],
               ['Пунктир — ориентир с известными предпочтениями'],
               loc='lower center', bbox_to_anchor=(.59, .145), fontsize=10)
    _caption(fig, [
        _n_text(subsets[0]),
        'Независимые равномерные тестовые показы. При K = 1 ранжирования внутри показа нет: '
        'слева оценивается выбор лучших стратегий из полного каталога.',
        'Отрицательный контроль справа перемешивает пользователей только в обучающей истории. '
        'Это проверка восстановления синтетического сигнала, а не реалистичности рынка.',
    ])
    _save(fig, output, '01_control_recovery')


def _history_panel(ax, frame: pd.DataFrame, metric: str):
    steps = sorted(frame.train_steps.unique())
    for method in HISTORY_METHODS:
        points = [_stats(_values(frame[frame.train_steps.eq(step)], method, metric)) for step in steps]
        means, sds = np.asarray(points).T
        ax.errorbar(steps, means, yerr=None if np.isnan(sds).all() else sds,
                    color=COLORS[method], marker='o', markersize=5,
                    linewidth=1.9, elinewidth=1., capsize=3.,
                    linestyle=':' if method == 'random' else '-', label=LABELS[method])
    ax.set_xscale('log')
    ax.set_xticks(steps, [str(int(step)) for step in steps])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel('Обучающих списков на пользователя', labelpad=9)
    ax.margins(x=.10)
    _axis(ax)
    return steps


def plot_domain_history(table: pd.DataFrame, output: Path, *, behavior=False):
    domain = table[table.scenario.eq('domain')]
    if domain.empty:
        raise ValueError('Domain history figures require domain results')
    metric = 'expected_choice_ndcg3' if behavior else 'compatibility_at_10'
    title = ('Что даёт увеличение истории: предсказание выбора' if behavior
             else 'Что даёт увеличение истории: пригодность рекомендаций')
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.3), sharey=True)
    fig.subplots_adjust(left=.085, right=.97, bottom=.255, top=.745, wspace=.12)
    _title(fig, title, 'Одинаковые тестовые списки для всех методов, длин истории и исторических политик')
    for ax, (logger, panel_title) in zip(axes, LOGGERS):
        frame = domain[domain.logger.eq(logger)]
        if frame.empty:
            raise ValueError(f'Missing historical logger: {logger}')
        steps = _history_panel(ax, frame, metric)
        reference_frame = frame[frame.train_steps.eq(steps[0])]
        if behavior:
            _reference(ax, _values(reference_frame, 'random', 'oracle_expected_choice_ndcg3'),
                       LABELS['behavior_oracle'], COLORS['behavior_oracle'])
            _reference(ax, _values(reference_frame, 'utility_oracle', metric),
                       LABELS['utility_oracle'], COLORS['utility_oracle'], linestyle=':', band=False)
        else:
            _reference(ax, _values(reference_frame, 'compatibility_oracle', metric),
                       LABELS['compatibility_oracle'], COLORS['compatibility_oracle'])
        ax.set_title(panel_title, pad=12)
    axes[0].set_ylabel('Ожидаемая NDCG@3' if behavior else 'Совместимость C@10', labelpad=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.53, .883),
               ncol=3, columnspacing=1.5, handlelength=2.3, handletextpad=.7)
    caption = [_n_text(domain),
               'Фиксированный независимый тест с равномерными показами; среда синтетическая. '
               'Ось объёма истории — логарифмическая. Все правила и модели ранжируют по своим оценкам.']
    if behavior:
        caption.append('Ожидание рассчитано по вероятностям симулятора на тех же списках с копированием. '
                       'Верхний ориентир знает реализованный шум; модель этих вероятностей не получает.')
    else:
        caption.append('Случайная совместимость рассчитана аналитически по всему каталогу. '
                       'Пунктир — максимум заданной функции совместимости, а не финансовой доходности.')
    _caption(fig, caption)
    _save(fig, output, '03_domain_choice_history' if behavior else '02_domain_compatibility_history')


def plot_personalization(table: pd.DataFrame, output: Path):
    domain = table[table.scenario.eq('domain')]
    history = int(domain.train_steps.max())
    domain = domain[domain.train_steps.eq(history)]
    methods = ('mf_bce', 'mf_slate', 'profile_logistic')
    xlabels = ['MF:\nбинарная цель', 'MF:\nвыбор из списка', 'Признаки\nпрофиля']
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.1), sharey=True)
    fig.subplots_adjust(left=.085, right=.97, bottom=.255, top=.765, wspace=.12)
    _title(fig, 'Используется ли информация о конкретном пользователе?',
           f'История: {history} списков на пользователя; перестановка применяется к готовым оценкам моделей')
    for ax, (logger, panel_title) in zip(axes, LOGGERS):
        frame = domain[domain.logger.eq(logger)]
        _axis(ax)
        for position, method in enumerate(methods):
            original = _values(frame, method, 'compatibility_at_10')
            permuted = _values(frame, method+'_permuted_users', 'compatibility_at_10')
            if not original.index.equals(permuted.index):
                raise ValueError('Personalisation requires paired identical world seeds')
            offsets = np.linspace(-.045, .045, len(original))
            for offset, before, after in zip(offsets, original, permuted):
                ax.plot([position-.17+offset, position+.17+offset], [before, after],
                        color=COLORS[method], alpha=.22, linewidth=.9, zorder=1)
            for shift, values, marker, filled in ((-.17, original, 'o', True),
                                                  (.17, permuted, 's', False)):
                mean, sd = _stats(values)
                ax.errorbar(position+shift, mean, yerr=_error(sd), fmt=marker,
                            color=COLORS[method], markerfacecolor=COLORS[method] if filled else 'white',
                            markeredgewidth=1.8, markersize=8, capsize=4,
                            elinewidth=1.4, zorder=3)
        ax.set_xticks(np.arange(len(methods)), xlabels)
        ax.set_xlim(-.55, len(methods)-.45)
        ax.set_title(panel_title, pad=13)
    axes[0].set_ylabel('Совместимость C@10', labelpad=9)
    fig.legend([
        Line2D([0], [0], marker='o', color='#475467', linestyle='none', markersize=8),
        Line2D([0], [0], marker='s', color='#475467', markerfacecolor='white',
               linestyle='none', markeredgewidth=1.7, markersize=8),
    ], ['Исходное соответствие пользователей', 'После перестановки'],
        loc='upper center', bbox_to_anchor=(.53, .871), ncol=2, columnspacing=3.)
    _caption(fig, [
        _n_text(domain),
        'Тонкие линии соединяют результаты одного и того же мира. Перестановка меняет соответствие '
        'пользователей и рядов готовых оценок; обучение не повторяется.',
        'Тестовые показы фиксированы и равномерны. Изменение совместимости характеризует персонализацию '
        'в синтетической среде, а не доказанную финансовую пользу.',
    ])
    _save(fig, output, '04_personalization_permutation')


def plot_observed_expected(table: pd.DataFrame, output: Path):
    domain = table[table.scenario.eq('domain') & table.logger.eq('mixed')]
    history = int(domain.train_steps.max())
    frame = domain[domain.train_steps.eq(history)]
    methods = ('random', 'bias_slate', 'mf_bce', 'mf_slate', 'profile_logistic')
    xlabels = ['Случайный\nпорядок', 'Без скрытых\nфакторов', 'MF:\nбинарная цель',
               'MF:\nвыбор из списка', 'Признаки\nпрофиля']
    fig, ax = plt.subplots(figsize=(12, 7.1))
    fig.subplots_adjust(left=.085, right=.97, bottom=.26, top=.79)
    _title(fig, 'Наблюдаемое и ожидаемое качество на одних тестовых списках',
           f'Смешанные исторические показы; {history} обучающих списков на пользователя')
    width = .32
    maximum = 0.
    for shift, metric, color, label in (
        (-width/2, 'choice_ndcg3', '#0072B2', 'По наблюдаемому выбору'),
        (width/2, 'expected_choice_ndcg3', '#009E73', 'Ожидание по модели отклика'),
    ):
        points = [_stats(_values(frame, method, metric)) for method in methods]
        means, sds = np.asarray(points).T
        positions = np.arange(len(methods)) + shift
        ax.bar(positions, means, width=width, color=color, label=label, alpha=.88,
               yerr=None if np.isnan(sds).all() else sds, capsize=3.5,
               error_kw={'ecolor': '#344054', 'elinewidth': 1., 'capthick': 1.})
        for x, mean, sd in zip(positions, means, sds):
            top = mean + (sd if np.isfinite(sd) else 0.)
            maximum = max(maximum, top)
            ax.text(x, top+.011, f'{mean:.3f}'.replace('.', ','), fontsize=9,
                    ha='center', va='bottom', color='#344054')
    random_reference = _values(frame, 'random', 'analytical_random_ndcg')
    _reference(ax, random_reference, 'Аналитическая случайная база', '#667085', band=False)
    ax.set_ylim(0, min(1., maximum+.095))
    ax.set_ylabel('NDCG@3 внутри показанного списка', labelpad=9)
    ax.set_xticks(np.arange(len(methods)), xlabels)
    _axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    # Keep the explanation's order: two observed/expected bars, then chance line.
    by_label = dict(zip(labels, handles))
    order = ['По наблюдаемому выбору', 'Ожидание по модели отклика', 'Аналитическая случайная база']
    fig.legend([by_label[label] for label in order], order, loc='upper center',
               bbox_to_anchor=(.53, .87), ncol=3, columnspacing=2.)
    _caption(fig, [
        _n_text(frame),
        'Обе оценки используют одни и те же списки с фактическим копированием. '
        'Вероятности симулятора доступны только оценке, а не обучению.',
        'Случайное ожидаемое качество вычислено аналитически; наблюдаемое — по реализациям ответов '
        'и случайного ранжирования. Фиксированный равномерный тест; синтетическая среда.',
    ])
    _save(fig, output, '05_observed_vs_expected_choice')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path,
                        help='Completed diagnostic run directory (metrics_per_world.csv)')
    parser.add_argument('--output', required=True, type=Path,
                        help='Destination directory for PNG and SVG figures')
    args = parser.parse_args()
    _style()
    table = _load(args.input.expanduser().resolve())
    output = args.output.expanduser().resolve()
    plot_control(table, output)
    plot_domain_history(table, output)
    plot_domain_history(table, output, behavior=True)
    plot_personalization(table, output)
    plot_observed_expected(table, output)


if __name__ == '__main__':
    main()

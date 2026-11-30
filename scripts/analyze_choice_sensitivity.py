#!/usr/bin/env python3
"""Paired sensitivity of the response mechanism; no model fitting or selection.

Run from the repository root after installing the package, or use::

    PYTHONPATH=src python scripts/analyze_choice_sensitivity.py --output NEW_DIR

Every condition uses exactly the same uniform slates and standard-normal noise
draws within each synthetic world. All-slate expectations are averaged within
users, then across users; realised copy outcomes are deliberately unused.
Alternative temperatures and the illustrative refusal bias are diagnostic
assumptions, not calibration to actual investors or preferred model results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from copytrading_sim.diagnostics.data import make_domain_world, sample_logs
from copytrading_sim.diagnostics.evaluation import analytical_random_ndcg, choice_upper_bound
from copytrading_sim.provenance import environment_provenance, source_provenance


PROTOCOL = {
    "name": "paired-choice-sensitivity-v1",
    "seeds": [42, 43, 44, 45, 46],
    "n_users": 200,
    "n_items": 80,
    "steps_per_user": 100,
    "slate_size": 5,
    "logging_policy": "uniform",
    "temperatures": [.1, .25, .5],
    "noise_stds": [0., .04],
    "no_copy_bias": .35,
    "refusal_biases": [.35, .7],
    "refusal_temperature": .25,
    "refusal_noise_std": .04,
    "reference_condition": {"temperature": .25, "noise_std": .04, "no_copy_bias": .35},
    "selection": "none: no model fitting, tuning or realised-outcome conditioning",
    "aggregation": "all slates within each user, then equal-weight mean over users",
    "uncertainty": "sample standard deviation across five synthetic world seeds; not a confidence interval",
    "pairing": "same item lists and same N(0,1) noise for all conditions within a world",
    "temperature_interpretation": "hypothetical response-model assumption, not investor calibration",
}

METRICS = [
    "oracle_expected_ndcg3",
    "conditional_entropy",
    "maximum_conditional_probability",
    "expected_copy_rate",
    "utility_rank_expected_ndcg3",
]


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    shifted = (scores - scores.max(axis=1, keepdims=True)) / temperature
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def _summarise(users: np.ndarray, probabilities: np.ndarray, n_users: int,
               clean_utility: np.ndarray) -> dict:
    item_p = probabilities[:, :-1]
    copy_p = item_p.sum(axis=1)
    q = item_p / copy_p[:, None]
    log_q = np.zeros_like(q)
    np.log(q, out=log_q, where=q > 0)
    per_slate = {
        "oracle_expected_ndcg3": choice_upper_bound(probabilities, k=3, conditional=True),
        "conditional_entropy": -(q * log_q).sum(axis=1) / np.log(q.shape[1]),
        "maximum_conditional_probability": q.max(axis=1),
        "expected_copy_rate": copy_p,
    }
    # This privileged reference knows underlying utility, but not the current
    # Gaussian shock. It separates useful persistent preference structure from
    # the advantage of an omniscient reference that observes the shock itself.
    utility_order = np.argsort(-clean_utility, axis=1, kind="stable")[:, :3]
    discount = 1 / np.log2(np.arange(2, utility_order.shape[1] + 2))
    per_slate["utility_rank_expected_ndcg3"] = (
        np.take_along_axis(q, utility_order, axis=1) @ discount
    )
    counts = np.bincount(users, minlength=n_users)
    if np.any(counts == 0):
        raise ValueError("Every configured user must have evaluation slates")
    return {
        name: float(np.mean(np.bincount(users, weights=value, minlength=n_users) / counts))
        for name, value in per_slate.items()
    }


def _aggregate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    groups = frame.groupby(keys, sort=True, dropna=False)
    rows = []
    for setting, group in groups:
        if not isinstance(setting, tuple):
            setting = (setting,)
        row = dict(zip(keys, setting))
        row["n_worlds"] = len(group)
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _plot(aggregate: pd.DataFrame, output: Path) -> None:
    colours = {0.: "#4679AA", .04: "#D67B37"}
    labels = {0.: "Без дополнительного шума", .04: "Шум оценок: σ = 0,04"}
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.labelsize": 11, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#85909B", "axes.labelcolor": "#29343C",
        "xtick.color": "#44515B", "ytick.color": "#44515B",
        "savefig.facecolor": "white", "svg.fonttype": "none",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
        fig.subplots_adjust(left=.085, right=.975, bottom=.23, top=.76, wspace=.27)
        fig.suptitle("Как параметры поведения меняют выбор", fontsize=18,
                     fontweight="bold", color="#213B46", y=.97)
        fig.text(.5, .895, "Пять синтетических миров · одинаковые списки и базовые шумовые реализации",
                 ha="center", color="#55636D", fontsize=11)
        group = aggregate[aggregate.noise_std == .04].sort_values("temperature")
        for metric, colour, label in [
            ("oracle_expected_ndcg3", "#D67B37", "Оракул, знающий реализацию шума"),
            ("utility_rank_expected_ndcg3", "#247F80", "Ранжирование по оценке до шума"),
        ]:
            axes[0].errorbar(group.temperature, group[f"{metric}_mean"],
                            yerr=group[f"{metric}_std"], color=colour, marker="o",
                            markersize=6, linewidth=2.1, capsize=4, elinewidth=1.2, label=label)
        for noise in PROTOCOL["noise_stds"]:
            group = aggregate[aggregate.noise_std == noise].sort_values("temperature")
            axes[1].errorbar(group.temperature, group.conditional_entropy_mean,
                            yerr=group.conditional_entropy_std, color=colours[noise],
                            linestyle="-" if noise == .04 else "--", marker="o",
                            markersize=6, linewidth=2.1, capsize=4, elinewidth=1.2,
                            label=labels[noise])
        for axis, title, ylabel in [
            (axes[0], "а) Ранжирование при шуме σ = 0,04", "Ожидаемый NDCG@3"),
            (axes[1], "б) Случайность выбора внутри списка", "Нормированная энтропия"),
        ]:
            axis.axvline(.25, color="#B8C2C8", linestyle=":", linewidth=1)
            axis.set_title(title, loc="left", pad=12, color="#29343C")
            axis.set_xlabel("Температура модели выбора")
            axis.set_ylabel(ylabel)
            axis.set_xticks(PROTOCOL["temperatures"], ["0,10", "0,25", "0,50"])
            axis.set_xlim(.075, .525)
            axis.grid(axis="y", color="#DDE3E7", linewidth=.8)
            axis.set_axisbelow(True)
        random = analytical_random_ndcg(PROTOCOL["slate_size"], 3)
        axes[0].axhline(random, color="#7B858C", linewidth=1.2, linestyle="-.",
                       label="Случайный порядок: 0,426")
        axes[0].set_ylim(.4, max(aggregate.oracle_expected_ndcg3_mean
                                + aggregate.oracle_expected_ndcg3_std) + .035)
        axes[1].set_ylim(min(aggregate.conditional_entropy_mean
                            - aggregate.conditional_entropy_std) - .025, 1.005)
        axes[0].legend(loc="upper right", frameon=False, fontsize=9.5)
        axes[1].legend(loc="lower right", frameon=False, fontsize=9.5)
        fig.text(.5, .12,
                 "Среднее ± стандартное отклонение по мирам. Пунктирная вертикаль: исходная температура 0,25.",
                 ha="center", color="#55636D", fontsize=10)
        fig.text(.5, .065,
                 "Все списки учтены; ранжирование условно на копирование. Оба оракула используют внутреннюю информацию симулятора.\n"
                 "Параметры — диагностические допущения, не калибровка реального поведения. Модели не обучались.",
                 ha="center", color="#55636D", fontsize=9.5, linespacing=1.5)
        fig.savefig(output / "choice_sensitivity.png", dpi=190)
        fig.savefig(output / "choice_sensitivity.svg")
        plt.close(fig)


def run(output: Path) -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    copied_script = output / Path(__file__).name
    shutil.copy2(Path(__file__).resolve(), copied_script)
    protocol = {
        **PROTOCOL,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": hashlib.sha256(copied_script.read_bytes()).hexdigest(),
        "source": source_provenance(), "environment": environment_provenance(),
        "status": "running",
    }
    _write_json(output / "protocol.json", protocol)
    rows, refusal_rows = [], []
    inputs = output / "paired_inputs"
    inputs.mkdir()
    for seed in PROTOCOL["seeds"]:
        world = make_domain_world(seed, PROTOCOL["n_users"], PROTOCOL["n_items"])
        log = sample_logs(
            world, PROTOCOL["steps_per_user"], PROTOCOL["slate_size"], "uniform",
            seed=seed + 7000, temperature=.25, noise_std=0, no_copy_bias=.35,
        )
        # Only lists/user IDs are retained. The generated choices are NOT used.
        users, items = log.observed.users, log.observed.items
        utility = world.utility[users[:, None], items]
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(81,)))
        standard_normal = rng.normal(size=(len(users), PROTOCOL["slate_size"] + 1))
        np.savez_compressed(
            inputs / f"seed_{seed}.npz", users=users, items=items,
            clean_utility=utility, standard_normal=standard_normal, timestamps=log.timestamps,
        )
        for temperature in PROTOCOL["temperatures"]:
            for noise_std in PROTOCOL["noise_stds"]:
                realised_utility = np.clip(utility + noise_std * standard_normal[:, :-1], 0, 1)
                outside = PROTOCOL["no_copy_bias"] + noise_std * standard_normal[:, -1]
                p = _softmax(np.column_stack([realised_utility, outside]), temperature)
                rows.append({
                    "seed": seed, "temperature": temperature, "noise_std": noise_std,
                    "no_copy_bias": PROTOCOL["no_copy_bias"],
                    **_summarise(users, p, world.n_users, utility),
                })
        noise_std = PROTOCOL["refusal_noise_std"]
        realised_utility = np.clip(utility + noise_std * standard_normal[:, :-1], 0, 1)
        for bias in PROTOCOL["refusal_biases"]:
            p = _softmax(np.column_stack([
                realised_utility, bias + noise_std * standard_normal[:, -1],
            ]), PROTOCOL["refusal_temperature"])
            refusal_rows.append({
                "seed": seed, "temperature": PROTOCOL["refusal_temperature"],
                "noise_std": noise_std, "no_copy_bias": bias,
                **_summarise(users, p, world.n_users, utility),
            })
        print(f"Sensitivity world {seed}: all paired conditions complete", flush=True)
    frame = pd.DataFrame(rows)
    aggregate = _aggregate(frame, ["temperature", "noise_std", "no_copy_bias"])
    frame.to_csv(output / "sensitivity_per_world.csv", index=False)
    aggregate.to_csv(output / "sensitivity_aggregate.csv", index=False)
    refusal = pd.DataFrame(refusal_rows)
    refusal.to_csv(output / "refusal_per_world.csv", index=False)
    _aggregate(refusal, ["temperature", "noise_std", "no_copy_bias"]).to_csv(
        output / "refusal_aggregate.csv", index=False,
    )
    # Altering only the outside option cannot alter conditional item choice.
    for metric in [m for m in METRICS if m != "expected_copy_rate"]:
        pairs = refusal.pivot(index="seed", columns="no_copy_bias", values=metric)
        np.testing.assert_allclose(pairs.iloc[:, 0], pairs.iloc[:, 1], rtol=0, atol=1e-12)
    _plot(aggregate, output)
    protocol.update({
        "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "files": {
            path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.rglob("*")) if path.is_file() and path.name != "protocol.json"
        },
    })
    _write_json(output / "protocol.json", protocol)
    print(aggregate.to_string(index=False))
    print(f"Completed sensitivity analysis: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New, nonexisting output folder")
    args = parser.parse_args()
    run(args.output)

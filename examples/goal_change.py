"""Trials needed to recover a suitable setting after a person's goal changes.

Human-in-the-loop sessions are short. This benchmark asks how much of a session
each strategy spends before it recommends a suitable setting again, once the
person announces a new goal.

A simulated person rates settings of a few parameters on a 1 to 7 scale. The
rating falls with the distance from the person's best setting for the current
goal and carries noise. Every strategy starts from the same first session under
goal A and then has a second session under goal B:

    stationary   keeps all ratings and ignores the change
    dynamic      discounts old ratings at a fitted rate
    context      keeps all ratings and knows which goal each one belongs to
    restart      discards the ratings from goal A
    restart_ml   as restart, fitted by maximum likelihood without priors
    population   as restart, but first tries the mean best setting of earlier people
    fixed        always recommends that mean setting and learns nothing

A setting is suitable if its noise-free rating is within one point of the
person's best. A strategy has recovered at the first trial from which every
later recommendation is suitable. Runs that never do so count as one trial more
than the session allows.

    python examples/goal_change.py --people 100 --parameters 1 2 3 --out goal_change.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

from dbo_torch import DBOConfig, DBOModelConfig, DynamicBO

BEST, WORST = 7.0, 1.0
WIDTH = 0.35  # distance over which a rating falls
GOAL_MEANS = {"A": 0.35, "B": 0.65}  # mean best setting, equal in each parameter
TOLERANCE = 1.0  # rating points
STRATEGIES = (
    "stationary", "dynamic", "context", "restart", "restart_ml", "population", "fixed",
)  # fmt: skip


def true_rating(x, best) -> float:
    squared = float(np.sum((np.asarray(x) - best) ** 2))
    return WORST + (BEST - WORST) * math.exp(-squared / (2 * WIDTH**2))


def make_optimizer(strategy: str, seed: int, population) -> DynamicBO:
    dim = len(population)
    config = DBOConfig(
        model=DBOModelConfig(
            stationary=strategy != "dynamic",
            priors=strategy != "restart_ml",
            lengthscale_starts=(1.0, 0.5, 0.25) if strategy == "restart_ml" else (1.0,),
        ),
        # Recommend the best posterior mean anywhere, tried or not.
        validation_visited_only=False,
        validation_confidence=0.5,
        num_restarts=4,
        raw_samples=128,
        seed=seed,
    )
    if strategy == "population":
        draws = torch.rand(2, dim, generator=torch.Generator().manual_seed(seed)).tolist()
        config.seed_points = [list(population), *draws]
    context_bounds = [(0.0, 1.0)] if strategy == "context" else None
    return DynamicBO([(0.0, 1.0)] * dim, config=config, context_bounds=context_bounds)


def simulate(job) -> list[dict]:
    """Both sessions of one person, under every strategy."""
    person, dim, noise, spread, trials, strategies = job
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([person, dim, round(1000 * noise), round(1000 * spread)])

    def draw_best(goal, n=None):
        size = dim if n is None else (n, dim)
        return np.clip(rng.normal(GOAL_MEANS[goal], spread, size), 0.0, 1.0)

    best = {goal: draw_best(goal) for goal in "AB"}
    population = draw_best("B", 30).mean(axis=0)
    errors = rng.normal(0.0, noise, (2, trials))  # the same for every strategy

    def cost(x, goal, trial) -> float:
        rating = true_rating(x, best[goal]) + errors["AB".index(goal), trial]
        return -float(np.clip(rating, WORST, BEST))

    first = make_optimizer("stationary", person, population)
    history = []
    for trial in range(trials):
        x = first.suggest()
        history.append((x, cost(x, "A", trial)))
        first.observe(*history[-1])

    rows = []
    for strategy in strategies:
        optimizer = make_optimizer(strategy, 10_000 + person, population)
        old, new = ({"context": [0.0]}, {"context": [1.0]}) if strategy == "context" else ({}, {})
        if strategy in ("stationary", "dynamic", "context"):
            for x, y in history:
                optimizer.observe(x, y, **old)
        recommended = []
        for trial in range(trials):
            if strategy == "fixed":
                recommended.append(true_rating(population, best["B"]))
                continue
            x = optimizer.suggest(**new)
            optimizer.observe(x, cost(x, "B", trial), **new)
            recommended.append(true_rating(optimizer.suggest_validation(**new), best["B"]))
        misses = [k for k, r in enumerate(recommended, start=1) if r < BEST - TOLERANCE]
        recovery = max(misses, default=0) + 1
        rows.append(
            {
                "person": person, "parameters": dim, "noise": noise, "spread": spread,
                "strategy": strategy,
                "trials_to_recover": recovery, "recovered": int(recovery <= trials),
                "final_rating": recommended[-1],
            }
        )  # fmt: skip
    return rows


def summarise(rows: list[dict], reference: str) -> None:
    rng = np.random.default_rng(0)
    print(
        "parameters noise spread strategy    recovered  mean trials  "
        f"difference from {reference} [95% CI]  final rating"
    )
    cells: dict[tuple, dict[str, list]] = {}
    for r in rows:
        cell = cells.setdefault((r["parameters"], r["noise"], r["spread"]), {})
        cell.setdefault(r["strategy"], []).append(
            (r["trials_to_recover"], r["recovered"], r["final_rating"])
        )
    for (dim, noise, spread), cell in sorted(cells.items()):
        base = np.array(cell[reference])[:, 0]
        resample = rng.integers(len(base), size=(2000, len(base)))
        for strategy, values in cell.items():
            trials, recovered, rating = np.array(values).T
            change = trials.mean() / base.mean() - 1
            low, high = np.percentile(
                trials[resample].mean(1) / base[resample].mean(1) - 1, [2.5, 97.5]
            )
            print(
                f"{dim:10d} {noise:5.2f} {spread:6.2f} {strategy:11s} {recovered.mean():9.0%}"
                f" {trials.mean():12.1f}  {change:+17.0%} [{low:+.0%}, {high:+.0%}]"
                f" {rating.mean():13.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--people", type=int, default=20)
    parser.add_argument("--trials", type=int, default=12, help="trials per session")
    parser.add_argument("--parameters", type=int, nargs="+", default=[2], help="settings to tune")
    parser.add_argument("--noise", type=float, nargs="+", default=[0.9], help="rating noise SD")
    parser.add_argument(
        "--spread", type=float, nargs="+", default=[0.2], help="SD of best settings between people"
    )
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    parser.add_argument("--reference", choices=STRATEGIES, default="restart")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", help="CSV file with one row per person and strategy")
    args = parser.parse_args()
    if args.reference not in args.strategies:
        parser.error(f"--strategies must include the reference, {args.reference}")

    settings = (args.parameters, args.noise, args.spread, [args.trials], [args.strategies])
    jobs = list(product(range(args.people), *settings))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(simulate, jobs) for row in result]
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    summarise(rows, args.reference)


if __name__ == "__main__":
    main()

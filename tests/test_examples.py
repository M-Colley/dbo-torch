"""The simulation examples run from the command line."""

from __future__ import annotations

import csv
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture(scope="module")
def goal_change():
    return runpy.run_path(str(EXAMPLES / "goal_change.py"))


def test_goal_change_reports_every_strategy(tmp_path):
    out = tmp_path / "runs.csv"
    options = ["--people", "1", "--trials", "2", "--parameters", "1", "--workers", "1"]
    subprocess.run(
        [sys.executable, EXAMPLES / "goal_change.py", *options, "--out", out], check=True
    )
    with open(out, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len({row["strategy"] for row in rows}) == len(rows) == 9
    assert all(1 <= int(row["trials_to_recover"]) <= 3 for row in rows)


@pytest.mark.parametrize("link", [-0.5, 0.0, 0.8])
def test_link_is_the_correlation_between_the_two_goals(goal_change, link):
    draws = np.random.default_rng(0).normal(size=(2, 20_000, 1))
    best = goal_change["best_settings"](*draws, 0.05, link)
    assert np.corrcoef(best["A"][:, 0], best["B"][:, 0])[0, 1] == pytest.approx(link, abs=0.03)
    assert best["B"].std() == pytest.approx(0.05, rel=0.03)


def test_population_model_finds_the_best_setting(goal_change):
    best = np.array([0.8, 0.4])
    earlier = np.random.default_rng(1).normal(0.65, 0.2, (30, 2))
    model = goal_change["PopulationModel"](earlier, noise=0.1, seed=0)
    prior_error = np.linalg.norm(model.suggest_validation() - best)
    for _ in range(12):
        x = model.suggest()
        model.observe(x, -goal_change["true_rating"](x, best))
    error = np.linalg.norm(model.suggest_validation() - best)
    assert error < 0.06 < prior_error


def test_population_model_uses_ratings_at_the_end_of_the_scale(goal_change):
    earlier = np.random.default_rng(1).normal(0.5, 0.2, (30, 1))
    model = goal_change["PopulationModel"](earlier, noise=0.9, seed=0)
    model.observe([0.9], -goal_change["BEST"])
    assert model.suggest_validation()[0] > 0.55

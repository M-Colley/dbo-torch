"""The simulation examples run from the command line."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_goal_change_reports_every_strategy(tmp_path):
    out = tmp_path / "runs.csv"
    options = ["--people", "1", "--trials", "2", "--parameters", "1", "--workers", "1"]
    subprocess.run(
        [sys.executable, EXAMPLES / "goal_change.py", *options, "--out", out], check=True
    )
    with open(out, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len({row["strategy"] for row in rows}) == len(rows) == 7
    assert all(1 <= int(row["trials_to_recover"]) <= 3 for row in rows)

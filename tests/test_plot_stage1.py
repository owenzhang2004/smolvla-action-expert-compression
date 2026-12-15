"""Flip counting between two runs of one arm, and the figures built from the paired summary."""

import json
import random
import sys
from pathlib import Path

import pytest

from aec.eval.harness import append_record
from aec.eval.paired import pair, repeatability

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

RATES = {"r0": 0.85, "rtn4": 0.85, "gptq4": 0.8, "svd-w4": 0.2, "wsvd-w4": 0.5}


def rec(task, init_state, success):
    base = {"task": task, "init_state": init_state, "success": success, "hit_cap": not success}
    timing = {"seconds": 60.0, "seconds_policy": 50.0, "seconds_simulator": 5.0, "seconds_reset": 2.0}
    return base | {"env_steps": 100} | timing


def write_arm(root: Path, arm: str, outcomes: dict) -> None:
    (root / arm).mkdir(parents=True)
    for (task, init_state), success in outcomes.items():
        append_record(root / arm / "libero_spatial.jsonl", rec(task, init_state, success))


def synthetic(root: Path) -> dict:
    """Five arms on the same 100 episodes; returns each arm's outcomes."""
    rng = random.Random(0)
    episodes = [(t, i) for t in (1, 2, 4, 6, 8) for i in range(20)]
    arms = {arm: {e: rng.random() < p for e in episodes} for arm, p in RATES.items()}
    for arm, outcomes in arms.items():
        write_arm(root, arm, outcomes)
    return arms


def test_flips_by_hand():
    first = [rec(0, 0, True), rec(0, 1, True), rec(0, 2, False), rec(1, 0, False), rec(1, 1, True)]
    second = [rec(0, 0, True), rec(0, 1, False), rec(0, 2, True), rec(1, 0, False), rec(1, 1, False)]
    r = repeatability(pair(first, second))
    assert (r["pairs"], r["flips"], r["success_to_failure"], r["failure_to_success"]) == (5, 3, 2, 1)
    assert r["flip_rate"] == pytest.approx(0.6)
    assert r["flips_per_task"] == {0: 2, 1: 1}
    assert (r["first_success"], r["second_success"]) == (pytest.approx(0.6), pytest.approx(0.4))


def test_identical_runs_have_no_flips_and_unfinished_episodes_are_left_out():
    first = [rec(0, i, i % 2 == 0) for i in range(10)]
    r = repeatability(pair(first, first[:6]))
    assert (r["pairs"], r["flips"]) == (6, 0)
    with pytest.raises(ValueError):
        repeatability(pair(first, []))


def test_summary_reports_the_repeat_run(tmp_path):
    from paired_summary import build

    arms = synthetic(tmp_path / "eval")
    again = dict(arms["r0"])
    changed = [(1, 0), (4, 7), (8, 19)]
    for e in changed:
        again[e] = not again[e]
    write_arm(tmp_path / "repeat", "r0", again)
    out = build(tmp_path / "eval", "libero_spatial", tmp_path / "repeat")
    assert out["r0_repeat"]["flips"] == 3 and out["r0_repeat"]["pairs"] == 100
    assert out["r0_repeat"]["flips_per_task"] == {1: 1, 2: 0, 4: 1, 6: 0, 8: 1}
    assert "r0_repeat" not in build(tmp_path / "eval", "libero_spatial")
    json.dumps(out)  # the summary is what gets committed: it must be plain JSON


def test_figures_show_the_summary_numbers(tmp_path):
    pytest.importorskip("matplotlib")
    from paired_summary import build
    from plot_stage1 import paired_rows, plot_paired, plot_success, success_rows

    arms = synthetic(tmp_path / "eval")
    summary = build(tmp_path / "eval", "libero_spatial")
    rows = plot_success(summary, tmp_path / "success.png")
    assert [r["arm"] for r in rows] == ["r0", "rtn4", "gptq4", "svd-w4", "wsvd-w4"]
    for r in rows:
        assert r["rate"] == pytest.approx(100 * sum(arms[r["arm"]].values()) / 100)
        assert r["low"] < r["rate"] < r["high"]
    diffs = plot_paired(summary, tmp_path / "paired.png")
    assert [r["arm"] for r in diffs] == ["rtn4", "gptq4", "svd-w4", "wsvd-w4"]
    for r in diffs:
        expected = sum(arms[r["arm"]].values()) - sum(arms["r0"].values())
        assert r["difference"] == pytest.approx(expected)
        assert r["low"] <= r["difference"] <= r["high"]
    assert (tmp_path / "success.png").stat().st_size > 10_000
    assert (tmp_path / "paired.png").stat().st_size > 10_000
    # An arm that has not run yet is left out, not drawn as zero.
    del summary["arms"]["gptq4"], summary["paired_vs_r0"]["gptq4"]
    assert "gptq4" not in [r["arm"] for r in success_rows(summary)]
    assert "gptq4" not in [r["arm"] for r in paired_rows(summary)]

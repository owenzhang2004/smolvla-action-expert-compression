"""The paired comparison: pairing by episode, the estimate, and the bootstrap bounds."""

import pytest

from aec.eval.paired import compare, difference, pair


def rec(task, init_state, success, **extra):
    return {"task": task, "init_state": init_state, "success": success} | extra


def test_pairs_are_the_episodes_both_arms_ran():
    reference = [rec(0, 0, True), rec(0, 1, False), rec(1, 0, True), rec(1, 1, True, warmup=True)]
    arm = [rec(0, 0, False), rec(1, 0, True), rec(2, 0, True)]
    assert pair(reference, arm) == {0: [(True, False)], 1: [(True, True)]}


def test_difference_by_hand():
    pairs = {0: [(True, False), (True, True)], 1: [(False, True), (True, False)]}
    assert difference(pairs) == pytest.approx(-0.25)  # arm 2/4, reference 3/4
    c = compare(pairs, resamples=200)
    assert (c["pairs"], c["reference_only"], c["arm_only"]) == (4, 2, 1)
    assert c["discordant"] == pytest.approx(0.75)
    assert c["reference_success"] == 0.75 and c["arm_success"] == 0.5


def pairs_with(n_tasks, per_task, lost, won=0):
    """Every task: `lost` episodes only the reference solves, `won` only the arm solves, the rest both."""
    task = [(True, False)] * lost + [(False, True)] * won + [(True, True)] * (per_task - lost - won)
    return {t: list(task) for t in range(n_tasks)}


def test_identical_arms_are_non_inferior_with_a_zero_interval():
    c = compare(pairs_with(5, 50, 0))
    assert c["difference"] == c["lower95_one_sided"] == c["upper95_one_sided"] == 0
    assert c["non_inferior"] and not c["futile"]


def test_a_large_loss_is_futile():
    c = compare(pairs_with(5, 50, 25))  # 50 points worse
    assert c["difference"] == pytest.approx(-0.5) and c["futile"] and not c["non_inferior"]
    assert c["lower95_one_sided"] < -0.5 < c["upper95_one_sided"] < -0.05


def test_a_small_loss_is_neither():
    c = compare(pairs_with(5, 50, 4, won=2))  # 4 points worse, 12% discordant, 250 pairs
    assert c["difference"] == pytest.approx(-0.04)
    assert not c["non_inferior"] and not c["futile"]


def test_bounds_match_the_normal_approximation():
    # 250 pairs, 30 lost and 20 won: difference -0.04, SE = sqrt(50/250 - 0.04^2) / sqrt(250) = 0.0282
    c = compare(pairs_with(5, 50, 6, won=4))
    assert c["upper95_one_sided"] - c["difference"] == pytest.approx(1.645 * 0.0282, abs=0.006)
    assert c["difference"] - c["lower95_one_sided"] == pytest.approx(1.645 * 0.0282, abs=0.006)


def test_bootstrap_is_seeded_and_refuses_no_pairs():
    pairs = pairs_with(3, 20, 3, won=1)
    assert compare(pairs) == compare(pairs)
    with pytest.raises(ValueError):
        compare({})


def test_summary_script_reads_arm_directories(tmp_path):
    import importlib.util
    from pathlib import Path

    from aec.eval.harness import append_record

    spec = importlib.util.spec_from_file_location(
        "paired_summary", Path(__file__).resolve().parents[1] / "analysis" / "paired_summary.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    timing = {"hit_cap": False, "env_steps": 90, "seconds": 60.0, "seconds_policy": 55.0}
    timing |= {"seconds_simulator": 3.0, "seconds_reset": 2.0}
    for arm, wins in (("r0", {0, 1, 2}), ("rtn4", {0, 1})):
        (tmp_path / arm).mkdir()
        for init_state in range(4):
            append_record(
                tmp_path / arm / "libero_spatial.jsonl", rec(1, init_state, init_state in wins) | timing
            )
    (tmp_path / "empty").mkdir()
    out = module.build(tmp_path, "libero_spatial")
    assert set(out["arms"]) == {"r0", "rtn4"} and out["arms"]["r0"]["successes"] == 3
    assert set(out["paired_vs_r0"]) == {"rtn4"}
    assert out["paired_vs_r0"]["rtn4"]["difference"] == pytest.approx(-0.25)

"""The paired harness: episode identity, the rollout loop, resuming and the summary."""

import json

import pytest
import torch

from aec.eval import harness as h
from aec.eval.noise import decision_noise

SHAPE = (1, 4, 3)


def test_stage1_draw_is_fixed_and_stage2_is_the_rest():
    first = h.stage1_tasks()
    assert first == h.stage1_tasks() and len(first) == 5 and first == sorted(set(first))
    assert first == [1, 2, 4, 6, 8]  # the draw for seed 0, recorded Dec 6 before any R0 episode
    assert sorted(first + h.select_tasks("stage2")) == list(range(10))
    assert h.select_tasks("stage1") == first
    assert h.select_tasks("all") == list(range(10))
    assert h.select_tasks("3,1") == [3, 1]
    for bad in ("1,1", "10", "-1"):
        with pytest.raises(ValueError):
            h.select_tasks(bad)


def test_episode_index_is_unique_over_a_suite():
    keys = {h.episode_index(t, i) for t in range(10) for i in range(50)}
    assert len(keys) == 500
    with pytest.raises(ValueError):
        h.episode_index(0, 1000)


def run(n_done, max_steps=10, seed=0, episode=7):
    """A fake episode that ends with success after `n_done` steps; records what the loop passed in."""
    seen = {"noise": [], "actions": []}

    def decide(observation, noise):
        seen["noise"].append(noise)
        return observation + 1

    def step(action):
        seen["actions"].append(action)
        return action, len(seen["actions"]) == n_done, True

    return h.rollout(0, decide, step, max_steps, seed, episode, SHAPE), seen


def test_rollout_stops_on_success():
    result, seen = run(n_done=3)
    assert (result["success"], result["env_steps"], result["hit_cap"]) == (True, 3, False)
    assert seen["actions"] == [1, 2, 3]  # each observation feeds the next decision


def test_rollout_that_reaches_the_cap_is_a_failure():
    result, seen = run(n_done=99, max_steps=5)
    assert (result["success"], result["env_steps"], result["hit_cap"]) == (False, 5, True)
    assert len(seen["actions"]) == 5


def test_done_without_success_is_a_failure_but_not_a_cap_hit():
    result = h.rollout(0, lambda o, n: o, lambda a: (a, True, False), 10, 0, 0, SHAPE)
    assert (result["success"], result["env_steps"], result["hit_cap"]) == (False, 1, False)


def test_rollout_noise_is_the_decision_noise_of_each_step():
    _, seen = run(n_done=3, seed=5, episode=h.episode_index(2, 9))
    for step, noise in enumerate(seen["noise"]):
        assert torch.equal(noise, decision_noise(5, 2009, step, SHAPE))
    _, other = run(n_done=3, seed=5, episode=h.episode_index(2, 10))
    assert not torch.equal(seen["noise"][0], other["noise"][0])


def record(task, init_state, success=True, **extra):
    base = {"task": task, "init_state": init_state, "success": success, "hit_cap": not success}
    return base | {"env_steps": 100, "seconds": 60.0, "seconds_policy": 50.0} | extra


def test_resume_skips_finished_episodes_and_survives_a_cut_line(tmp_path):
    path = tmp_path / "episodes.jsonl"
    assert h.read_records(path) == []
    h.append_record(path, record(0, 0))
    h.append_record(path, record(0, 1, warmup=True))  # a warm-up does not count as done
    h.append_record(path, record(2, 1))
    with path.open("a") as fh:
        fh.write('{"task": 2, "init_sta')  # preempted mid-write
    records = h.read_records(path)
    assert len(records) == 3
    assert h.pending([0, 2], range(2), records) == [(0, 1), (2, 0)]
    assert all(json.loads(line) for line in path.read_text().splitlines()[:3])


def test_summary_counts_measured_episodes_only():
    records = [
        record(0, 0, seconds_simulator=5.0, seconds_reset=2.0),
        record(0, 1, success=False, seconds=200.0, seconds_simulator=5.0, seconds_reset=2.0),
        record(1, 0, seconds_simulator=5.0, seconds_reset=2.0),
        record(1, 1, warmup=True, seconds=999.0, seconds_simulator=5.0, seconds_reset=2.0),
    ]
    s = h.summarize(records)
    assert (s["episodes"], s["successes"], s["hit_cap"]) == (3, 2, 1)
    assert s["per_task"] == {0: "1/2", 1: "1/1"}
    assert s["mean_seconds_success"] == 60.0 and s["mean_seconds_failure"] == 200.0
    assert s["total_seconds"] == 320.0


def test_wilson_matches_a_hand_value():
    # 45 of 50: centre (0.9 + 1.96^2/100) / (1 + 1.96^2/50), the textbook 0.7864 to 0.9565
    lo, hi = h.wilson(45, 50)
    assert lo == pytest.approx(0.7864, abs=5e-4) and hi == pytest.approx(0.9565, abs=5e-4)
    assert h.wilson(0, 0) == (0.0, 1.0)

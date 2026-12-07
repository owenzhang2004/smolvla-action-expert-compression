"""Paired closed-loop evaluation: which episodes run, how one runs, and what is recorded.

An episode is identified by (suite, task, initial-state index, seed). Every arm runs the same
episodes with the same flow noise per decision (CLAUDE.md rule 5), so arms are compared episode by
episode. This module has no LeRobot import: scripts/run_eval.py supplies the policy and the
simulator as two functions, and the tests supply fakes.

One JSON line per finished episode. A job that is preempted or resubmitted skips the episodes
already in the file.
"""

import json
import math
import random
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from aec.eval.noise import decision_noise

SEED = 0
TASKS_PER_SUITE = 10
INIT_STATES_PER_TASK = 50  # LIBERO ships 50 initial states per task; 50 episodes use each once


def stage1_tasks(seed: int = SEED, n_tasks: int = TASKS_PER_SUITE, k: int = 5) -> list[int]:
    """The seeded draw of stage-1 tasks (course-design.md section 5.1); stage 2 is the rest."""
    return sorted(random.Random(f"aec-stage1:{seed}").sample(range(n_tasks), k))


def select_tasks(spec: str, seed: int = SEED, n_tasks: int = TASKS_PER_SUITE) -> list[int]:
    """'stage1', 'stage2', 'all', or a comma-separated list such as '0,3,7'."""
    first = stage1_tasks(seed, n_tasks)
    named = {
        "stage1": first,
        "stage2": [t for t in range(n_tasks) if t not in first],
        "all": list(range(n_tasks)),
    }
    if spec in named:
        return named[spec]
    tasks = [int(t) for t in spec.split(",")]
    if len(set(tasks)) != len(tasks) or not all(0 <= t < n_tasks for t in tasks):
        raise ValueError(f"tasks must be distinct and in [0, {n_tasks}): {spec!r}")
    return tasks


def episode_index(task: int, init_state: int) -> int:
    """The `episode` of the noise key: distinct for every (task, initial state) of a suite."""
    if not (0 <= init_state < 1000 and task >= 0):
        raise ValueError(f"need task >= 0 and 0 <= init_state < 1000, got {task}, {init_state}")
    return task * 1000 + init_state


def rollout(
    observation,
    decide: Callable,
    step: Callable,
    max_steps: int,
    seed: int,
    episode: int,
    noise_shape: tuple[int, ...],
) -> dict:
    """Run one episode from `observation` (the reset has already happened).

    decide(observation, noise) -> action          one policy decision, with this decision's noise
    step(action) -> (observation, done, success)  one simulator step
    An episode that reaches `max_steps` without success is a failure.
    """
    seconds = {"policy": 0.0, "simulator": 0.0}
    env_steps, success = 0, False
    while env_steps < max_steps:
        t0 = time.perf_counter()
        action = decide(observation, decision_noise(seed, episode, env_steps, noise_shape))
        t1 = time.perf_counter()
        observation, done, ok = step(action)
        seconds["policy"] += t1 - t0
        seconds["simulator"] += time.perf_counter() - t1
        env_steps += 1
        if done:
            success = bool(ok)
            break
    return {
        "success": success,
        "env_steps": env_steps,
        "hit_cap": not success and env_steps >= max_steps,
        "seconds_policy": round(seconds["policy"], 3),
        "seconds_simulator": round(seconds["simulator"], 3),
    }


def read_records(path: Path) -> list[dict]:
    """Finished episodes in a JSONL file; a last line cut off by preemption is ignored."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def pending(tasks: Iterable[int], init_states: Iterable[int], records: list[dict]) -> list[tuple[int, int]]:
    """(task, init_state) pairs still to run, task by task, skipping measured episodes in `records`."""
    done = {(r["task"], r["init_state"]) for r in records if not r.get("warmup")}
    init_states = list(init_states)
    return [(t, i) for t in tasks for i in init_states if (t, i) not in done]


def append_record(path: Path, record: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def summarize(records: list[dict]) -> dict:
    """Success and time over the measured episodes (warm-up episodes are left out)."""
    rows = [r for r in records if not r.get("warmup")]
    n, wins = len(rows), sum(r["success"] for r in rows)
    lo, hi = wilson(wins, n)
    per_task = {}
    for t in sorted({r["task"] for r in rows}):
        task_rows = [r for r in rows if r["task"] == t]
        per_task[t] = f"{sum(r['success'] for r in task_rows)}/{len(task_rows)}"

    def mean(key: str, subset: list[dict]) -> float | None:
        return round(sum(r[key] for r in subset) / len(subset), 2) if subset else None

    won, lost = [r for r in rows if r["success"]], [r for r in rows if not r["success"]]
    return {
        "episodes": n,
        "successes": wins,
        "success_rate": round(wins / n, 4) if n else None,
        "wilson95": [round(lo, 4), round(hi, 4)],
        "per_task": per_task,
        "hit_cap": sum(r["hit_cap"] for r in rows),
        "mean_env_steps": mean("env_steps", rows),
        "mean_seconds": mean("seconds", rows),
        "mean_seconds_success": mean("seconds", won),
        "mean_seconds_failure": mean("seconds", lost),
        "mean_seconds_policy": mean("seconds_policy", rows),
        "mean_seconds_simulator": mean("seconds_simulator", rows),
        "mean_seconds_reset": mean("seconds_reset", rows),
        "total_seconds": round(sum(r["seconds"] for r in rows), 1),
    }

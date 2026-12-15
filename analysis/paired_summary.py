"""Per-arm success and the paired comparison against R0, from the episode files on scratch.

    python analysis/paired_summary.py /scratch/$USER/aec/eval --suite libero_spatial
    python analysis/paired_summary.py /scratch/$USER/aec/eval --repeat /scratch/$USER/aec/eval_repeat

Prints one JSON object. The top level covers every episode in the files: for each arm directory the
Wilson summary of its own episodes, and for every arm but r0 the paired difference on the episodes
both ran (src/aec/eval/paired.py). Arms may have run different episodes, so "subsets" repeats both
on fixed sets of episodes, each arm restricted to that set:
  stage1_20  the 5 stage-1 tasks, initial states 0 to 19   (100 episodes when complete)
  stage1_50  the 5 stage-1 tasks, initial states 0 to 49   (250)
  all_50     all 10 tasks, initial states 0 to 49          (500)
Each arm's "episodes" says how many of the set it has; compare arms only where the counts match.
Below 500 pairs the non-inferiority flag is an estimate, not the confirmatory test
(course-design.md section 5.1).
`--repeat` names a second output root holding another run of r0: its episodes are paired with the
first run's and the episodes whose outcome changed are counted (the run-to-run noise floor).
"duplicates" counts episodes that appear more than once in an arm's file (two jobs wrote to it);
only the first is used.
"""

import argparse
import json
from pathlib import Path

from aec.eval.harness import SEED, TASKS_PER_SUITE, read_records, stage1_tasks, summarize
from aec.eval.paired import compare, pair, repeatability


def measured(path: Path) -> tuple[list[dict], int]:
    """(measured episodes, first occurrence of each (task, initial state); how many were dropped)."""
    seen, rows, dropped = set(), [], 0
    for r in read_records(path):
        if r.get("warmup"):
            continue
        key = (r["task"], r["init_state"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        rows.append(r)
    return rows, dropped


def subsets(seed: int = SEED) -> dict[str, tuple[list[int], int]]:
    """{name: (tasks, number of initial states)}."""
    first = stage1_tasks(seed)
    return {
        "stage1_20": (first, 20),
        "stage1_50": (first, 50),
        "all_50": (list(range(TASKS_PER_SUITE)), 50),
    }


def section(records: dict[str, list[dict]]) -> dict:
    """Arm summaries and paired comparisons against r0 for one set of records."""
    records = {arm: rows for arm, rows in records.items() if rows}
    out = {"arms": {arm: summarize(rows) for arm, rows in records.items()}, "paired_vs_r0": {}}
    for arm, rows in records.items():
        if arm != "r0" and "r0" in records and pair(records["r0"], rows):
            out["paired_vs_r0"][arm] = compare(pair(records["r0"], rows))
    return out


def build(root: Path, suite: str, repeat: Path | None = None) -> dict:
    loaded = {d.name: measured(d / f"{suite}.jsonl") for d in sorted(root.iterdir()) if d.is_dir()}
    records = {arm: rows for arm, (rows, _) in loaded.items() if rows}
    out = {"suite": suite} | section(records)
    out["duplicates"] = {arm: dropped for arm, (rows, dropped) in loaded.items() if rows}
    out["subsets"] = {}
    for name, (tasks, n_states) in subsets().items():
        kept = {
            arm: [r for r in rows if r["task"] in tasks and r["init_state"] < n_states]
            for arm, rows in records.items()
        }
        out["subsets"][name] = {"tasks": tasks, "init_states": n_states} | section(kept)
    if repeat is not None:
        again, _ = measured(repeat / "r0" / f"{suite}.jsonl")
        out["r0_repeat"] = repeatability(pair(records["r0"], again))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--repeat", type=Path, help="output root of a second r0 run")
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.suite, args.repeat), indent=2))

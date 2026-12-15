"""Per-arm success and the paired comparison against R0, from the episode files on scratch.

    python analysis/paired_summary.py /scratch/$USER/aec/eval --suite libero_spatial
    python analysis/paired_summary.py /scratch/$USER/aec/eval --repeat /scratch/$USER/aec/eval_repeat

Prints one JSON object: for each arm directory, the Wilson summary of its own episodes, and for every
arm but r0 the paired difference on the episodes both ran (src/aec/eval/paired.py). Below 500 pairs
the non-inferiority flag is an estimate, not the confirmatory test (course-design.md section 5.1).
`--repeat` names a second output root holding another run of r0: its episodes are paired with the
first run's and the episodes whose outcome changed are counted (the run-to-run noise floor).
"""

import argparse
import json
from pathlib import Path

from aec.eval.harness import read_records, summarize
from aec.eval.paired import compare, pair, repeatability


def build(root: Path, suite: str, repeat: Path | None = None) -> dict:
    records = {d.name: read_records(d / f"{suite}.jsonl") for d in sorted(root.iterdir()) if d.is_dir()}
    records = {arm: rows for arm, rows in records.items() if rows}
    out = {
        "suite": suite,
        "arms": {arm: summarize(rows) for arm, rows in records.items()},
        "paired_vs_r0": {},
    }
    for arm, rows in records.items():
        if arm != "r0" and "r0" in records and pair(records["r0"], rows):
            out["paired_vs_r0"][arm] = compare(pair(records["r0"], rows))
    if repeat is not None:
        again = read_records(repeat / "r0" / f"{suite}.jsonl")
        out["r0_repeat"] = repeatability(pair(records["r0"], again))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--repeat", type=Path, help="output root of a second r0 run")
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.suite, args.repeat), indent=2))

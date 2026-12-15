"""Draw the calibration set for evaluating on LIBERO-Spatial and write its committed index file.

Reads only the dataset's parquet metadata (no video). Calibration tasks are the dataset's tasks that
are not LIBERO-Spatial's: the Object, Goal and LIBERO-10 suites.

    python analysis/calibration_set.py   # writes analysis/outputs/calibration_libero_spatial.json

Other draws, for open-loop checks only (proposals P3 and P4; no compressor used in an episode reads
them). Each excludes the episodes of the index files named, so its frames come from other
demonstrations:

    python analysis/calibration_set.py --seed 1 --exclude calibration_libero_spatial.json \\
        --out calibration_heldout.json                        # same 30 tasks, other episodes
    python analysis/calibration_set.py --suite spatial --out spatial_fit.json
    python analysis/calibration_set.py --suite spatial --seed 1 --exclude spatial_fit.json \\
        --out spatial_heldout.json
"""

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

from aec.calibration import DATASET, DATASET_REVISION, N_FRAMES, SEED, SPATIAL_TASKS, draw_frames, normalize

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT = OUT_DIR / "calibration_libero_spatial.json"


def task_episodes() -> tuple[dict[int, str], dict[int, list[tuple[int, int]]]]:
    """({task_index: sentence}, {task_index: [(episode_index, length), ...]}) for the whole dataset."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        DATASET, repo_type="dataset", revision=DATASET_REVISION, allow_patterns=["data/*", "meta/*"]
    )
    tasks = pd.read_parquet(f"{root}/meta/tasks.parquet")
    names = {int(i): str(sentence) for sentence, i in tasks["task_index"].items()}
    rows = pd.concat(
        pd.read_parquet(f, columns=["episode_index", "task_index"])
        for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))
    )
    per_episode = rows.groupby("episode_index")["task_index"].agg(["first", "nunique", "size"])
    if (per_episode["nunique"] != 1).any():
        raise RuntimeError("an episode has more than one task")
    episodes: dict[int, list[tuple[int, int]]] = {}
    for episode, row in per_episode.iterrows():
        episodes.setdefault(int(row["first"]), []).append((int(episode), int(row["size"])))
    return names, episodes


def build(seed: int = SEED, suite: str = "calibration", exclude: tuple[str, ...] = ()) -> dict:
    """The index for one draw. `suite` is "calibration" (every task outside LIBERO-Spatial) or
    "spatial"; `exclude` names index files in outputs/ whose episodes are left out of the pool."""
    names, episodes = task_episodes()
    spatial = {i for i, name in names.items() if normalize(name) in SPATIAL_TASKS}
    if len(spatial) != len(SPATIAL_TASKS):
        raise RuntimeError(
            f"found {len(spatial)} of LIBERO-Spatial's {len(SPATIAL_TASKS)} tasks in the dataset"
        )
    if suite not in ("calibration", "spatial"):
        raise ValueError(f"suite must be 'calibration' or 'spatial', got {suite!r}")
    used = {f[1] for name in exclude for f in json.loads((OUT_DIR / name).read_text())["frames"]}
    calibration = {
        t: [(e, n) for e, n in eps if e not in used]
        for t, eps in episodes.items()
        if (t in spatial) == (suite == "spatial")
    }
    frames = draw_frames(calibration, seed=seed)
    extra = (
        {}
        if (seed, suite, exclude) == (SEED, "calibration", ())
        else {"drawn_from": suite, "excluded": list(exclude)}
    )
    return extra | {
        "dataset": DATASET,
        "revision": DATASET_REVISION,
        "evaluated_suite": "libero_spatial",
        "seed": seed,
        "n_frames": N_FRAMES,
        "dataset_tasks": len(names),
        "calibration_tasks": len(calibration),
        "calibration_episodes": sum(len(e) for e in calibration.values()),
        "frames_per_task": dict(
            sorted(Counter(str(t) for t, _, _ in frames).items(), key=lambda kv: int(kv[0]))
        ),
        "tasks": {str(t): names[t] for t in sorted(calibration)},
        "frames": [list(f) for f in frames],  # [task_index, episode_index, frame_index]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--suite", default="calibration", choices=("calibration", "spatial"))
    parser.add_argument("--exclude", action="append", default=[], help="index file in outputs/")
    parser.add_argument("--out", default=OUT.name, help="file name in analysis/outputs/")
    args = parser.parse_args()
    if args.out == OUT.name and (args.seed, args.suite, args.exclude) != (SEED, "calibration", []):
        parser.error("another draw needs its own --out; the default file is the compressors' set")
    OUT = OUT_DIR / args.out
    result = build(args.seed, args.suite, tuple(args.exclude))
    head = json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=1)
    frames = ",\n".join(f"  {json.dumps(f)}" for f in result["frames"])
    OUT.write_text(f'{head[:-2]},\n "frames": [\n{frames}\n ]\n}}\n')
    assert json.loads(OUT.read_text()) == result
    print({k: v for k, v in result.items() if k not in ("frames", "tasks")})

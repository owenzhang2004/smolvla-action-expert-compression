"""The calibration set: a seeded draw of demonstration frames, shared by every compressor.

Design (course-design.md section 3.1, Calibration): 256 frames of `lerobot/libero` from the suites
other than the evaluated one, cycling through their tasks in a seeded order so each of the 30 tasks
gives 8 or 9 frames, with a random episode and frame within the task. The drawn (episode, frame)
pairs are committed (analysis/outputs/calibration_libero_spatial.json, written by
analysis/calibration_set.py), so every compressor reads the identical set.
"""

import random
import re

DATASET = "lerobot/libero"
DATASET_REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"  # env/pins.md
N_FRAMES = 256
SEED = 0

# LIBERO-Spatial's tasks, from libero/libero/benchmark/libero_suite_task_map.py at LIBERO commit
# 8f1084e3. The dataset stores the same sentences with spaces.
SPATIAL_TASKS = tuple(
    f"pick_up_the_black_bowl_{where}_and_place_it_on_the_plate"
    for where in (
        "between_the_plate_and_the_ramekin",
        "next_to_the_ramekin",
        "from_table_center",
        "on_the_cookie_box",
        "in_the_top_drawer_of_the_wooden_cabinet",
        "on_the_ramekin",
        "next_to_the_cookie_box",
        "on_the_stove",
        "next_to_the_plate",
        "on_the_wooden_cabinet",
    )
)


def normalize(task: str) -> str:
    """'Pick up the bowl.' -> 'pick_up_the_bowl', the form LIBERO's task map uses."""
    return re.sub(r"[^a-z0-9]+", "_", task.lower()).strip("_")


def draw_frames(
    episodes: dict[int, list[tuple[int, int]]], n: int = N_FRAMES, seed: int = SEED
) -> list[tuple[int, int, int]]:
    """n (task, episode, frame) triples.

    `episodes` maps each calibration task to its (episode_index, length) pairs. Tasks are visited
    round-robin in a seeded order; each visit picks a random episode of the task and a random frame.
    """
    if not episodes or any(not eps for eps in episodes.values()):
        raise ValueError("every calibration task needs at least one episode")
    rng = random.Random(f"aec-calibration:{seed}")
    order = sorted(episodes)
    rng.shuffle(order)
    frames = []
    for k in range(n):
        task = order[k % len(order)]
        episode, length = rng.choice(sorted(episodes[task]))
        frames.append((task, episode, rng.randrange(length)))
    return frames

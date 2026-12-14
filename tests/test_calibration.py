"""The calibration draw is seeded, balanced over tasks, and matches the committed index file."""

import json
from collections import Counter
from pathlib import Path

import pytest

from aec.calibration import DATASET_REVISION, N_FRAMES, SPATIAL_TASKS, draw_frames, normalize

INDEX = Path(__file__).resolve().parents[1] / "analysis" / "outputs" / "calibration_libero_spatial.json"
EPISODES = {task: [(task * 100 + e, 50 + 10 * e) for e in range(4)] for task in range(30)}


def test_draw_is_seeded():
    assert draw_frames(EPISODES) == draw_frames(EPISODES)
    assert draw_frames(EPISODES, seed=1) != draw_frames(EPISODES)
    assert len(draw_frames(EPISODES)) == N_FRAMES == 256


def test_every_task_gives_eight_or_nine_frames():
    counts = Counter(task for task, _, _ in draw_frames(EPISODES))
    assert set(counts) == set(EPISODES) and set(counts.values()) == {8, 9}


def test_frames_exist_in_their_episode():
    lengths = {episode: length for eps in EPISODES.values() for episode, length in eps}
    for task, episode, frame in draw_frames(EPISODES):
        assert episode // 100 == task and 0 <= frame < lengths[episode]


def test_draw_does_not_depend_on_input_order():
    shuffled = {t: list(reversed(EPISODES[t])) for t in reversed(EPISODES)}
    assert draw_frames(shuffled) == draw_frames(EPISODES)


def test_a_task_without_episodes_is_refused():
    with pytest.raises(ValueError):
        draw_frames({0: [(0, 10)], 1: []})


def test_normalize_matches_the_task_map_form():
    sentence = "pick up the black bowl on the stove and place it on the plate"
    assert normalize(sentence) in SPATIAL_TASKS and len(set(SPATIAL_TASKS)) == 10


def test_committed_index_file():
    index = json.loads(INDEX.read_text())
    assert index["revision"] == DATASET_REVISION and index["evaluated_suite"] == "libero_spatial"
    assert (index["dataset_tasks"], index["calibration_tasks"], len(index["frames"])) == (40, 30, 256)
    assert set(index["frames_per_task"].values()) == {8, 9}
    assert not any(normalize(name) in SPATIAL_TASKS for name in index["tasks"].values())
    assert {str(task) for task, _, _ in index["frames"]} == set(index["tasks"])

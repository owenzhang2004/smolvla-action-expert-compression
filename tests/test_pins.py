"""Every copy of a version pin agrees with env/pins.md.

The pins (LeRobot commit, checkpoint repo and revision, minimum Python) are written in several places
because each consumer needs them locally: pip reads env/requirements-hpc.txt, the smoke test checks
the installed commit and downloads the snapshot, aec.manifest reads the safetensors header, sessions
read CLAUDE.md. env/pins.md is the reference; this test fails if any copy drifts from it. It reads
files as text and imports nothing from scripts/.
"""

import re
import tomllib
from pathlib import Path

from aec.calibration import DATASET, DATASET_REVISION
from aec.manifest import BACKBONE, BACKBONE_REVISION, REPO, REVISION

ROOT = Path(__file__).resolve().parents[1]
SHA = r"[0-9a-f]{40}"


def text(rel: str) -> str:
    return (ROOT / rel).read_text()


def row(name: str) -> str:
    """The `| name | ... |` row of the table in env/pins.md."""
    rows = [line for line in text("env/pins.md").splitlines() if line.startswith(f"| {name} |")]
    assert len(rows) == 1, f"env/pins.md should have exactly one '{name}' row"
    return rows[0]


def one(pattern: str, source: str, where: str) -> str:
    found = set(re.findall(pattern, source))
    assert len(found) == 1, f"{where}: expected one value for {pattern!r}, found {sorted(found)}"
    return found.pop()


LEROBOT_COMMIT = one(rf"commit `({SHA})`", row("LeRobot"), "env/pins.md LeRobot row")
LEROBOT_VERSION = one(r"version (\d+\.\d+\.\d+)", row("LeRobot"), "env/pins.md LeRobot row")
CHECKPOINT_REPO = one(r"`([\w-]+/[\w-]+)` at revision", row("Checkpoint"), "env/pins.md Checkpoint row")
CHECKPOINT_REVISION = one(rf"revision `({SHA})`", row("Checkpoint"), "env/pins.md Checkpoint row")
BACKBONE_REPO = one(r"`([\w-]+/[\w.-]+)` at revision", row("Backbone"), "env/pins.md Backbone row")
BACKBONE_PIN = one(rf"revision `({SHA})`", row("Backbone"), "env/pins.md Backbone row")
DATASET_PIN = one(rf"revision `({SHA})`", row("Calibration dataset"), "env/pins.md dataset row")
PYTHON_MIN = one(r"(\d+\.\d+) or newer", row("Python"), "env/pins.md Python row")


def test_lerobot_commit_everywhere():
    requirements = text("env/requirements-hpc.txt")
    assert one(rf"huggingface/lerobot@({SHA})", requirements, "requirements") == LEROBOT_COMMIT
    smoke = text("scripts/smoke_test.py")
    assert one(rf'LEROBOT_COMMIT = "({SHA})"', smoke, "smoke_test.py") == LEROBOT_COMMIT
    claude = text("CLAUDE.md")
    assert one(rf"LeRobot commit `({SHA})`", claude, "CLAUDE.md") == LEROBOT_COMMIT
    assert one(r"LeRobot commit `\w+` \(version (\d+\.\d+\.\d+)\)", claude, "CLAUDE.md") == LEROBOT_VERSION


def test_checkpoint_everywhere():
    assert (REPO, REVISION) == (CHECKPOINT_REPO, CHECKPOINT_REVISION)  # aec.manifest
    smoke = text("scripts/smoke_test.py")
    assert one(r'CHECKPOINT = "([\w-]+/[\w-]+)"', smoke, "smoke_test.py") == CHECKPOINT_REPO
    assert one(rf'REVISION = "({SHA})"', smoke, "smoke_test.py") == CHECKPOINT_REVISION
    claude = text("CLAUDE.md")
    assert one(r"Checkpoint `([\w-]+/[\w-]+)`", claude, "CLAUDE.md") == CHECKPOINT_REPO
    assert one(rf"at revision `({SHA})`", claude, "CLAUDE.md") == CHECKPOINT_REVISION


def test_backbone_everywhere():
    assert (BACKBONE, BACKBONE_REVISION) == (BACKBONE_REPO, BACKBONE_PIN)  # aec.manifest


def test_calibration_dataset_everywhere():
    assert f"`{DATASET}` at revision `{DATASET_REVISION}`" in row("Calibration dataset")
    assert DATASET_REVISION == DATASET_PIN


def test_no_other_commit_hashes_in_pin_files():
    """A stale second hash in a pin file (e.g. an old revision left in a comment) is drift too."""
    allowed = {LEROBOT_COMMIT, CHECKPOINT_REVISION, BACKBONE_PIN, DATASET_PIN}
    for rel in ("env/pins.md", "env/requirements-hpc.txt", "scripts/smoke_test.py", "src/aec/manifest.py"):
        assert set(re.findall(SHA, text(rel))) <= allowed, rel


def test_python_minimum_everywhere():
    project = tomllib.loads(text("pyproject.toml"))["project"]
    assert project["requires-python"] == f">={PYTHON_MIN}"
    assert f"Python {PYTHON_MIN} or newer" in text("CLAUDE.md")
    assert one(r'"python=(\d+\.\d+)"', text("scripts/setup_env.sh"), "setup_env.sh") == PYTHON_MIN

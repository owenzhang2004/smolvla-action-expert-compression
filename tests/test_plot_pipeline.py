"""The pipeline diagram is written, and its byte counts come from storage.py."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

SPEC = importlib.util.spec_from_file_location(
    "plot_pipeline", Path(__file__).parents[1] / "analysis" / "plot_pipeline.py"
)
plot_pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_pipeline)


def test_diagram_is_written(tmp_path):
    out = plot_pipeline.draw(tmp_path / "pipeline.png")
    assert out.exists() and out.stat().st_size > 50_000


def test_no_byte_count_is_typed_in():
    source = Path(plot_pipeline.__file__).read_text()
    assert "951" not in source and "950" not in source and "99 " not in source

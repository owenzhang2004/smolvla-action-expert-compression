"""The power script reproduces the 500-episode figures already in course-design.md §5.1,
and gives the 150-episode figures the Dec 2 re-plan cites."""

import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "analysis" / "noninferiority_power.py"
_spec = importlib.util.spec_from_file_location("noninferiority_power", _path)
pw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pw)


def test_reproduces_design_numbers_at_500():
    # §5.1: SE ≈ 2.0, passes above ≈ −1.7, power ≈ 0.80 at 0 and ≈ 0.44 at −2 (20% discordance);
    # SE ≈ 2.6, power ≈ 0.60 at 35% discordance.
    assert pw.paired_se(500, 0.20) == pytest.approx(2.0, abs=0.01)
    assert pw.pass_bar(500, 0.20) == pytest.approx(-1.7, abs=0.05)
    assert pw.power(500, 0.20, 0) == pytest.approx(0.80, abs=0.01)
    assert pw.power(500, 0.20, -2) == pytest.approx(0.44, abs=0.01)
    assert pw.paired_se(500, 0.35) == pytest.approx(2.6, abs=0.06)
    assert pw.power(500, 0.35, 0) == pytest.approx(0.60, abs=0.01)


def test_replan_numbers_at_150():
    assert pw.paired_se(150, 0.20) == pytest.approx(3.65, abs=0.01)
    assert pw.pass_bar(150, 0.20) == pytest.approx(1.0, abs=0.05)
    assert pw.power(150, 0.20, 0) == pytest.approx(0.39, abs=0.01)
    assert pw.power(150, 0.35, 0) == pytest.approx(0.27, abs=0.01)
    assert pw.wilson_half_width(0.9, 150) == pytest.approx(4.8, abs=0.05)
    assert pw.wilson_half_width(0.9, 500) == pytest.approx(2.6, abs=0.05)

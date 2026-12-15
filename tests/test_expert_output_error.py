"""The open-loop output-error comparison, on a small synthetic block."""

import importlib.util
from pathlib import Path

import torch

from aec.compress.storage import MLPDims, matched_rank

spec = importlib.util.spec_from_file_location(
    "expert_output_error", Path(__file__).resolve().parents[1] / "analysis" / "expert_output_error.py"
)
eoe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eoe)

D = MLPDims(E=16, F=48, group_E=4, group_F=8)


def block(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ws = {
        "gate": torch.randn(D.F, D.E, generator=g) * 0.05,
        "up": torch.randn(D.F, D.E, generator=g) * 0.05,
        "down": torch.randn(D.E, D.F, generator=g) * 0.05,
    }

    def moment(width: int) -> torch.Tensor:  # inputs that live mostly in 3 directions
        x = torch.randn(400, 3, generator=g, dtype=torch.float64) @ torch.randn(
            3, width, generator=g, dtype=torch.float64
        )
        x = x + 0.05 * torch.randn(400, width, generator=g, dtype=torch.float64)
        return x.T @ x

    return ws, {"gate_up": moment(D.E), "down": moment(D.F)}


def test_data_aware_methods_beat_their_data_free_versions():
    ws, moments = block()
    e = eoe.block_errors(ws, moments, 4, matched_rank(D, 4), D)
    assert set(e) == set(eoe.METHODS) and all(set(v) == {"gate_up", "down"} for v in e.values())
    for name in ("gate_up", "down"):
        assert e["gptq"][name] < e["rtn"][name]
        assert e["wsvd"][name] < e["svd"][name]
        assert all(0 <= e[m][name] < 1.5 for m in e)


def test_table_has_a_row_per_byte_point():
    ws, moments = block()
    points = [{"bits": b, "matched_rank": matched_rank(D, b)} for b in (2, 4)]
    layer = {
        "kind": "self",
        **{str(p["bits"]): eoe.block_errors(ws, moments, p["bits"], p["matched_rank"], D) for p in points},
    }
    result = {
        "moments": {"frames": 2, "rows_per_layer": 1000, "device": "cpu"},
        "byte_points": points,
        "layers": {"0": layer},
    }
    table = eoe.format_table(result)
    rows = [line for line in table.splitlines() if "[" in line]
    assert len(rows) == 2 * len(points) and "wsvd" in table  # one row per input and byte point


def test_held_out_scoring_fits_on_one_capture_and_measures_on_another():
    ws, fit = block(seed=0)
    _, other = block(seed=1)  # inputs along other directions
    rank = matched_rank(D, 4)
    inside = eoe.block_errors(ws, fit, 4, rank, D)
    outside = eoe.block_errors(ws, fit, 4, rank, D, score=other)
    refit = eoe.block_errors(ws, other, 4, rank, D)
    for name in ("gate_up", "down"):
        # Fitted to the first inputs, so worse on inputs it never saw, and worse than a fit to those.
        assert outside["wsvd"][name] > inside["wsvd"][name]
        assert outside["wsvd"][name] > refit["wsvd"][name]
        assert outside["gptq"][name] > refit["gptq"][name]
    # A method that uses no inputs is the same weights either way: only the scoring inputs differ.
    assert outside["svd"] != inside["svd"]
    assert eoe.block_errors(ws, other, 4, rank, D, score=other)["svd"] == refit["svd"]
    table = eoe.format_table(
        {
            "moments": {"frames": 2, "rows_per_layer": 10, "device": "cpu", "index": "a.json"},
            "scored_on": {"frames": 3, "rows_per_layer": 15, "device": "cpu", "index": "b.json"},
            "byte_points": [{"bits": 4, "matched_rank": rank}],
            "layers": {"0": {"kind": "self", "4": outside}},
        }
    )
    assert "Scored on b.json" in table and "fitted on a.json (held out)" in table and "on 3 frames" in table


def test_open_loop_figure_plots_the_layer_means(tmp_path):
    import pytest

    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(
        "plot_open_loop", Path(__file__).resolve().parents[1] / "analysis" / "plot_open_loop.py"
    )
    pol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pol)
    points = [{"bits": b, "matched_rank": matched_rank(D, b)} for b in (2, 4)]
    layers = {}
    for i in (0, 1):
        ws, moments = block(seed=i)
        layers[str(i)] = {
            str(p["bits"]): eoe.block_errors(ws, moments, p["bits"], p["matched_rank"], D) for p in points
        }
    data = pol.plot({"byte_points": points, "layers": layers}, tmp_path / "open_loop.png")
    assert (tmp_path / "open_loop.png").stat().st_size > 10_000
    expected = (layers["0"]["4"]["gptq"]["down"] + layers["1"]["4"]["gptq"]["down"]) / 2
    assert data["down"]["gptq"][1] == pytest.approx(expected)
    assert set(data) == {"gate_up", "down"} and set(data["down"]) == {"svd", "wsvd", "rtn", "gptq"}

"""Kept-energy curves of the weight and whitened spectra, on a small synthetic block."""

import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "expert_spectra", Path(__file__).resolve().parents[1] / "analysis" / "expert_spectra.py"
)
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)

E, F = 16, 48


def block(seed: int = 0):
    """Random weights (flat spectrum) read by inputs that live mostly in 3 directions."""
    g = torch.Generator().manual_seed(seed)
    ws = {
        n: torch.randn(*shape, generator=g, dtype=torch.float64)
        for n, shape in (("gate", (F, E)), ("up", (F, E)), ("down", (E, F)))
    }

    def moment(width: int) -> torch.Tensor:
        x = torch.randn(400, 3, generator=g, dtype=torch.float64) @ torch.randn(
            3, width, generator=g, dtype=torch.float64
        )
        x = x + 0.01 * torch.randn(400, width, generator=g, dtype=torch.float64)
        return x.T @ x

    return ws, {"gate_up": moment(E), "down": moment(F)}


def test_kept_energy_by_hand():
    kept = sp.kept_energy(torch.tensor([3.0, 4.0, 0.0]))  # energies 9, 16, 0 in the order given
    assert kept.tolist() == pytest.approx([0.0, 0.36, 1.0, 1.0])
    assert sp.rank_for(kept, 0.36) == 1 and sp.rank_for(kept, 0.5) == 2 and sp.rank_for(kept, 1.0) == 2


def test_weight_curve_is_the_error_of_truncated_svd():
    ws, moments = block()
    curve = sp.block_spectra(ws, moments)["down"]["weight"]
    u, s, vh = torch.linalg.svd(ws["down"], full_matrices=False)
    approx = (u[:, :5] * s[:5]) @ vh[:5]
    lost = float(((ws["down"] - approx) ** 2).sum() / (ws["down"] ** 2).sum())
    assert float(curve[5]) == pytest.approx(1 - lost)
    assert float(curve[0]) == 0 and float(curve[-1]) == pytest.approx(1)


def test_inputs_in_few_directions_concentrate_the_whitened_spectrum():
    ws, moments = block()
    curves = sp.block_spectra(ws, moments)
    for name in ("gate_up", "down"):
        assert float(curves[name]["whitened"][3]) > 0.99  # the inputs' 3 directions carry the output
        assert float(curves[name]["weight"][3]) < 0.5  # random weights: no 3 directions dominate


def test_summary_table_and_figure(tmp_path):
    pytest.importorskip("matplotlib")
    curves = [sp.block_spectra(*block(seed)) for seed in (0, 1)]
    points = [{"bits": 4, "matched_rank": 5}]
    result = {"moments": {"frames": 2}, "byte_points": points, "layers": 2} | sp.summarize(curves, [5])
    mean, lo, hi = result["down"]["weight"]["kept_at_rank"]["5"]
    assert lo <= mean <= hi
    assert mean == pytest.approx(sum(float(c["down"]["weight"][5]) for c in curves) / 2)
    assert result["gate_up"]["whitened"]["rank_for"]["0.99"][2] <= 3
    table = sp.format_table(result)
    assert "gate_up" in table and "rank that keeps 90%" in table
    sp.plot(result | {"byte_points": points}, tmp_path / "spectra.png")
    assert (tmp_path / "spectra.png").stat().st_size > 10_000

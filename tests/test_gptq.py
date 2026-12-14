"""GPTQ keeps RTN's grid and bytes and lowers the output error on correlated inputs."""

import pytest
import torch

from aec.compress.gptq import output_error, quantize_gptq
from aec.compress.rtn import code_range, quantize_rtn

OUT, IN, GROUP = 24, 32, 8


def problem(seed: int = 0, n: int = 512):
    """A weight and inputs whose features are strongly correlated (a low-rank mix plus noise)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(OUT, IN, generator=g) * 0.05
    x = torch.randn(n, 6, generator=g) @ torch.randn(6, IN, generator=g) + 0.1 * torch.randn(
        n, IN, generator=g
    )
    return w, x, x.double().T @ x.double()


def test_output_error_is_the_error_over_the_inputs():
    w, x, h = problem()
    approx = quantize_rtn(w, 4, GROUP).dequantize()
    direct = float(((x.double() @ (w.double() - approx.double()).T) ** 2).sum())
    assert output_error(w, approx, h) == pytest.approx(direct, rel=1e-9)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
def test_lower_output_error_than_rtn_on_correlated_inputs(bits):
    w, _, h = problem()
    rtn = output_error(w, quantize_rtn(w, bits, GROUP).dequantize(), h)
    gptq = output_error(w, quantize_gptq(w, h, bits, GROUP).dequantize(), h)
    assert gptq < 0.7 * rtn


@pytest.mark.parametrize("bits", [2, 4])
def test_same_grid_and_bytes_as_rtn(bits):
    w, _, h = problem(1)
    rtn, gptq = quantize_rtn(w, bits, GROUP), quantize_gptq(w, h, bits, GROUP)
    assert gptq.nbytes == rtn.nbytes and torch.equal(gptq.scales, rtn.scales)
    lo, hi = code_range(bits)
    assert lo <= int(gptq.codes().min()) and int(gptq.codes().max()) <= hi
    assert not torch.equal(gptq.codes(), rtn.codes())


def test_uncorrelated_inputs_give_rtn():
    """With H = I no column can cancel another's error, so every rounding is RTN's."""
    w, _, _ = problem(2)
    gptq = quantize_gptq(w, torch.eye(IN, dtype=torch.float64), 4, GROUP)
    assert torch.equal(gptq.codes(), quantize_rtn(w, 4, GROUP).codes())


def test_first_column_is_rounded_like_rtn():
    """No correction has reached column 0 when it is rounded."""
    w, _, h = problem(3)
    assert torch.equal(quantize_gptq(w, h, 3, GROUP).codes()[:, 0], quantize_rtn(w, 3, GROUP).codes()[:, 0])


def test_a_dead_input_does_not_break_the_factorization():
    w, x, _ = problem(4)
    x[:, 5] = 0.0
    h = x.double().T @ x.double()
    q = quantize_gptq(w, h, 4, GROUP)
    assert torch.isfinite(q.dequantize()).all() and int(q.codes()[:, 5].abs().max()) == 0


def test_wrong_hessian_shape_is_refused():
    w, _, _ = problem()
    with pytest.raises(ValueError, match="hessian"):
        quantize_gptq(w, torch.eye(IN + 1), 4, GROUP)

"""Activation-whitened SVD (src/aec/compress/whiten.py) on synthetic matrices at the expert's MLP shapes.

Checked against independent computations: output error from explicit inputs X, Eckart-Young on W S,
and plain SVD when the inputs are isotropic.
"""

import pytest

torch = pytest.importorskip("torch")

from aec.compress.storage import lowrank_bytes  # noqa: E402
from aec.compress.svd import truncated_svd  # noqa: E402
from aec.compress.whiten import (  # noqa: E402
    output_error,
    second_moment,
    whitened_spectrum,
    whitened_svd,
)

E, F = 480, 1280


def gate_up(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: (torch.randn(F, E, generator=g) * 0.02).to(torch.bfloat16) for n in ("gate", "up")}


def inputs(n, k, seed=1, noise=0.0):
    """n inputs of width E concentrated in k random directions (plus isotropic noise)."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(E, k, generator=g, dtype=torch.float64))[0]
    scales = torch.linspace(3.0, 1.0, k, dtype=torch.float64)
    x = (torch.randn(n, k, generator=g, dtype=torch.float64) * scales) @ basis.T
    return x + noise * torch.randn(n, E, generator=g, dtype=torch.float64)


def rel_output_error_from_x(ws, approx, x):
    num = sum(((ws[n].double() - approx[n].double()) @ x.T).pow(2).sum() for n in ws)
    den = sum((ws[n].double() @ x.T).pow(2).sum() for n in ws)
    return float(num / den) ** 0.5


def test_output_error_matches_explicit_inputs():
    ws = gate_up()
    x = inputs(2000, 60, noise=0.1)
    approx = truncated_svd(ws, 99).reconstruct()
    assert output_error(ws, approx, second_moment(x)) == pytest.approx(
        rel_output_error_from_x(ws, approx, x), rel=1e-9
    )


@pytest.mark.parametrize("rank", [0, 51, 99, 195])
def test_whitened_error_is_eckart_young_on_ws_and_beats_plain(rank):
    ws = gate_up()
    x = inputs(4000, 120, noise=0.05)
    c = second_moment(x)
    sigma2 = whitened_spectrum(ws, c, ridge=0.0) ** 2  # C is full rank here, so no ridge is needed
    floor = float(sigma2[rank:].sum() / sigma2.sum()) ** 0.5

    exact = whitened_svd(ws, c, rank, dtype=torch.float64, ridge=0.0).reconstruct()
    assert rel_output_error_from_x(ws, exact, x) == pytest.approx(floor, abs=1e-6)

    plain = truncated_svd(ws, rank, dtype=torch.float64).reconstruct()
    assert rel_output_error_from_x(ws, exact, x) <= rel_output_error_from_x(ws, plain, x) + 1e-9


def test_isotropic_inputs_give_plain_svd():
    ws = gate_up()
    for rank in (51, 99):
        white = whitened_svd(ws, 4.0 * torch.eye(E), rank, dtype=torch.float64).reconstruct()
        plain = truncated_svd(ws, rank, dtype=torch.float64).reconstruct()
        for n in ws:
            assert torch.allclose(white[n], plain[n], atol=1e-8)


def test_concentrated_inputs_rescue_a_flat_spectrum():
    """The intuition behind P2: W is noise-like (flat spectrum, plain SVD loses most of the output at
    rank 51), but if the inputs live in 40 directions, rank 51 keeps nearly all of it."""
    ws = gate_up()
    x = inputs(4000, 40, noise=0.001)
    c = second_moment(x)
    plain = output_error(ws, truncated_svd(ws, 51).reconstruct(), c)
    white = output_error(ws, whitened_svd(ws, c, 51).reconstruct(), c)
    assert plain > 0.8 and white < 0.01


@pytest.mark.parametrize("rank", [51, 99, 195])
def test_bytes_equal_plain_svd_and_bf16_stays_near_floor(rank):
    ws = gate_up()
    x = inputs(4000, 200, noise=0.05)
    c = second_moment(x)
    f = whitened_svd(ws, c, rank)
    assert f.nbytes == lowrank_bytes(2 * F, E, rank) == truncated_svd(ws, rank).nbytes
    sigma2 = whitened_spectrum(ws, c) ** 2
    floor = float(sigma2[rank:].sum() / sigma2.sum()) ** 0.5
    assert floor <= output_error(ws, f.reconstruct(), c) <= floor + 2e-3


def test_rejects_mismatched_covariance():
    with pytest.raises(ValueError):
        whitened_svd(gate_up(), torch.eye(F), 10)

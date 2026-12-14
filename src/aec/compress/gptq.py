"""GPTQ: quantization that uses the layer's inputs to choose each rounding (Frantar et al., 2022).

RTN rounds every weight to its nearest grid point. GPTQ rounds one input column at a time and, after
each column, shifts the columns not yet rounded to cancel the output error just made. For a layer
y = W x with inputs X (one row per sample), the output error of an approximation W_hat is

    ||X (W - W_hat)^T||_F^2 = tr((W - W_hat) H (W - W_hat)^T),    H = X^T X.

With U the upper Cholesky factor of H^-1 (H^-1 = U^T U), rounding column j to q_j leaves the error
e = (w_j - q_j) / U[j, j], and the best correction of the later columns is W[:, k] -= e * U[j, k].

The grid is RTN's: the same per-(row, group) bf16 scales, taken from the original weights, and the
same packed codes. So a GPTQ matrix stores exactly the bytes of the RTN matrix at the same bits, and
only the codes differ.
"""

import torch

from aec.compress.rtn import RTNWeight, code_range, pack_codes, quantize_rtn

DAMP = 0.01  # added to H's diagonal as a fraction of its mean, as in the paper


def output_error(w: torch.Tensor, approx: torch.Tensor, hessian: torch.Tensor) -> float:
    """tr((W - W_hat) H (W - W_hat)^T) in float64: the squared output error over the inputs behind H."""
    d = w.detach().double() - approx.detach().double()
    return float(((d @ hessian.double()) * d).sum())


def quantize_gptq(
    w: torch.Tensor, hessian: torch.Tensor, bits: int, group: int, damp: float = DAMP
) -> RTNWeight:
    """Quantize `w` (out x in) on RTN's grid, compensating with `hessian` = X^T X (in x in)."""
    out_f, in_f = w.shape
    if hessian.shape != (in_f, in_f):
        raise ValueError(f"hessian is {tuple(hessian.shape)}, expected {(in_f, in_f)}")
    grid = quantize_rtn(w, bits, group)  # the scales, and the validation of shape and group
    step = grid.scales.double().repeat_interleave(group, dim=1)  # (out, in): grid step of every weight
    lo, hi = code_range(bits)

    work = w.detach().double().clone()
    h = hessian.detach().double().clone()
    dead = torch.diag(h) <= 0  # an input that was always zero: its weights do not matter
    h[dead, dead] = 1.0
    work[:, dead] = 0.0
    h += damp * torch.diag(h).mean() * torch.eye(in_f, dtype=torch.float64)
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)

    codes = torch.empty(out_f, in_f, dtype=torch.int8)
    for j in range(in_f):
        code = torch.clamp(torch.round(work[:, j] / step[:, j]), lo, hi)
        codes[:, j] = code.to(torch.int8)
        err = (work[:, j] - code * step[:, j]) / u[j, j]
        work[:, j + 1 :] -= err[:, None] * u[j, j + 1 :][None, :]
    return RTNWeight(pack_codes(codes, bits), grid.scales, bits, group, (out_f, in_f))

"""Activation-whitened truncated SVD (SVD-LLM style): the best rank-r layer for the inputs it sees.

Plain SVD minimizes the weight error ||W - W_hat||_F. What the network feels is the output error on
real inputs, ||(W - W_hat) X||_F, with X (in x n) the layer's inputs on the calibration set. Write the
input second-moment matrix C = X X^T / n = S S^T (Cholesky, S lower-triangular). Then

    ||(W - W_hat) X||_F^2 = n * ||(W - W_hat) S||_F^2,

so the best rank-r W_hat for the output is found by Eckart-Young on W S: with W S = U diag(sigma) V^T,
W_hat = U_r diag(sigma_r) V_r^T S^{-1}, and the relative output error is
sqrt(sum_{i > r} sigma_i^2 / sum_i sigma_i^2). The sigma_i are the "whitened spectrum".

If C is a multiple of the identity (inputs equally spread in every direction) this is plain SVD. If
the inputs occupy few directions, W S has few large singular values and a small rank keeps almost all
of the output, even when W's own spectrum is flat.

Storage is the same as plain SVD: S^{-1} is folded into B, so A (out x r) and B (r x in) are bf16 and
the matched ranks of `storage.py` apply unchanged. C is the uncentered second moment (the output error
includes the mean). A small ridge, relative to the mean diagonal, keeps S invertible when C is
rank-deficient.
"""

from collections.abc import Mapping

import torch

from aec.compress.svd import LowRankFactors

RIDGE = 1e-6


def input_factor(cov: torch.Tensor, ridge: float = RIDGE) -> torch.Tensor:
    """Lower-triangular S with S S^T = C + ridge * mean(diag C) * I, in float64."""
    c = cov.detach().double()
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError(f"covariance must be square, got {tuple(c.shape)}")
    c = (c + c.T) / 2
    c = c + ridge * c.diagonal().mean() * torch.eye(c.shape[0], dtype=c.dtype)
    return torch.linalg.cholesky(c)


def second_moment(x: torch.Tensor) -> torch.Tensor:
    """C = X^T X / n for inputs stacked as rows (n x in), in float64."""
    x = x.detach().double().reshape(-1, x.shape[-1])
    return x.T @ x / x.shape[0]


def whitened_spectrum(
    mats: Mapping[str, torch.Tensor], cov: torch.Tensor, ridge: float = RIDGE
) -> torch.Tensor:
    """Singular values of W S for `mats` stacked along the output dimension (they share one input)."""
    w = torch.cat([m.detach().double() for m in mats.values()])
    return torch.linalg.svdvals(w @ input_factor(cov, ridge))


def whitened_svd(
    mats: Mapping[str, torch.Tensor],
    cov: torch.Tensor,
    rank: int,
    dtype: torch.dtype = torch.bfloat16,
    ridge: float = RIDGE,
) -> LowRankFactors:
    """Best rank-`rank` factorization for output error under input second moment `cov`."""
    if not mats or len({m.shape[1] for m in mats.values()}) != 1:
        raise ValueError("need one or more matrices with one shared in_features")
    w = torch.cat([m.detach().double() for m in mats.values()])
    if cov.shape != (w.shape[1], w.shape[1]):
        raise ValueError(f"covariance {tuple(cov.shape)} does not match in_features {w.shape[1]}")
    if not 0 <= rank <= min(w.shape):
        raise ValueError(f"rank {rank} outside [0, {min(w.shape)}] for stacked shape {tuple(w.shape)}")
    s = input_factor(cov, ridge)
    u, sigma, vh = torch.linalg.svd(w @ s, full_matrices=False)
    root = sigma[:rank].sqrt()
    a = u[:, :rank] * root
    # B = diag(root) V_r^T S^{-1}: solve B S = diag(root) V_r^T rather than inverting S.
    b = torch.linalg.solve_triangular(s, root[:, None] * vh[:rank], upper=False, left=False)
    return LowRankFactors(a.to(dtype), b.to(dtype), {n: m.shape[0] for n, m in mats.items()})


def output_error(
    ws: Mapping[str, torch.Tensor], approx: Mapping[str, torch.Tensor], cov: torch.Tensor
) -> float:
    """sqrt(tr(D C D^T) / tr(W C W^T)) with D = W - W_hat over all matrices together: the relative
    output error ||(W - W_hat) X||_F / ||W X||_F when C = X^T X / n. All matrices share the input."""
    c = cov.detach().double()

    def energy(d: torch.Tensor) -> torch.Tensor:  # tr(d C d^T)
        return (d @ c * d).sum()

    num = sum(energy(ws[n].double() - approx[n].double()) for n in ws)
    den = sum(energy(ws[n].double()) for n in ws)
    return float(num / den) ** 0.5

"""Truncated SVD of the expert's linear layers, one rank per factorization group.

W = U diag(sigma) V^T. Keeping the r largest singular values is the best rank-r approximation in
Frobenius norm (Eckart-Young): ||W - W_r||_F^2 = sum_{i > r} sigma_i^2. W_r is stored as bf16
factors A = U_r diag(sigma_r)^(1/2) (out x r) and B = diag(sigma_r)^(1/2) V_r^T (r x in), so
y = A (B x) costs r * (out + in) * 2 bytes (`storage.lowrank_bytes`).

Matrices that read the same input are stacked along the output dimension and factored jointly,
sharing B: gate + up (2560 x 480) and, in self-attention layers, Q + K + V (1600 x 480). In
cross-attention layers K and V read the VLM cache (320 wide) while Q reads the expert (480 wide),
so each matrix is factored alone.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

Group = tuple[str, ...]  # matrices factored together; a 1-tuple is per-matrix SVD


@dataclass(frozen=True)
class LowRankFactors:
    A: torch.Tensor  # (sum of members' out_features, rank)
    B: torch.Tensor  # (rank, in_features)
    out_features: dict[str, int]  # members in stacking order

    @property
    def rank(self) -> int:
        return self.B.shape[0]

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.A, self.B))

    def reconstruct(self) -> dict[str, torch.Tensor]:
        """Each member's float64 approximation A_i @ B."""
        full = self.A.double() @ self.B.double()
        parts = torch.split(full, list(self.out_features.values()))
        return dict(zip(self.out_features, parts, strict=True))


def truncated_svd(
    mats: Mapping[str, torch.Tensor], rank: int, dtype: torch.dtype = torch.bfloat16
) -> LowRankFactors:
    """Best rank-`rank` factorization of `mats` stacked along the output dimension (SVD in float64)."""
    if not mats or any(m.ndim != 2 for m in mats.values()):
        raise ValueError("need one or more 2-D matrices")
    if len({m.shape[1] for m in mats.values()}) != 1:
        raise ValueError(f"joint SVD needs one shared in_features: {[tuple(m.shape) for m in mats.values()]}")
    w = torch.cat([m.detach().double() for m in mats.values()])
    if not 0 <= rank <= min(w.shape):
        raise ValueError(f"rank {rank} outside [0, {min(w.shape)}] for stacked shape {tuple(w.shape)}")
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    root = s[:rank].sqrt()
    a = (u[:, :rank] * root).to(dtype)
    b = (root[:, None] * vh[:rank]).to(dtype)
    return LowRankFactors(a, b, {n: m.shape[0] for n, m in mats.items()})


def factorize(weights: Mapping[str, torch.Tensor], ranks: Mapping[Group, int]) -> dict[Group, LowRankFactors]:
    """Factor each group at its own rank. Groups must be disjoint; unnamed weights stay dense."""
    names = [n for g in ranks for n in g]
    if len(names) != len(set(names)):
        raise ValueError(f"a matrix appears in more than one group: {list(ranks)}")
    return {g: truncated_svd({n: weights[n] for n in g}, r) for g, r in ranks.items()}


def expert_groups(layer_kind: str) -> tuple[Group, ...]:
    """Factorization groups of one expert layer, in logical names gate/up/down/q/k/v/o."""
    attention = {"self": (("q", "k", "v"), ("o",)), "cross": (("q",), ("k",), ("v",), ("o",))}
    if layer_kind not in attention:
        raise ValueError(f"layer_kind must be 'self' or 'cross', got {layer_kind!r}")
    return (("gate", "up"), ("down",)) + attention[layer_kind]

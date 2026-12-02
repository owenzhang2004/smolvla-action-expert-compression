"""Plain truncated SVD of the expert's linear layers, with a rank chosen per factorization group.

Design: docs/course-design.md section 3.1 (Compressors) and 3.3 (S-W4, S-W8); bytes:
aec.compress.storage.

A weight W (out x in) has SVD W = U diag(sigma) V^T. Keeping the r largest singular values
gives the best rank-r approximation in Frobenius norm (Eckart-Young):
    ||W - W_r||_F^2 = sum_{i > r} sigma_i^2.
W_r is stored as two bf16 factors, A = U_r diag(sigma_r)^(1/2) (out x r) and
B = diag(sigma_r)^(1/2) V_r^T (r x in), so y = W x becomes y = A (B x) and costs
r * (out + in) * 2 bytes. Splitting sigma evenly keeps both factors on a similar scale in bf16.

Joint factorization: matrices that read the same input can be stacked along the output
dimension and factored together, sharing one B. In the action expert that is gate and up
(2F x E = 2560 x 480) and, in self-attention layers, Q, K and V (960 + 320 + 320 = 1600 x 480).
In cross-attention layers Q reads the action tokens while K and V read the VLM's cached keys
and values, so only per-matrix SVD applies there (`expert_groups`).

`factorize` takes a rank per group, so a rank allocator (importance-aware SVD) can reuse it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

FACTOR_DTYPE = torch.bfloat16

Group = tuple[str, ...]  # names of matrices factored together; a 1-tuple is per-matrix SVD


@dataclass(frozen=True)
class LowRankFactors:
    """W ~= A @ B. For a joint group, A's rows are the members' rows stacked in `names` order."""

    A: torch.Tensor  # (sum of out_features, rank)
    B: torch.Tensor  # (rank, in_features)
    names: Group
    out_splits: tuple[int, ...]  # out_features of each member

    @property
    def rank(self) -> int:
        return self.B.shape[0]

    @property
    def nbytes(self) -> int:
        """Stored bytes of both factors, measured from the tensors."""
        return sum(t.numel() * t.element_size() for t in (self.A, self.B))

    def reconstruct(self, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        """Each member's approximation A_i @ B, keyed by name."""
        full = self.A.to(torch.float64) @ self.B.to(torch.float64)
        parts = torch.split(full, list(self.out_splits), dim=0)
        return {n: p.to(dtype) for n, p in zip(self.names, parts, strict=True)}


def truncated_svd(
    mats: Sequence[torch.Tensor],
    rank: int,
    names: Group | None = None,
    dtype: torch.dtype = FACTOR_DTYPE,
) -> LowRankFactors:
    """Best rank-`rank` factorization of the matrices stacked along the output dimension.

    One matrix gives per-matrix SVD; several (same in_features) give joint SVD.
    The SVD is computed in float64; the factors are stored in `dtype`. Inputs are not modified.
    """
    if not mats:
        raise ValueError("no matrices given")
    names = names if names is not None else tuple(str(i) for i in range(len(mats)))
    if len(names) != len(mats):
        raise ValueError(f"{len(names)} names for {len(mats)} matrices")
    in_features = {m.shape[1] for m in mats}
    if any(m.ndim != 2 for m in mats) or len(in_features) != 1:
        shapes = [tuple(m.shape) for m in mats]
        raise ValueError(f"joint SVD needs 2-D matrices with one shared in_features, got {shapes}")
    w = torch.cat([m.detach().to(torch.float64) for m in mats], dim=0)
    if not 0 <= rank <= min(w.shape):
        raise ValueError(f"rank {rank} outside [0, {min(w.shape)}] for stacked shape {tuple(w.shape)}")

    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    root = s[:rank].sqrt()
    a = (u[:, :rank] * root).to(dtype)
    b = (root.unsqueeze(1) * vh[:rank]).to(dtype)
    return LowRankFactors(a, b, tuple(names), tuple(m.shape[0] for m in mats))


def factorize(weights: Mapping[str, torch.Tensor], ranks: Mapping[Group, int]) -> dict[Group, LowRankFactors]:
    """Factor every group in `ranks` at its own rank.

    `weights` maps names to 2-D weights; each key of `ranks` is a tuple of names factored together.
    Groups must not overlap. Matrices not named in any group are left out (kept dense by the caller).
    """
    seen: set[str] = set()
    for group in ranks:
        overlap = seen.intersection(group)
        if overlap or len(set(group)) != len(group):
            raise ValueError(f"matrix in more than one group: {sorted(overlap) or group}")
        seen.update(group)
    missing = seen - weights.keys()
    if missing:
        raise KeyError(f"no weight named {sorted(missing)}")
    return {g: truncated_svd([weights[n] for n in g], r, names=g) for g, r in ranks.items()}


def expert_groups(layer_kind: str) -> tuple[Group, ...]:
    """Factorization groups of one action-expert layer (logical names gate/up/down/q/k/v/o).

    'self': joint gate-up, down, joint QKV, O. 'cross': joint gate-up, down, then Q, K, V, O
    each on its own, because Q and K/V read different inputs.
    """
    mlp: tuple[Group, ...] = (("gate", "up"), ("down",))
    if layer_kind == "self":
        return mlp + (("q", "k", "v"), ("o",))
    if layer_kind == "cross":
        return mlp + (("q",), ("k",), ("v",), ("o",))
    raise ValueError(f"layer_kind must be 'self' or 'cross', got {layer_kind!r}")

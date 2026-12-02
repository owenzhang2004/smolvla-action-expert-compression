"""Plain truncated SVD on synthetic matrices at the expert's shapes (checklist: SVD compressor)."""

import pytest

torch = pytest.importorskip("torch")

from aec.compress.storage import MLPDims, lowrank_bytes, matched_rank, mlp_lowrank_bytes  # noqa: E402
from aec.compress.svd import expert_groups, factorize, truncated_svd  # noqa: E402

E, F = 480, 1280
# Shapes (out_features, in_features) as listed in docs/HANDOFF.md; confirmed by the manifest.
SELF = {
    "gate": (F, E), "up": (F, E), "down": (E, F),
    "q": (960, E), "k": (320, E), "v": (320, E), "o": (E, 960),
}  # fmt: skip
CROSS = {**SELF, "k": (320, 320), "v": (320, 320)}


def weights(shapes, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16) for n, s in shapes.items()}


def stacked(ws, group):
    return torch.cat([ws[n].double() for n in group], dim=0)


def test_joint_shapes():
    ws = weights(SELF)
    assert stacked(ws, ("gate", "up")).shape == (2560, 480)
    assert stacked(ws, ("q", "k", "v")).shape == (1600, 480)


@pytest.mark.parametrize("kind", ["self", "cross"])
@pytest.mark.parametrize("rank", [1, 50, 99, 200])
def test_eckart_young_error_and_bytes(kind, rank):
    """Factored in float64, the error is exactly the discarded singular values' energy."""
    ws = weights(SELF if kind == "self" else CROSS)
    for group in expert_groups(kind):
        w = stacked(ws, group)
        r = min(rank, *w.shape)
        f = truncated_svd([ws[n] for n in group], r, names=group, dtype=torch.float64)
        approx = torch.cat(list(f.reconstruct(torch.float64).values()), dim=0)
        sigma = torch.linalg.svdvals(w)
        expected = (sigma[r:] ** 2).sum()
        assert torch.allclose(((w - approx) ** 2).sum(), expected, rtol=1e-8), group
        # Stored in bf16 (the real format): bytes from the storage formula, error close to optimal.
        fb = truncated_svd([ws[n] for n in group], r, names=group)
        assert fb.A.dtype == fb.B.dtype == torch.bfloat16
        assert fb.nbytes == lowrank_bytes(w.shape[0], w.shape[1], r)
        approx_bf = torch.cat(list(fb.reconstruct(torch.float64).values()), dim=0)
        assert ((w - approx_bf) ** 2).sum() <= 1.01 * expected + 1e-3 * (sigma[:r] ** 2).sum()


def test_members_split_back_to_their_shapes():
    ws = weights(SELF)
    f = truncated_svd([ws[n] for n in ("q", "k", "v")], 64, names=("q", "k", "v"))
    parts = f.reconstruct()
    assert {n: tuple(p.shape) for n, p in parts.items()} == {n: SELF[n] for n in ("q", "k", "v")}
    assert f.rank == 64 and f.out_splits == (960, 320, 320)


def test_full_rank_is_exact_and_rank_zero_is_empty():
    ws = weights({"o": (E, 960)})
    full = truncated_svd([ws["o"]], E, dtype=torch.float64).reconstruct(torch.float64)["0"]
    assert torch.allclose(full, ws["o"].double(), atol=1e-12)
    zero = truncated_svd([ws["o"]], 0)
    assert zero.nbytes == 0 and torch.all(zero.reconstruct()["0"] == 0)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_mlp_block_at_matched_rank_matches_storage(bits):
    """Joint gate-up plus down at the byte-matched rank costs what storage.py says."""
    d = MLPDims()
    r = matched_rank(d, bits)
    out = factorize(weights(SELF), {("gate", "up"): r, ("down",): r})
    assert sum(f.nbytes for f in out.values()) == mlp_lowrank_bytes(d, r)


def test_rank_per_group_is_respected():
    ranks = {("gate", "up"): 120, ("down",): 80, ("q",): 30, ("k",): 10, ("v",): 40, ("o",): 70}
    out = factorize(weights(CROSS), ranks)
    assert {g: f.rank for g, f in out.items()} == ranks


def test_cross_attention_refuses_joint_qkv():
    with pytest.raises(ValueError):
        factorize(weights(CROSS), {("q", "k", "v"): 32})  # Q reads 480, K and V read 320


def test_rejects_overlap_unknown_names_and_bad_rank():
    ws = weights(SELF)
    with pytest.raises(ValueError):
        factorize(ws, {("gate", "up"): 8, ("up",): 8})
    with pytest.raises(KeyError):
        factorize(ws, {("nope",): 8})
    with pytest.raises(ValueError):
        truncated_svd([ws["k"]], 321)


def test_input_untouched():
    ws = weights(SELF)
    before = {n: w.clone() for n, w in ws.items()}
    factorize(ws, {g: 16 for g in expert_groups("self")})
    assert all(torch.equal(ws[n], before[n]) for n in ws)

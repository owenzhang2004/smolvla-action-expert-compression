"""Truncated SVD at the expert's shapes: Eckart-Young error, bytes equal storage.py, grouping rules."""

import pytest

torch = pytest.importorskip("torch")

from aec.compress.storage import MLPDims, lowrank_bytes, matched_rank, mlp_lowrank_bytes  # noqa: E402
from aec.compress.svd import expert_groups, factorize, truncated_svd  # noqa: E402

E, F = 480, 1280
SELF = {
    "gate": (F, E), "up": (F, E), "down": (E, F),
    "q": (960, E), "k": (320, E), "v": (320, E), "o": (E, 960),
}  # fmt: skip
CROSS = {**SELF, "k": (320, 320), "v": (320, 320)}


def weights(shapes, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16) for n, s in shapes.items()}


@pytest.mark.parametrize("kind", ["self", "cross"])
@pytest.mark.parametrize("rank", [1, 50, 99, 200])
def test_eckart_young_and_bytes(kind, rank):
    ws = weights(SELF if kind == "self" else CROSS)
    for group in expert_groups(kind):
        mats = {n: ws[n] for n in group}
        w = torch.cat([m.double() for m in mats.values()])
        r = min(rank, *w.shape)
        sigma = torch.linalg.svdvals(w)
        dropped = (sigma[r:] ** 2).sum()

        exact = truncated_svd(mats, r, dtype=torch.float64)
        assert torch.allclose(((w - torch.cat(list(exact.reconstruct().values()))) ** 2).sum(), dropped)

        stored = truncated_svd(mats, r)
        assert stored.nbytes == lowrank_bytes(*w.shape, r)
        err = ((w - torch.cat(list(stored.reconstruct().values()))) ** 2).sum()
        assert err <= 1.01 * dropped + 1e-3 * (sigma[:r] ** 2).sum()  # bf16 factors stay near optimal


def test_joint_members_split_back():
    ws = weights(SELF)
    f = truncated_svd({n: ws[n] for n in "qkv"}, 64)
    assert f.A.shape == (1600, 64) and f.B.shape == (64, 480)
    assert {n: tuple(p.shape) for n, p in f.reconstruct().items()} == {n: SELF[n] for n in "qkv"}


def test_full_rank_exact_and_rank_zero_empty():
    o = weights({"o": (E, 960)})
    full = truncated_svd(o, E, dtype=torch.float64).reconstruct()["o"]
    assert torch.allclose(full, o["o"].double(), atol=1e-12)
    zero = truncated_svd(o, 0)
    assert zero.nbytes == 0 and torch.all(zero.reconstruct()["o"] == 0)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_mlp_block_at_matched_rank(bits):
    d = MLPDims()
    r = matched_rank(d, bits)
    out = factorize(weights(SELF), {("gate", "up"): r, ("down",): r})
    assert sum(f.nbytes for f in out.values()) == mlp_lowrank_bytes(d, r)


def test_rank_per_group():
    ranks = {("gate", "up"): 120, ("down",): 80, ("q",): 30, ("k",): 10, ("v",): 40, ("o",): 70}
    assert {g: f.rank for g, f in factorize(weights(CROSS), ranks).items()} == ranks


def test_rejections():
    ws, cross = weights(SELF), weights(CROSS)
    with pytest.raises(ValueError):
        factorize(cross, {("q", "k", "v"): 32})  # Q reads 480, K and V read 320
    with pytest.raises(ValueError):
        factorize(ws, {("gate", "up"): 8, ("up",): 8})
    with pytest.raises(KeyError):
        factorize(ws, {("nope",): 8})
    with pytest.raises(ValueError):
        truncated_svd({"k": ws["k"]}, 321)


def test_input_untouched():
    ws = weights(SELF)
    before = {n: w.clone() for n, w in ws.items()}
    factorize(ws, {g: 16 for g in expert_groups("self")})
    assert all(torch.equal(ws[n], before[n]) for n in ws)

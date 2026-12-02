"""RTN at the expert's shapes: stored bytes equal storage.py; error within the grid's bound."""

import pytest

torch = pytest.importorskip("torch")

from aec.compress.rtn import code_range, pack_codes, quantize_rtn, unpack_codes  # noqa: E402
from aec.compress.storage import MLPDims, mlp_quant_bytes, quant_bytes  # noqa: E402

E, F = 480, 1280
# (out, in, group). Groups along 960 and 320 are placeholders pending Owen (HANDOFF P1).
SHAPES = {
    "gate": (F, E, 120),
    "down": (E, F, 128),
    "q": (960, E, 120),
    "k_self": (320, E, 120),
    "o": (E, 960, 120),
    "k_cross": (320, 320, 64),
}
BITS = (2, 3, 4, 6, 8)


def weight(out_f, in_f, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(out_f, in_f, generator=g) * 0.02).to(torch.bfloat16)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("name", SHAPES)
def test_bytes_and_error(name, bits):
    out_f, in_f, group = SHAPES[name]
    w = weight(out_f, in_f)
    q = quantize_rtn(w, bits, group)
    assert q.nbytes == quant_bytes(out_f, in_f, bits, group)

    lo, hi = code_range(bits)
    codes = q.codes()
    assert lo <= codes.min() and codes.max() <= hi
    # Rounding gives s/2. The bf16 scale has relative error <= 2^-8, which can push max|w| / s
    # past the top code by up to (2^(b-1) - 1/2) * 2^-8 more.
    step = q.scales.float().repeat_interleave(group, dim=1)
    bound = 0.5 + (2 ** (bits - 1) - 0.5) * 2**-8
    assert torch.all((w.float() - q.dequantize()).abs() <= bound * step)


@pytest.mark.parametrize("bits", BITS)
def test_mlp_block_bytes(bits):
    d = MLPDims()
    mats = [(F, E, d.group_E), (F, E, d.group_E), (E, F, d.group_F)]
    assert sum(quantize_rtn(weight(o, i), bits, g).nbytes for o, i, g in mats) == mlp_quant_bytes(d, bits)


def test_error_falls_with_bits():
    w = weight(F, E)
    errs = [(w.float() - quantize_rtn(w, b, 120).dequantize()).norm() for b in BITS]
    assert all(a > b for a, b in zip(errs, errs[1:], strict=False))


@pytest.mark.parametrize("bits", BITS)
def test_pack_round_trip(bits):
    lo, hi = code_range(bits)
    codes = torch.randint(lo, hi + 1, (37, 11), generator=torch.Generator().manual_seed(1), dtype=torch.int8)
    packed = pack_codes(codes, bits)
    assert packed.numel() == -(-codes.numel() * bits // 8)
    assert torch.equal(unpack_codes(packed, bits, codes.shape), codes)


def test_zero_group_and_input_untouched():
    w = weight(8, 240)
    w[:, :120] = 0
    before = w.clone()
    deq = quantize_rtn(w, 4, 120).dequantize()
    assert torch.equal(w, before)
    assert torch.all(deq[:, :120] == 0)


def test_rejects_group_that_does_not_divide():
    with pytest.raises(ValueError):
        quantize_rtn(weight(F, E), 4, 128)

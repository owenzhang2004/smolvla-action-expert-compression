"""RTN quantization on synthetic matrices at the expert's shapes (checklist: RTN compressor)."""

import pytest

torch = pytest.importorskip("torch")

from aec.compress.rtn import code_range, pack_codes, quantize_rtn, unpack_codes  # noqa: E402
from aec.compress.storage import MLPDims, mlp_quant_bytes, quant_bytes  # noqa: E402

E, F = 480, 1280
# (out_features, in_features, group). Groups along 480 and 1280 are the design's (course-design
# section 3.1). Groups along 960 (O's input) and 320 (cross-attention K/V input) are not decided
# yet; 120 and 64 are placeholders that divide them (proposal in docs/HANDOFF.md).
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
def test_stored_bytes_match_storage_formula(name, bits):
    out_f, in_f, group = SHAPES[name]
    q = quantize_rtn(weight(out_f, in_f), bits, group)
    assert q.nbytes == quant_bytes(out_f, in_f, bits, group)


@pytest.mark.parametrize("bits", BITS)
def test_mlp_block_bytes_match_storage(bits):
    d = MLPDims()
    total = sum(
        quantize_rtn(weight(o, i, seed), bits, g).nbytes
        for seed, (o, i, g) in enumerate([(F, E, d.group_E), (F, E, d.group_E), (E, F, d.group_F)])
    )
    assert total == mlp_quant_bytes(d, bits)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("name", SHAPES)
def test_codes_on_grid_and_error_within_half_step(name, bits):
    out_f, in_f, group = SHAPES[name]
    w = weight(out_f, in_f)
    q = quantize_rtn(w, bits, group)
    lo, hi = code_range(bits)
    codes = q.codes()
    assert codes.shape == (out_f, in_f) and lo <= codes.min() and codes.max() <= hi
    step = q.scales.float().repeat_interleave(group, dim=1)
    err = (w.float() - q.dequantize()).abs()
    # s/2 from rounding. s is rounded to bf16 (8 significant bits, relative error <= 2^-8), so
    # max|w| / s can reach (2^(b-1) - 1/2)(1 + 2^-8) and the clipped top code adds that excess.
    bound = 0.5 + (2 ** (bits - 1) - 0.5) * 2**-8
    assert torch.all(err <= bound * step + 1e-12)
    assert torch.equal(q.dequantize(), codes.float() * step)


def test_error_falls_with_bits():
    w = weight(F, E)
    errs = [(w.float() - quantize_rtn(w, b, 120).dequantize()).norm().item() for b in BITS]
    assert all(a > b for a, b in zip(errs, errs[1:], strict=False))


@pytest.mark.parametrize("bits", BITS)
def test_pack_round_trip(bits):
    lo, hi = code_range(bits)
    g = torch.Generator().manual_seed(1)
    codes = torch.randint(lo, hi + 1, (37, 11), generator=g, dtype=torch.int8)  # n * bits not a multiple of 8
    packed = pack_codes(codes, bits)
    assert packed.dtype == torch.uint8 and packed.numel() == -(-codes.numel() * bits // 8)
    assert torch.equal(unpack_codes(packed, bits, codes.shape), codes)


def test_zero_group_and_input_untouched():
    w = weight(8, 240)
    w[:, :120] = 0
    before = w.clone()
    q = quantize_rtn(w, 4, 120)
    assert torch.equal(w, before)
    assert torch.all(q.dequantize()[:, :120] == 0) and torch.isfinite(q.dequantize()).all()


def test_rejects_group_that_does_not_divide():
    with pytest.raises(ValueError):
        quantize_rtn(weight(F, E), 4, 128)  # 128 does not divide 480

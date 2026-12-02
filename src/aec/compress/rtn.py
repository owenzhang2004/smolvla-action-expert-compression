"""Per-group round-to-nearest (RTN) weight quantization: the open-loop floor.

Design: docs/course-design.md section 3.1 (Compressors); bytes: aec.compress.storage.

A weight matrix W has shape (out_features, in_features). Each row is cut into groups of
`group` consecutive input columns, and each (row, group) gets one bf16 scale s. Every
weight is stored as a signed b-bit integer code q, and read back as w_hat = s * q.

Grid: the symmetric grid GPTQ uses, so RTN and GPTQ arms differ only in how codes are chosen:
    s = 2 * max|w over the group| / (2^b - 1),   q = clamp(round(w / s), -2^(b-1), 2^(b-1) - 1)
The zero point is the fixed constant 2^(b-1) in unsigned form, so no zero points are stored.
The largest positive weight is clipped by half a step, which keeps |w - w_hat| <= s / 2 for
every weight, plus at most (2^(b-1) - 1/2) * 2^-8 * s at the clipped code from rounding s to
bf16 (tests/test_rtn.py).

Storage: codes are bit-packed (`pack_codes`), so `RTNWeight.nbytes` is measured from tensors.
The packed layout here is a plain bitstream, not a kernel's layout; the W4A16 kernel check
(course-design section 7.1) decides that layout and the group size, which do not change the
byte count.
"""

from dataclasses import dataclass

import torch

SCALE_DTYPE = torch.bfloat16


def code_range(bits: int) -> tuple[int, int]:
    """Smallest and largest signed code at `bits` bits."""
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed codes into a uint8 bitstream: ceil(n * bits / 8) bytes.

    Each code is offset to unsigned (q + 2^(b-1)), written least-significant bit first, codes
    in row-major order; the last byte is zero-padded.
    """
    lo, hi = code_range(bits)
    flat = codes.reshape(-1).to(torch.int16)
    if flat.numel() and (flat.min() < lo or flat.max() > hi):
        raise ValueError(f"codes outside [{lo}, {hi}]")
    u = flat - lo
    bitstream = ((u.unsqueeze(-1) >> torch.arange(bits)) & 1).reshape(-1)
    pad = (-bitstream.numel()) % 8
    bitstream = torch.cat([bitstream, bitstream.new_zeros(pad)]).reshape(-1, 8)
    weights = (2 ** torch.arange(8)).to(torch.int16)
    return (bitstream * weights).sum(dim=1).to(torch.uint8)


def unpack_codes(packed: torch.Tensor, bits: int, shape: tuple[int, ...]) -> torch.Tensor:
    """Inverse of `pack_codes`; returns int8 codes of `shape`."""
    lo, _ = code_range(bits)
    n = 1
    for d in shape:
        n *= d
    bitstream = ((packed.to(torch.int16).unsqueeze(-1) >> torch.arange(8)) & 1).reshape(-1)
    bitstream = bitstream[: n * bits].reshape(n, bits)
    u = (bitstream * (2 ** torch.arange(bits)).to(torch.int16)).sum(dim=1)
    return (u + lo).to(torch.int8).reshape(shape)


@dataclass(frozen=True)
class RTNWeight:
    """A quantized matrix: packed codes plus one bf16 scale per (row, group)."""

    packed: torch.Tensor  # uint8, ceil(out * in * bits / 8)
    scales: torch.Tensor  # bf16, (out, in // group)
    bits: int
    group: int
    shape: tuple[int, int]  # (out_features, in_features)

    @property
    def nbytes(self) -> int:
        """Stored bytes: packed codes plus scales, measured from the tensors."""
        return sum(t.numel() * t.element_size() for t in (self.packed, self.scales))

    def codes(self) -> torch.Tensor:
        return unpack_codes(self.packed, self.bits, self.shape)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        out_f, in_f = self.shape
        q = self.codes().to(torch.float32).reshape(out_f, in_f // self.group, self.group)
        w = q * self.scales.to(torch.float32).unsqueeze(-1)
        return w.reshape(out_f, in_f).to(dtype)


def quantize_rtn(w: torch.Tensor, bits: int, group: int) -> RTNWeight:
    """Quantize a 2-D weight (out_features, in_features) with per-(row, group) bf16 scales.

    Raises ValueError if `group` does not divide in_features (same rule as storage.quant_bytes).
    The input tensor is not modified.
    """
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
    out_f, in_f = w.shape
    if group < 1 or in_f % group != 0:
        raise ValueError(f"group {group} does not divide in_features {in_f}")
    lo, hi = code_range(bits)

    wg = w.detach().to(torch.float32).reshape(out_f, in_f // group, group)
    amax = wg.abs().amax(dim=-1)
    scale = (2 * amax / (2**bits - 1)).to(SCALE_DTYPE)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # all-zero group: any scale, codes 0
    q = torch.clamp(torch.round(wg / scale.to(torch.float32).unsqueeze(-1)), lo, hi)
    codes = q.to(torch.int8).reshape(out_f, in_f)
    return RTNWeight(pack_codes(codes, bits), scale, bits, group, (out_f, in_f))

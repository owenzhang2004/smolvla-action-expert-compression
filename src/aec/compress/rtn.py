"""Per-group round-to-nearest (RTN) weight quantization.

W (out x in) is cut into groups of `group` consecutive input columns per row. Each group gets one
bf16 scale s, and each weight one signed b-bit code q, read back as s * q. The grid is GPTQ's
symmetric one, with a fixed zero point and no stored zeros:

    s = 2 * max|w| / (2^b - 1),    q = clamp(round(w / s), -2^(b-1), 2^(b-1) - 1)

Codes are bit-packed, so `RTNWeight.nbytes` is measured from tensors and equals
`storage.quant_bytes`. The packed layout is a plain bitstream, not a kernel's layout.
"""

import math
from dataclasses import dataclass

import torch


def code_range(bits: int) -> tuple[int, int]:
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Signed codes -> uint8 bitstream of ceil(n * bits / 8) bytes, LSB first, zero-padded."""
    lo, hi = code_range(bits)
    u = codes.reshape(-1).to(torch.int16) - lo
    if u.numel() and (u.min() < 0 or u.max() > hi - lo):
        raise ValueError(f"codes outside [{lo}, {hi}]")
    bitstream = ((u.unsqueeze(-1) >> torch.arange(bits)) & 1).reshape(-1)
    bitstream = torch.cat([bitstream, bitstream.new_zeros(-bitstream.numel() % 8)]).reshape(-1, 8)
    return (bitstream << torch.arange(8)).sum(dim=1).to(torch.uint8)


def unpack_codes(packed: torch.Tensor, bits: int, shape: tuple[int, ...]) -> torch.Tensor:
    """Inverse of `pack_codes`: int8 codes of `shape`."""
    lo, _ = code_range(bits)
    n = math.prod(shape)
    bitstream = ((packed.to(torch.int16).unsqueeze(-1) >> torch.arange(8)) & 1).reshape(-1)
    u = (bitstream[: n * bits].reshape(n, bits) << torch.arange(bits)).sum(dim=1)
    return (u + lo).to(torch.int8).reshape(shape)


@dataclass(frozen=True)
class RTNWeight:
    packed: torch.Tensor  # uint8 bitstream of codes
    scales: torch.Tensor  # bf16, (out, in // group)
    bits: int
    group: int
    shape: tuple[int, int]  # (out_features, in_features)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.packed, self.scales))

    def codes(self) -> torch.Tensor:
        return unpack_codes(self.packed, self.bits, self.shape)

    def dequantize(self) -> torch.Tensor:
        """float32 (out, in)."""
        step = self.scales.float().repeat_interleave(self.group, dim=1)
        return self.codes().float() * step


def quantize_rtn(w: torch.Tensor, bits: int, group: int) -> RTNWeight:
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
    out_f, in_f = w.shape
    if group < 1 or in_f % group != 0:
        raise ValueError(f"group {group} does not divide in_features {in_f}")
    lo, hi = code_range(bits)
    wg = w.detach().float().reshape(out_f, in_f // group, group)
    scale = (2 * wg.abs().amax(dim=-1) / (2**bits - 1)).to(torch.bfloat16)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # all-zero group: codes are 0
    q = torch.clamp(torch.round(wg / scale.float().unsqueeze(-1)), lo, hi).to(torch.int8)
    return RTNWeight(pack_codes(q.reshape(out_f, in_f), bits), scale, bits, group, (out_f, in_f))

"""Put compressed expert MLP weights into a loaded SmolVLA policy.

Each expert layer's MLP block (gate, up: F x E; down: E x F) is compressed at a byte point of
`python -m aec.compress.storage`, and every weight is overwritten in place with its reconstruction:
  rtn  `bits`-bit round-to-nearest, groups of 120 along E and 128 along F
  gptq the same grid and bytes as rtn, rounded with the inputs' second moments (needs `moments`,
       the file written by scripts/capture_activations.py)
  svd  truncated SVD at the rank matched to `bits` (gate + up jointly, down alone), bf16 factors
  wsvd the same rank, factor shapes and bytes as svd, but the best rank-r fit to the layer's output
       on the captured inputs (compress/whiten.py; needs `moments`)
The model then runs on LeRobot's unchanged eager path, so every arm shares one inference path
(CLAUDE.md rules 5 and 6). The bytes counted are those of the compressed form (codes and scales, or
factors) and must equal storage.py's.

Limit: the reconstruction is rounded to the layer's dtype (bf16), a relative change of about 2^-9 per
weight. A kernel that reads the codes or the factors directly would differ from it in the last bits.

Arms are named "r0" (no compression), "rtn<bits>", "gptq<bits>", "svd-w<bits>" and "wsvd-w<bits>".
"""

import re

import torch

from aec.compress.gptq import quantize_gptq
from aec.compress.rtn import quantize_rtn
from aec.compress.storage import MLPDims, matched_rank, mlp_lowrank_bytes, mlp_quant_bytes
from aec.compress.svd import factorize
from aec.compress.whiten import whitened_svd

MLP = ("gate", "up", "down")
ARM = re.compile(r"r0|(rtn|gptq)(\d+)|(svd|wsvd)-w(\d+)")
NEEDS_MOMENTS = ("gptq", "wsvd")


def parse_arm(name: str) -> tuple[str, int | None]:
    """'r0' -> ('none', None); 'rtn4' -> ('rtn', 4); 'svd-w4' -> ('svd', 4); 'wsvd-w4' -> ('wsvd', 4)."""
    m = ARM.fullmatch(name)
    if m is None:
        raise ValueError(
            f"unknown arm {name!r}: expected r0, rtn<bits>, gptq<bits>, svd-w<bits> or wsvd-w<bits>"
        )
    if name == "r0":
        return "none", None
    return (m[1], int(m[2])) if m[1] else (m[3], int(m[4]))


def expert_mlps(policy) -> dict[int, dict[str, torch.nn.Linear]]:
    """{layer: {gate, up, down: the Linear module}} of the loaded policy's action expert."""
    layers = policy.model.vlm_with_expert.lm_expert.layers
    return {
        i: {"gate": lay.mlp.gate_proj, "up": lay.mlp.up_proj, "down": lay.mlp.down_proj}
        for i, lay in enumerate(layers)
    }


def compress_block(
    ws: dict[str, torch.Tensor],
    method: str,
    bits: int,
    d: MLPDims = MLPDims(),
    moments: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    """(reconstructed gate, up, down; stored bytes) for one MLP block.

    `moments` (gptq and wsvd) holds this block's X^T X: "gate_up" (E x E) and "down" (F x F).
    """
    shapes = {"gate": (d.F, d.E), "up": (d.F, d.E), "down": (d.E, d.F)}
    if method in NEEDS_MOMENTS and moments is None:
        raise ValueError(f"{method} needs the captured moments")
    if {n: tuple(ws[n].shape) for n in MLP} != shapes:
        raise ValueError(f"MLP shapes {[tuple(ws[n].shape) for n in MLP]} are not E={d.E}, F={d.F}")
    if method in ("rtn", "gptq"):
        groups = {"gate": d.group_E, "up": d.group_E, "down": d.group_F}
        if method == "rtn":
            q = {n: quantize_rtn(ws[n], bits, groups[n]) for n in MLP}
        else:
            h = {"gate": moments["gate_up"], "up": moments["gate_up"], "down": moments["down"]}
            q = {n: quantize_gptq(ws[n], h[n], bits, groups[n]) for n in MLP}
        approx, nbytes, expected = (
            {n: x.dequantize() for n, x in q.items()},
            sum(x.nbytes for x in q.values()),
            mlp_quant_bytes(d, bits),
        )
    elif method in ("svd", "wsvd"):
        rank = matched_rank(d, bits)
        if method == "svd":
            f = factorize(ws, {("gate", "up"): rank, ("down",): rank})
        else:
            f = {
                ("gate", "up"): whitened_svd({n: ws[n] for n in ("gate", "up")}, moments["gate_up"], rank),
                ("down",): whitened_svd({"down": ws["down"]}, moments["down"], rank),
            }
        approx = {n: w for x in f.values() for n, w in x.reconstruct().items()}
        nbytes, expected = sum(x.nbytes for x in f.values()), mlp_lowrank_bytes(d, rank)
    else:
        raise ValueError(f"method must be 'rtn', 'gptq', 'svd' or 'wsvd', got {method!r}")
    if nbytes != expected:
        raise AssertionError(f"{method} at {bits} bits stores {nbytes} B, storage.py says {expected} B")
    return approx, nbytes


@torch.no_grad()
def compress_expert(policy, arm: str, d: MLPDims = MLPDims(), moments: dict | None = None) -> dict:
    """Compress every expert MLP block in place for `arm`; returns what was done, for the run record.

    `moments` (gptq and wsvd): {"gate_up": [one matrix per layer], "down": [...]}, as captured.
    """
    method, bits = parse_arm(arm)
    mlps = expert_mlps(policy)
    report = {"arm": arm, "method": method, "bits": bits, "layers": len(mlps), "bytes_per_block": None}
    if method == "none":
        return report
    num = den = 0.0
    if method in NEEDS_MOMENTS and (moments is None or len(moments["gate_up"]) != len(mlps)):
        raise ValueError(f"{method} needs captured moments for every expert layer")
    for i, block in mlps.items():
        ws = {n: lin.weight.detach().cpu() for n, lin in block.items()}
        block_moments = {k: moments[k][i] for k in ("gate_up", "down")} if method in NEEDS_MOMENTS else None
        approx, nbytes = compress_block(ws, method, bits, d, block_moments)
        for n, lin in block.items():
            new = approx[n].to(dtype=lin.weight.dtype)
            num += float(((ws[n].double() - new.double()) ** 2).sum())
            den += float((ws[n].double() ** 2).sum())
            lin.weight.copy_(new.to(lin.weight.device))
        report["bytes_per_block"] = nbytes
    report["rank"] = matched_rank(d, bits) if method in ("svd", "wsvd") else None
    report["relative_weight_error"] = (num / den) ** 0.5  # all blocks together, as applied (bf16)
    return report

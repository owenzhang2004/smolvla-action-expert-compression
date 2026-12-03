"""Relative weight error of RTN and plain SVD on the real expert MLPs, open loop (weights only).

For each of the 32 expert layers, the MLP block (gate, up: F x E; down: E x F) is compressed at the
byte points of `python -m aec.compress.storage`:
  RTN       at 2 / 3 / 4 / 6 / 8 bits, groups of 120 along E (gate, up) and 128 along F (down)
  plain SVD at the matched ranks, gate + up factored jointly (2F x E) and down alone, bf16 factors
and the error is
  e = ||W - W_hat||_F / ||W||_F,
summed over the block's three matrices ("block") and per matrix. "svd_exact" is the Eckart-Young
floor at the same rank in float64, sqrt(sum of dropped sigma^2 / sum sigma^2), so the gap between
"svd" and "svd_exact" is the cost of storing the factors in bf16.

Weight error says whether a compressor works and how error falls with bytes. It does not predict
closed-loop success (course-design.md section 8; ledger C25).

The checkpoint is downloaded to the Hugging Face cache at the pinned revision (about 1.2 GB; never
into the repository). Its header must match the committed manifest.

    python analysis/expert_weight_error.py   # writes analysis/outputs/expert_weight_error.{json,txt}
"""

import hashlib
import json
import platform
import struct
from pathlib import Path

import torch

from aec.compress.rtn import quantize_rtn
from aec.compress.storage import MLPDims, byte_points
from aec.compress.svd import factorize
from aec.manifest import (
    REPO,
    REVISION,
    build_manifest,
    expert_layers,
    layer_kind,
    load_manifest,
    parse_header,
)

MLP = ("gate", "up", "down")
OUT_DIR = Path(__file__).resolve().parent / "outputs"
JSON_PATH = OUT_DIR / "expert_weight_error.json"
TXT_PATH = OUT_DIR / "expert_weight_error.txt"


def relative_error(ws: dict[str, torch.Tensor], approx: dict[str, torch.Tensor]) -> float:
    """||W - W_hat||_F / ||W||_F over all matrices in `ws` together, in float64."""
    num = sum(((ws[n].double() - approx[n].double()) ** 2).sum() for n in ws)
    den = sum((ws[n].double() ** 2).sum() for n in ws)
    return float((num / den).sqrt())


def _errors(ws, approx) -> dict[str, float]:
    return {"block": relative_error(ws, approx), **{n: relative_error({n: ws[n]}, approx) for n in MLP}}


def svd_floor(ws: dict[str, torch.Tensor], rank: int) -> float:
    """Eckart-Young error of the block at `rank` (gate+up jointly, down alone), float64, no rounding."""
    dropped, total = 0.0, 0.0
    for group in (("gate", "up"), ("down",)):
        s2 = torch.linalg.svdvals(torch.cat([ws[n].double() for n in group])) ** 2
        dropped += float(s2[rank:].sum())
        total += float(s2.sum())
    return (dropped / total) ** 0.5


def mlp_errors(ws: dict[str, torch.Tensor], d: MLPDims = MLPDims()) -> dict:
    """RTN and SVD errors of one MLP block at every byte point; stored bytes must equal storage.py's."""
    groups = {"gate": d.group_E, "up": d.group_E, "down": d.group_F}
    out = {"rtn": {}, "svd": {}, "svd_exact": {}}
    for row in byte_points(d):
        bits, rank = row["bits"], row["matched_rank"]

        q = {n: quantize_rtn(ws[n], bits, groups[n]) for n in MLP}
        if sum(x.nbytes for x in q.values()) != row["quant_bytes"]:
            raise AssertionError(f"RTN {bits}-bit bytes differ from storage.py")
        out["rtn"][str(bits)] = _errors(ws, {n: x.dequantize() for n, x in q.items()})

        f = factorize(ws, {("gate", "up"): rank, ("down",): rank})
        if sum(x.nbytes for x in f.values()) != row["lowrank_bytes"]:
            raise AssertionError(f"SVD rank {rank} bytes differ from storage.py")
        out["svd"][str(bits)] = {
            "rank": rank,
            **_errors(ws, {n: w for x in f.values() for n, w in x.reconstruct().items()}),
        }
        out["svd_exact"][str(bits)] = svd_floor(ws, rank)
    return out


def download() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, "model.safetensors", revision=REVISION))


def read_header(path: Path) -> bytes:
    with path.open("rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        return fh.read(n)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def load_layers(path: Path, indices=None) -> dict[int, tuple[str, dict[str, torch.Tensor]]]:
    """{layer: (kind, {gate, up, down: bf16 tensor})}; the file's header must match the committed manifest."""
    from safetensors import safe_open

    raw = read_header(path)
    if build_manifest(raw)["header_sha256"] != load_manifest()["header_sha256"]:
        raise RuntimeError(f"{path} is not the file the manifest describes")
    layers = expert_layers(parse_header(raw))
    out = {}
    with safe_open(str(path), framework="pt") as f:
        for i in sorted(layers) if indices is None else indices:
            out[i] = (layer_kind(layers[i]), {n: f.get_tensor(layers[i][n].name) for n in MLP})
    return out


def run(path: Path) -> dict:
    layers = load_layers(path)
    return {
        "source": {
            "repo": REPO,
            "revision": REVISION,
            "file": "model.safetensors",
            "sha256": file_sha256(path),
        },
        "header_sha256": load_manifest()["header_sha256"],
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
        "dims": {
            "E": MLPDims().E,
            "F": MLPDims().F,
            "group_E": MLPDims().group_E,
            "group_F": MLPDims().group_F,
        },
        "byte_points": byte_points(),
        "layers": {str(i): {"kind": kind, **mlp_errors(ws)} for i, (kind, ws) in layers.items()},
        "gaussian_control": mlp_errors(gaussian_mlp()),
    }


def gaussian_mlp(d: MLPDims = MLPDims(), seed: int = 0) -> dict[str, torch.Tensor]:
    """Control: i.i.d. Gaussian bf16 matrices of the MLP's shapes (relative error is scale-free)."""
    g = torch.Generator().manual_seed(seed)
    shapes = {"gate": (d.F, d.E), "up": (d.F, d.E), "down": (d.E, d.F)}
    return {n: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16) for n, s in shapes.items()}


def format_table(result: dict) -> str:
    """The committed text table, generated from the JSON alone."""
    points = result["byte_points"]
    layers = result["layers"]
    head = "layer kind  " + " ".join(f"RTN{p['bits']:>2}" for p in points)
    head += "  " + " ".join(f"SVDr{p['matched_rank']:<3}" for p in points)
    lines = [
        f"{result['source']['repo']} @ {result['source']['revision'][:8]}, model.safetensors sha256 "
        f"{result['source']['sha256'][:16]}..., torch {result['environment']['torch']}",
        "Relative Frobenius error ||W - W_hat||_F / ||W||_F of each layer's MLP block (gate, up, down).",
        "Columns pair by stored bytes: RTN b-bit and SVD at the rank whose bf16 factors fit the same bytes.",
        "",
        head,
    ]

    def row(label, rtn, svd):
        return f"{label} " + " ".join(f"{x:5.3f}" for x in rtn) + "  " + " ".join(f"{x:7.3f}" for x in svd)

    bits = [str(p["bits"]) for p in points]
    for i, lay in layers.items():
        rtn = [lay["rtn"][b]["block"] for b in bits]
        svd = [lay["svd"][b]["block"] for b in bits]
        lines.append(row(f"{int(i):>5} {lay['kind']:<5}", rtn, svd))
    for name, agg in (("mean", lambda xs: sum(xs) / len(xs)), ("min", min), ("max", max)):
        rtn = [agg([lay["rtn"][b]["block"] for lay in layers.values()]) for b in bits]
        svd = [agg([lay["svd"][b]["block"] for lay in layers.values()]) for b in bits]
        lines.append(row(f"{name:>11}", rtn, svd))
    ctrl = result["gaussian_control"]
    lines.append(
        row("   gaussian", [ctrl["rtn"][b]["block"] for b in bits], [ctrl["svd"][b]["block"] for b in bits])
    )
    floor = [max(lay["svd_exact"][b] for lay in layers.values()) for b in bits]
    gap = [max(lay["svd"][b]["block"] - lay["svd_exact"][b] for lay in layers.values()) for b in bits]
    lines += [
        "",
        "SVD floor (float64 Eckart-Young, max over layers): " + " ".join(f"{x:.3f}" for x in floor),
        "bf16 factor cost (max over layers of svd - floor): " + " ".join(f"{x:.4f}" for x in gap),
        "gaussian: control, i.i.d. Gaussian matrices of the same shapes (seed 0), same compressors.",
        "Per-matrix errors (gate, up, down) are in expert_weight_error.json.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = run(download())
    OUT_DIR.mkdir(exist_ok=True)
    JSON_PATH.write_text(json.dumps(result, indent=1) + "\n")
    TXT_PATH.write_text(format_table(result))
    print(TXT_PATH.read_text())

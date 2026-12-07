"""Checkpoint manifest, header-only part: tensor names, shapes and dtypes from model.safetensors.

A .safetensors file starts with an 8-byte little-endian length N, then N bytes of JSON mapping each
tensor name to {dtype, shape, data_offsets}. Two HTTP range requests read it without downloading
the weights. `diff_loaded` compares a loaded model's state_dict with that header; scripts/run_eval.py
calls it before every run.

    python -m aec.manifest    # writes analysis/outputs/manifest_header.json
"""

import hashlib
import json
import math
import re
import struct
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO = "HuggingFaceVLA/smolvla_libero"
REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"  # env/pins.md
# LeRobot builds the VLM, its processor and its tokenizer from this repo's main branch
# (smolvlm_with_expert.py:90-101, processor_smolvla.py:70 at the pin); run_eval.py checks what it got.
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Instruct"
BACKBONE_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"  # env/pins.md
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors"
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "analysis" / "outputs" / "manifest_header.json"

# vlm_with_expert.lm_expert.layers.{layer_index}.{mlp, self_attn}.{gate,up,down,q,k,v,o}_proj.weight
EXPERT_LAYER = re.compile(r"model\.vlm_with_expert\.lm_expert\.layers\.(\d+)\.\w+\.(\w+)_proj\.weight")
# Outside lm_expert but on the action path.
TIMESTEP_PATH = ("model.action_time_mlp_in.", "model.action_time_mlp_out.")
ACTION_IO = ("model.action_in_proj.", "model.action_out_proj.", "model.state_proj.")


@dataclass(frozen=True)
class TensorRecord:
    name: str
    dtype: str  # safetensors dtype, e.g. BF16, F32
    shape: tuple[int, ...]
    nbytes: int  # bytes as stored in the file

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def _range(start: int, end: int) -> bytes:
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) != end - start + 1:
        raise OSError(f"asked for {end - start + 1} bytes, got {len(data)}")
    return data


def fetch_header() -> bytes:
    (n,) = struct.unpack("<Q", _range(0, 7))
    return _range(8, 8 + n - 1)


def parse_header(raw: bytes) -> list[TensorRecord]:
    """Records sorted by name; the optional __metadata__ entry is dropped."""
    header = json.loads(raw)
    header.pop("__metadata__", None)
    records = [
        TensorRecord(name, v["dtype"], tuple(v["shape"]), v["data_offsets"][1] - v["data_offsets"][0])
        for name, v in header.items()
    ]
    return sorted(records, key=lambda r: r.name)


def expert_layers(records: list[TensorRecord]) -> dict[int, dict[str, TensorRecord]]:
    """{layer index: {gate, up, down, q, k, v, o: record}}."""
    layers: dict[int, dict[str, TensorRecord]] = {}
    for r in records:
        if m := EXPERT_LAYER.fullmatch(r.name):
            layers.setdefault(int(m[1]), {})[m[2]] = r
    return layers


def layer_kind(layer: dict[str, TensorRecord]) -> str:
    """'self' if K reads the same input as Q, else 'cross' (K and V read the VLM cache)."""
    return "self" if layer["k"].shape[1] == layer["q"].shape[1] else "cross"


def _totals(records: list[TensorRecord]) -> dict:
    return {
        "params": sum(r.numel for r in records),
        "bytes": sum(r.nbytes for r in records),
        "dtypes": dict(sorted(Counter(r.dtype for r in records).items())),
    }


def summarize(records: list[TensorRecord]) -> dict:
    layers = expert_layers(records)

    def matrices(roles: tuple[str, ...], kind: str | None = None) -> list[TensorRecord]:
        return [lay[role] for lay in layers.values() if kind in (None, layer_kind(lay)) for role in roles]

    attention = ("q", "k", "v", "o")
    return {
        "total": _totals(records),
        "n_tensors": len(records),
        "expert": _totals([r for r in records if ".lm_expert." in r.name]),
        "expert_mlp": _totals(matrices(("gate", "up", "down"))),
        "expert_attention_self": _totals(matrices(attention, "self")),
        "expert_attention_cross": _totals(matrices(attention, "cross")),
        "timestep_path": _totals([r for r in records if r.name.startswith(TIMESTEP_PATH)]),
        "action_io": _totals([r for r in records if r.name.startswith(ACTION_IO)]),
        "layer_kinds": [layer_kind(layers[i]) for i in sorted(layers)],
    }


def build_manifest(raw: bytes) -> dict:
    records = parse_header(raw)
    return {
        "source": {"repo": REPO, "revision": REVISION, "file": "model.safetensors"},
        "header_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summarize(records),
        "tensors": [[r.name, r.dtype, list(r.shape), r.nbytes] for r in records],
    }


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    return json.loads(path.read_text())


def records_from_manifest(manifest: dict) -> list[TensorRecord]:
    return [TensorRecord(n, d, tuple(s), b) for n, d, s, b in manifest["tensors"]]


TORCH_DTYPE = {"BF16": "torch.bfloat16", "F32": "torch.float32"}


def diff_loaded(state: dict, manifest: dict | None = None) -> list[str]:
    """Differences between a loaded model's state_dict and the header manifest; empty if they agree.

    Compares names, shapes and dtypes (not values): the facts the byte points rest on.
    """
    records = {r.name: r for r in records_from_manifest(manifest or load_manifest())}
    diffs = [f"only in the file: {n}" for n in sorted(records.keys() - state.keys())]
    diffs += [f"only in the loaded model: {n}" for n in sorted(state.keys() - records.keys())]
    for name in sorted(records.keys() & state.keys()):
        r, t = records[name], state[name]
        if tuple(t.shape) != r.shape or str(t.dtype) != TORCH_DTYPE.get(r.dtype, r.dtype):
            diffs.append(f"{name}: file {r.dtype} {r.shape}, loaded {t.dtype} {tuple(t.shape)}")
    return diffs


def write_manifest(manifest: dict, path: Path = MANIFEST_PATH) -> None:
    """Indented JSON with one tensor per line."""
    head = json.dumps({k: v for k, v in manifest.items() if k != "tensors"}, indent=2)
    tensors = ",\n".join(f"    {json.dumps(t)}" for t in manifest["tensors"])
    text = f'{head[:-2]},\n  "tensors": [\n{tensors}\n  ]\n}}\n'
    assert json.loads(text) == manifest
    path.write_text(text)


if __name__ == "__main__":
    raw = fetch_header()
    manifest = build_manifest(raw)
    write_manifest(manifest)
    print(f"{URL}\nheader {len(raw):,} B, sha256 {manifest['header_sha256']}")
    print(json.dumps(manifest["summary"], indent=2))

"""Checkpoint manifest, header-only part: tensor names, shapes and dtypes from model.safetensors.

Design: docs/HANDOFF.md, "Checkpoint manifest"; ledger A17.

A .safetensors file starts with an 8-byte little-endian integer N, then N bytes of JSON mapping
each tensor name to {dtype, shape, data_offsets}; the raw tensor bytes follow. Reading the first
8 + N bytes (two HTTP range requests) gives every name, shape and dtype without downloading the
weights. The loaded-model part (named_parameters on HPC) is a separate, later task.

    python -m aec.manifest          # fetch the header at the pinned revision, write the manifest
"""

import hashlib
import json
import re
import struct
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO = "HuggingFaceVLA/smolvla_libero"
REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"  # env/pins.md
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "analysis" / "outputs" / "manifest_header.json"

EXPERT_PREFIX = "model.vlm_with_expert.lm_expert."
# Outside lm_expert but on the action path: the timestep path (action_time_mlp_in/out fuses the
# sinusoidal time embedding with the noisy action) and the action / state projections.
TIMESTEP_PATH = ("model.action_time_mlp_in.", "model.action_time_mlp_out.")
ACTION_IO = ("model.action_in_proj.", "model.action_out_proj.", "model.state_proj.")

MATRIX_ROLE = {
    "mlp.gate_proj.weight": "gate",
    "mlp.up_proj.weight": "up",
    "mlp.down_proj.weight": "down",
    "self_attn.q_proj.weight": "q",
    "self_attn.k_proj.weight": "k",
    "self_attn.v_proj.weight": "v",
    "self_attn.o_proj.weight": "o",
}


@dataclass(frozen=True)
class TensorRecord:
    name: str
    dtype: str  # safetensors dtype string, e.g. BF16, F32
    shape: tuple[int, ...]
    nbytes: int  # from data_offsets: bytes as stored in the file

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


def header_url(repo: str = REPO, revision: str = REVISION) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors"


def _range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) != end - start + 1:
        raise OSError(f"asked for {end - start + 1} bytes of {url}, got {len(data)} (no range support?)")
    return data


def fetch_header(url: str) -> bytes:
    """The raw JSON header of a remote .safetensors file, by two range requests."""
    (n,) = struct.unpack("<Q", _range(url, 0, 7))
    return _range(url, 8, 8 + n - 1)


def read_header(path: Path) -> bytes:
    """The raw JSON header of a local .safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n)


def parse_header(raw: bytes) -> list[TensorRecord]:
    """Tensor records sorted by name; the optional __metadata__ entry is dropped."""
    h = json.loads(raw)
    h.pop("__metadata__", None)
    records = []
    for name, v in h.items():
        start, end = v["data_offsets"]
        records.append(TensorRecord(name, v["dtype"], tuple(v["shape"]), end - start))
    return sorted(records, key=lambda r: r.name)


def expert_layers(records: list[TensorRecord]) -> dict[int, dict]:
    """Per expert layer: its kind and its linear weights by role (gate/up/down/q/k/v/o).

    kind is 'self' when K reads the expert's hidden size (K's in_features == Q's in_features)
    and 'cross' otherwise (K and V read the VLM's cached keys and values).
    """
    layers: dict[int, dict] = {}
    for r in records:
        m = re.fullmatch(re.escape(EXPERT_PREFIX) + r"layers\.(\d+)\.(.+)", r.name)
        if not m:
            continue
        layer = layers.setdefault(int(m[1]), {"matrices": {}, "other": []})
        role = MATRIX_ROLE.get(m[2])
        if role:
            layer["matrices"][role] = r
        else:
            layer["other"].append(r)
    for layer in layers.values():
        mats = layer["matrices"]
        layer["kind"] = "self" if mats["k"].shape[1] == mats["q"].shape[1] else "cross"
    return layers


def _group_totals(records: list[TensorRecord]) -> dict:
    return {
        "params": sum(r.numel for r in records),
        "bytes": sum(r.nbytes for r in records),
        "dtypes": dict(sorted(Counter(r.dtype for r in records).items())),
    }


def summarize(records: list[TensorRecord]) -> dict:
    """Totals for the whole checkpoint and per group of the action path."""
    layers = expert_layers(records)
    expert = [r for r in records if r.name.startswith(EXPERT_PREFIX)]
    per_layer = []
    for i in sorted(layers):
        mats = layers[i]["matrices"]
        per_layer.append(
            {
                "layer": i,
                "kind": layers[i]["kind"],
                "mlp": _group_totals([mats[k] for k in ("gate", "up", "down")]),
                "attention": _group_totals([mats[k] for k in ("q", "k", "v", "o")]),
                "shapes": {k: list(mats[k].shape) for k in MATRIX_ROLE.values()},
                "dtypes": {k: mats[k].dtype for k in MATRIX_ROLE.values()},
            }
        )
    return {
        "total": _group_totals(records),
        "n_tensors": len(records),
        "expert": _group_totals(expert),
        "timestep_path": _group_totals([r for r in records if r.name.startswith(TIMESTEP_PATH)]),
        "action_io": _group_totals([r for r in records if r.name.startswith(ACTION_IO)]),
        "expert_layers": per_layer,
    }


def build_manifest(raw: bytes, repo: str = REPO, revision: str = REVISION) -> dict:
    records = parse_header(raw)
    return {
        "source": {"repo": repo, "revision": revision, "file": "model.safetensors"},
        "header_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summarize(records),
        "tensors": [[r.name, r.dtype, list(r.shape), r.nbytes] for r in records],
    }


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    return json.loads(path.read_text())


def records_from_manifest(manifest: dict) -> list[TensorRecord]:
    return [TensorRecord(n, d, tuple(s), b) for n, d, s, b in manifest["tensors"]]


def write_manifest(manifest: dict, path: Path = MANIFEST_PATH) -> None:
    """JSON with one tensor per line, so diffs stay readable."""
    head = {k: v for k, v in manifest.items() if k != "tensors"}
    lines = ",\n".join("    " + json.dumps(t) for t in manifest["tensors"])
    text = json.dumps(head, indent=2)[:-2] + ',\n  "tensors": [\n' + lines + "\n  ]\n}\n"
    json.loads(text)  # must stay valid JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


if __name__ == "__main__":
    url = header_url()
    raw = fetch_header(url)
    manifest = build_manifest(raw)
    write_manifest(manifest)
    s = manifest["summary"]
    print(f"{url}\nheader {len(raw):,} B, sha256 {manifest['header_sha256']}")
    for name in ("total", "expert"):
        g = s[name]
        print(f"{name}: {g['params']:,} params, {g['bytes']:,} B, {g['dtypes']}")
    print(f"{s['n_tensors']} tensors")
    print(f"timestep path {s['timestep_path']}\naction io {s['action_io']}")
    kinds = Counter(layer["kind"] for layer in s["expert_layers"])
    print(f"{len(s['expert_layers'])} expert layers: {dict(kinds)}")
    print(f"wrote {MANIFEST_PATH}")

"""Header-only checkpoint manifest (checklist: manifest, header part; ledger A17).

The committed manifest (analysis/outputs/manifest_header.json, written by `python -m aec.manifest`)
must show the shapes the design assumes. The network test re-reads the header at the pinned
revision and checks it is byte-identical to what the committed manifest was built from.
"""

import json
import struct

import pytest

from aec.compress.storage import MLPDims
from aec.manifest import (
    REVISION,
    build_manifest,
    expert_layers,
    fetch_header,
    header_url,
    load_manifest,
    parse_header,
    read_header,
    records_from_manifest,
    summarize,
)

E, F, N_LAYERS, TOTAL_PARAMS = 480, 1280, 32, 604_934_176


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


def test_parse_synthetic_file(tmp_path):
    header = {
        "__metadata__": {"format": "pt"},
        "b": {"dtype": "F32", "shape": [3, 2], "data_offsets": [4, 28]},
        "a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
    }
    raw = json.dumps(header).encode()
    path = tmp_path / "x.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(28))
    records = parse_header(read_header(path))
    assert [(r.name, r.dtype, r.shape, r.nbytes, r.numel) for r in records] == [
        ("a", "BF16", (2,), 4, 2),
        ("b", "F32", (3, 2), 24, 6),
    ]


def test_manifest_is_for_the_pinned_revision(manifest):
    assert manifest["source"]["revision"] == REVISION


def test_total_parameters(manifest):
    assert manifest["summary"]["total"]["params"] == TOTAL_PARAMS
    assert sum(r.numel for r in records_from_manifest(manifest)) == TOTAL_PARAMS


def test_expert_shapes_match_design(manifest):
    layers = expert_layers(records_from_manifest(manifest))
    assert sorted(layers) == list(range(N_LAYERS))
    d = MLPDims()
    assert (d.E, d.F) == (E, F)  # the dims storage.py's byte points use
    for i, layer in layers.items():
        shapes = {k: r.shape for k, r in layer["matrices"].items()}
        kv_in = E if i % 2 == 0 else 320
        assert layer["kind"] == ("self" if i % 2 == 0 else "cross"), i
        assert shapes == {
            "gate": (F, E), "up": (F, E), "down": (E, F),
            "q": (960, E), "k": (320, kv_in), "v": (320, kv_in), "o": (E, 960),
        }, i  # fmt: skip


def test_stored_dtypes(manifest):
    """MLP, Q and O are bf16 in every layer, as storage.py assumes; cross-attention K/V are F32."""
    for layer in expert_layers(records_from_manifest(manifest)).values():
        dt = {k: r.dtype for k, r in layer["matrices"].items()}
        kv = "F32" if layer["kind"] == "cross" else "BF16"
        assert dt == {**dict.fromkeys(("gate", "up", "down", "q", "o"), "BF16"), "k": kv, "v": kv}


def test_summary_is_reproducible_from_tensor_list(manifest):
    assert summarize(records_from_manifest(manifest)) == manifest["summary"]


@pytest.mark.network
def test_remote_header_matches_committed_manifest(manifest):
    raw = fetch_header(header_url())
    assert build_manifest(raw) == manifest

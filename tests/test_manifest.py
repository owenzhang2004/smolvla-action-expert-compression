"""Header-only manifest: the committed file shows the shapes the design assumes (ledger A17)."""

import json
import struct

import pytest

import aec.manifest as man
from aec.manifest import (
    REVISION,
    build_manifest,
    expert_layers,
    fetch_header,
    layer_kind,
    load_manifest,
    parse_header,
    records_from_manifest,
    summarize,
)

E, F = 480, 1280


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


@pytest.fixture(scope="module")
def layers(manifest):
    return expert_layers(records_from_manifest(manifest))


def test_parse_header():
    raw = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "b": {"dtype": "F32", "shape": [3, 2], "data_offsets": [4, 28]},
            "a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
        }
    ).encode()
    assert [(r.name, r.dtype, r.shape, r.nbytes, r.numel) for r in parse_header(raw)] == [
        ("a", "BF16", (2,), 4, 2),
        ("b", "F32", (3, 2), 24, 6),
    ]


def test_revision_and_totals(manifest):
    assert manifest["source"]["revision"] == REVISION
    assert manifest["summary"]["total"]["params"] == 604_934_176
    assert summarize(records_from_manifest(manifest)) == manifest["summary"]


def test_expert_shapes(layers):
    assert sorted(layers) == list(range(32))
    for i, layer in layers.items():
        kv_in = E if i % 2 == 0 else 320
        assert layer_kind(layer) == ("self" if i % 2 == 0 else "cross")
        assert {k: r.shape for k, r in layer.items()} == {
            "gate": (F, E), "up": (F, E), "down": (E, F),
            "q": (960, E), "k": (320, kv_in), "v": (320, kv_in), "o": (E, 960),
        }  # fmt: skip


def test_dtypes(layers):
    """MLP, Q and O are BF16 everywhere; cross-attention K and V are stored F32."""
    for layer in layers.values():
        kv = "F32" if layer_kind(layer) == "cross" else "BF16"
        expected = {"gate": "BF16", "up": "BF16", "down": "BF16", "q": "BF16", "o": "BF16", "k": kv, "v": kv}
        assert {k: r.dtype for k, r in layer.items()} == expected


def test_fetch_header_reads_exactly_the_header(monkeypatch):
    """A fake file served by byte range (inclusive end, as HTTP does): 8-byte length, header, then data."""
    header = json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    blob = struct.pack("<Q", len(header)) + header + bytes(8)
    monkeypatch.setattr(man, "_range", lambda start, end: blob[start : end + 1])
    assert fetch_header() == header


@pytest.mark.network
def test_remote_header_matches(manifest):
    assert build_manifest(fetch_header()) == manifest


def test_diff_loaded_reports_every_kind_of_difference():
    import torch

    manifest = {"tensors": [["a", "BF16", [2, 3], 12], ["b", "F32", [4], 16], ["c", "BF16", [1], 2]]}
    same = {
        "a": torch.zeros(2, 3, dtype=torch.bfloat16),
        "b": torch.zeros(4, dtype=torch.float32),
        "c": torch.zeros(1, dtype=torch.bfloat16),
    }
    assert man.diff_loaded(same, manifest) == []
    changed = {
        "a": torch.zeros(3, 2, dtype=torch.bfloat16),  # shape
        "b": torch.zeros(4, dtype=torch.bfloat16),  # dtype
        "d": torch.zeros(1),  # extra; c is missing
    }
    diffs = man.diff_loaded(changed, manifest)
    assert len(diffs) == 4
    assert any(d.startswith("only in the file: c") for d in diffs)
    assert any(d.startswith("only in the loaded model: d") for d in diffs)
    assert any(d.startswith("a:") for d in diffs) and any(d.startswith("b:") for d in diffs)

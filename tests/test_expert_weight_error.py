"""Open-loop weight error of RTN and plain SVD on the real expert MLPs (analysis/expert_weight_error.py).

The CPU tests check the error arithmetic on synthetic matrices and that the committed output is
internally consistent and was produced by the script. The network test recomputes two layers from the
checkpoint at the pinned revision and compares them with the committed numbers.
"""

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from aec.compress.storage import byte_points  # noqa: E402
from aec.manifest import REVISION, load_manifest  # noqa: E402

_SCRIPT = Path(__file__).resolve().parents[1] / "analysis" / "expert_weight_error.py"
_spec = importlib.util.spec_from_file_location("expert_weight_error", _SCRIPT)
ewe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ewe)

BITS = [str(p["bits"]) for p in byte_points()]


@pytest.fixture(scope="module")
def committed():
    return json.loads(ewe.JSON_PATH.read_text())


def test_relative_error_definition():
    w = {"a": torch.tensor([[3.0, 4.0]]), "b": torch.tensor([[0.0, 0.0]])}
    approx = {"a": torch.tensor([[3.0, 0.0]]), "b": torch.tensor([[0.0, 3.0]])}
    assert ewe.relative_error(w, approx) == pytest.approx((16 + 9) ** 0.5 / 5)
    assert ewe.relative_error({"a": w["a"]}, approx) == pytest.approx(4 / 5)


def test_per_matrix_errors_by_hand():
    t = torch.tensor
    w = {"gate": t([[3.0, 4.0]]), "up": t([[1.0, 0.0]]), "down": t([[0.0, 2.0]])}
    approx = {"gate": t([[3.0, 0.0]]), "up": t([[1.0, 0.0]]), "down": t([[0.0, 1.0]])}
    errors = ewe._errors(w, approx)
    assert errors["gate"] == pytest.approx(4 / 5)
    assert errors["up"] == 0.0
    assert errors["down"] == pytest.approx(1 / 2)
    assert errors["block"] == pytest.approx((17 / 30) ** 0.5)  # (16 + 0 + 1) / (25 + 1 + 4)


def test_load_layers_refuses_a_file_the_manifest_does_not_describe(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "other.safetensors"
    save_file({"x": torch.zeros(2)}, str(path))
    with pytest.raises(RuntimeError):
        ewe.load_layers(path)


def test_svd_floor_is_eckart_young():
    ws = ewe.gaussian_mlp(seed=1)
    for rank in (0, 99, 480):
        exact = {}
        for group in (("gate", "up"), ("down",)):
            w = torch.cat([ws[n].double() for n in group])
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            parts = torch.split((u[:, :rank] * s[:rank]) @ vh[:rank], [ws[n].shape[0] for n in group])
            exact.update(zip(group, parts, strict=True))
        assert ewe.svd_floor(ws, rank) == pytest.approx(ewe.relative_error(ws, exact), abs=1e-9)
    assert ewe.svd_floor(ws, 480) == pytest.approx(0.0, abs=1e-6)


def test_mlp_errors_on_gaussian_control():
    """Error falls as bytes grow; bf16 factors stay near the floor (bytes are asserted in mlp_errors)."""
    r = ewe.mlp_errors(ewe.gaussian_mlp())
    rtn = [r["rtn"][b]["block"] for b in BITS]
    svd = [r["svd"][b]["block"] for b in BITS]
    assert rtn == sorted(rtn, reverse=True) and svd == sorted(svd, reverse=True)
    for b in BITS:
        assert r["svd_exact"][b] <= r["svd"][b]["block"] <= r["svd_exact"][b] + 1e-3


def test_committed_output_matches_pins_and_byte_points(committed):
    assert committed["source"]["revision"] == REVISION
    assert committed["header_sha256"] == load_manifest()["header_sha256"]
    assert committed["byte_points"] == byte_points()
    kinds = [committed["layers"][str(i)]["kind"] for i in range(32)]
    assert kinds == load_manifest()["summary"]["layer_kinds"]
    for lay in committed["layers"].values():
        assert [lay["svd"][b]["rank"] for b in BITS] == [p["matched_rank"] for p in byte_points()]


def test_committed_errors_are_consistent(committed):
    for lay in [*committed["layers"].values(), committed["gaussian_control"]]:
        rtn = [lay["rtn"][b]["block"] for b in BITS]
        svd = [lay["svd"][b]["block"] for b in BITS]
        assert all(0 < x < 1 for x in rtn + svd)
        assert rtn == sorted(rtn, reverse=True) and svd == sorted(svd, reverse=True)
        for b in BITS:
            assert lay["svd_exact"][b] <= lay["svd"][b]["block"] + 1e-12


def test_committed_table_is_generated_from_json(committed):
    assert ewe.TXT_PATH.read_text() == ewe.format_table(committed)


def test_gaussian_control_reproduces(committed):
    """The committed numbers were made on macOS arm64. On NYU HPC (Linux x86_64, Dec 5) RTN at 8 bits
    came out 2.3e-6 relative away (0.0064651 vs 0.0064651 at 5 significant digits; probably a few codes
    rounding differently at exact ties), so cross-platform agreement is checked at 1e-4. The table
    reports 3 decimals. Exact correctness of RTN is tested in tests/test_rtn.py."""
    fresh = json.loads(json.dumps(ewe.mlp_errors(ewe.gaussian_mlp())))
    for family in ("rtn", "svd"):
        for b in BITS:
            assert fresh[family][b]["block"] == pytest.approx(
                committed["gaussian_control"][family][b]["block"], rel=1e-4
            )


@pytest.mark.network
def test_real_layers_reproduce(committed):
    """Downloads model.safetensors (about 1.2 GB) to the Hugging Face cache unless it is already there."""
    layers = ewe.load_layers(ewe.download(), indices=[0, 31])
    for i, (kind, ws) in layers.items():
        fresh = json.loads(json.dumps(ewe.mlp_errors(ws)))
        lay = committed["layers"][str(i)]
        assert kind == lay["kind"]
        for family in ("rtn", "svd"):
            for b in BITS:
                for key in ("block", "gate", "up", "down"):
                    assert fresh[family][b][key] == pytest.approx(lay[family][b][key], rel=1e-6)

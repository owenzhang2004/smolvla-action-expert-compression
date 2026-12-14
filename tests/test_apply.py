"""Compressed weights go into the model's own Linear layers, at storage.py's bytes."""

from types import SimpleNamespace

import pytest
import torch

from aec.compress.apply import compress_block, compress_expert, expert_mlps, parse_arm
from aec.compress.storage import MLPDims, matched_rank, mlp_lowrank_bytes, mlp_quant_bytes

D = MLPDims(E=16, F=48, group_E=4, group_F=8)


def fake_policy(n_layers: int = 3, d: MLPDims = D, seed: int = 0):
    """An object with the attribute path of the real policy's expert, in bf16 like the checkpoint."""
    torch.manual_seed(seed)

    def layer():
        mlp = SimpleNamespace(
            gate_proj=torch.nn.Linear(d.E, d.F, bias=False, dtype=torch.bfloat16),
            up_proj=torch.nn.Linear(d.E, d.F, bias=False, dtype=torch.bfloat16),
            down_proj=torch.nn.Linear(d.F, d.E, bias=False, dtype=torch.bfloat16),
        )
        return SimpleNamespace(mlp=mlp)

    expert = SimpleNamespace(layers=[layer() for _ in range(n_layers)])
    return SimpleNamespace(model=SimpleNamespace(vlm_with_expert=SimpleNamespace(lm_expert=expert)))


def weights(policy):
    return {(i, n): lin.weight.clone() for i, b in expert_mlps(policy).items() for n, lin in b.items()}


def test_parse_arm():
    assert parse_arm("r0") == ("none", None)
    assert parse_arm("rtn4") == ("rtn", 4)
    assert parse_arm("svd-w8") == ("svd", 8)
    assert parse_arm("gptq4") == ("gptq", 4)
    assert parse_arm("wsvd-w4") == ("wsvd", 4)
    for bad in ("", "rtn", "svd4", "gptq", "rtn4 ", "wsvd4", "gptq-w4"):
        with pytest.raises(ValueError):
            parse_arm(bad)


def test_r0_changes_nothing():
    policy = fake_policy()
    before = weights(policy)
    report = compress_expert(policy, "r0", D)
    assert report["method"] == "none"
    assert all(torch.equal(before[k], w) for k, w in weights(policy).items())


@pytest.mark.parametrize("arm", ["rtn2", "rtn4", "svd-w4", "svd-w8"])
def test_every_block_is_replaced_at_the_stored_bytes(arm):
    policy = fake_policy()
    before = weights(policy)
    report = compress_expert(policy, arm, D)
    method, bits = parse_arm(arm)
    expected = mlp_quant_bytes(D, bits) if method == "rtn" else mlp_lowrank_bytes(D, matched_rank(D, bits))
    assert report["bytes_per_block"] == expected
    assert report["layers"] == 3
    after = weights(policy)
    assert all(not torch.equal(before[k], after[k]) for k in before)  # all 9 matrices, none skipped
    assert all(after[k].dtype == torch.bfloat16 and after[k].shape == before[k].shape for k in before)
    assert 0 < report["relative_weight_error"] < 1


def test_weights_are_the_compressors_reconstruction():
    policy = fake_policy(n_layers=1)
    ws = {n: lin.weight.clone() for n, lin in expert_mlps(policy)[0].items()}
    approx, _ = compress_block(ws, "rtn", 4, D)
    compress_expert(policy, "rtn4", D)
    for n, lin in expert_mlps(policy)[0].items():
        assert torch.equal(lin.weight, approx[n].to(torch.bfloat16))


def test_svd_weights_have_the_matched_rank():
    policy = fake_policy(n_layers=1)
    report = compress_expert(policy, "svd-w4", D)
    block = expert_mlps(policy)[0]
    joint = torch.cat([block["gate"].weight, block["up"].weight]).double()
    s = torch.linalg.svdvals(joint)
    assert report["rank"] == matched_rank(D, 4)
    # Rank r up to the bf16 rounding of the product: the tail is tiny next to the kept values.
    assert s[report["rank"]] < 0.02 * s[0]
    assert s[report["rank"] - 1] > 10 * s[report["rank"]]


def fake_moments(n_layers: int = 3, d: MLPDims = D, seed: int = 0) -> dict:
    """X^T X of correlated inputs, one per layer, in the capture script's format."""
    g = torch.Generator().manual_seed(seed)

    def moment(width: int) -> torch.Tensor:
        x = torch.randn(256, 3, generator=g, dtype=torch.float64) @ torch.randn(
            3, width, generator=g, dtype=torch.float64
        )
        x = x + 0.1 * torch.randn(256, width, generator=g, dtype=torch.float64)
        return x.T @ x

    return {"gate_up": [moment(d.E) for _ in range(n_layers)], "down": [moment(d.F) for _ in range(n_layers)]}


def test_gptq_arm_stores_rtn_bytes_and_lowers_the_output_error():
    from aec.compress.gptq import output_error

    moments = fake_moments()
    errors = {}
    for arm in ("rtn4", "gptq4"):
        policy = fake_policy()
        before = weights(policy)
        report = compress_expert(policy, arm, D, moments)
        assert report["bytes_per_block"] == mlp_quant_bytes(D, 4)
        errors[arm] = sum(
            output_error(before[i, n], w, moments["down" if n == "down" else "gate_up"][i])
            for (i, n), w in weights(policy).items()
        )
    assert errors["gptq4"] < 0.7 * errors["rtn4"]


def test_wsvd_arm_stores_svd_bytes_and_lowers_the_output_error():
    from aec.compress.gptq import output_error

    moments = fake_moments()
    errors, weight_errors = {}, {}
    for arm in ("svd-w4", "wsvd-w4"):
        policy = fake_policy()
        before = weights(policy)
        report = compress_expert(policy, arm, D, moments if arm == "wsvd-w4" else None)
        assert report["bytes_per_block"] == mlp_lowrank_bytes(D, matched_rank(D, 4))
        assert report["rank"] == matched_rank(D, 4)
        after = weights(policy)
        assert all(not torch.equal(before[k], after[k]) for k in before)
        errors[arm] = sum(
            output_error(before[i, n], w, moments["down" if n == "down" else "gate_up"][i])
            for (i, n), w in after.items()
        )
        weight_errors[arm] = report["relative_weight_error"]
    assert errors["wsvd-w4"] < 0.7 * errors["svd-w4"]
    assert weight_errors["wsvd-w4"] > weight_errors["svd-w4"]  # plain SVD is the best fit to the weights


@pytest.mark.parametrize("arm", ["gptq4", "wsvd-w4"])
def test_arms_fitted_on_inputs_need_moments_for_every_layer(arm):
    with pytest.raises(ValueError, match="moments"):
        compress_expert(fake_policy(), arm, D)
    with pytest.raises(ValueError, match="moments"):
        compress_expert(fake_policy(), arm, D, fake_moments(n_layers=2))


def test_error_falls_with_bits():
    errors = [compress_expert(fake_policy(), f"rtn{b}", D)["relative_weight_error"] for b in (2, 4, 8)]
    assert errors[0] > errors[1] > errors[2]


def test_wrong_shapes_are_refused():
    with pytest.raises(ValueError, match="MLP shapes"):
        compress_expert(fake_policy(), "rtn4", MLPDims())  # real dims against the small fake


@pytest.mark.network
def test_real_policy_matches_the_offline_weight_error():
    """On the pinned checkpoint, the applied error equals analysis/outputs/expert_weight_error.json's."""
    import json
    from pathlib import Path

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from aec.manifest import REPO, REVISION

    out = Path(__file__).resolve().parents[1] / "analysis" / "outputs" / "expert_weight_error.json"
    layers = json.loads(out.read_text())["layers"]
    policy = SmolVLAPolicy.from_pretrained(REPO, revision=REVISION)
    report = compress_expert(policy, "rtn4")
    assert report["layers"] == 32 and report["bytes_per_block"] == 951_680
    mean = sum(lay["rtn"]["4"]["block"] for lay in layers.values()) / len(layers)
    assert report["relative_weight_error"] == pytest.approx(mean, rel=0.02)

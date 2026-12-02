"""Decision noise depends on (seed, episode, step) only: the mechanism behind the pairing invariant."""

import pytest

torch = pytest.importorskip("torch")

from aec.eval.noise import decision_noise, decision_seed  # noqa: E402

SHAPE = (1, 50, 32)  # (batch, chunk_size, max_action_dim) expected for SmolVLA (ledger D15)


def test_same_indices_give_identical_noise():
    a = decision_noise(0, 3, 17, SHAPE)
    b = decision_noise(0, 3, 17, SHAPE)
    assert torch.equal(a, b)
    assert a.shape == SHAPE and a.dtype == torch.float32


@pytest.mark.parametrize("other", [(1, 3, 17), (0, 4, 17), (0, 3, 18)])
def test_changing_any_index_changes_the_noise(other):
    assert not torch.equal(decision_noise(0, 3, 17, SHAPE), decision_noise(*other, SHAPE))


def test_noise_does_not_depend_on_the_global_generator():
    torch.manual_seed(123)
    a = decision_noise(0, 0, 0, SHAPE)
    torch.manual_seed(456)
    torch.randn(1000)
    assert torch.equal(a, decision_noise(0, 0, 0, SHAPE))


def test_indices_are_not_interchangeable():
    # (seed, episode, step) = (1, 2, 3) must not collide with a permutation or a digit regrouping.
    seeds = {decision_seed(1, 2, 3), decision_seed(3, 2, 1), decision_seed(12, 3, 0), decision_seed(1, 23, 0)}
    assert len(seeds) == 4


def test_looks_standard_normal():
    x = decision_noise(0, 0, 0, (1, 500, 32))
    assert abs(x.mean().item()) < 0.05
    assert abs(x.std().item() - 1.0) < 0.05

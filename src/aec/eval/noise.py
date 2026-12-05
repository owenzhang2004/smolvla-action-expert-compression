"""Flow noise for one policy decision, as a pure function of (seed, episode, step).

The pairing invariant (CLAUDE.md rule 5): every arm must see the same flow noise at the same
decision. `lerobot-eval` draws from the global generator, whose stream stops matching between arms
once their episode lengths differ (ledger D15). So each decision's noise is generated here and passed
through `select_action(noise=...)`.

The noise is drawn on the CPU and moved to the device by the policy, so it does not depend on the GPU.

One call is one key, for the whole tensor. With several environments in one batch, each row's noise
would depend on how the batch was assembled. So the harness runs batch 1, or calls this once per
environment (with that environment's episode index) and stacks the results.
"""

import hashlib

import torch


def decision_seed(seed: int, episode: int, step: int) -> int:
    """A 63-bit generator seed that depends on all three indices and on nothing else."""
    digest = hashlib.sha256(f"aec-noise:{seed}:{episode}:{step}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def decision_noise(seed: int, episode: int, step: int, shape: tuple[int, ...]) -> torch.Tensor:
    """Standard-normal float32 noise of `shape`; SmolVLA expects (batch, chunk_size, max_action_dim)."""
    generator = torch.Generator(device="cpu").manual_seed(decision_seed(seed, episode, step))
    return torch.randn(shape, generator=generator, dtype=torch.float32)

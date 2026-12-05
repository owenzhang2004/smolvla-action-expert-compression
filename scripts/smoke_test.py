"""Smoke test: one headless LIBERO episode with the pinned SmolVLA checkpoint (HANDOFF task 1).

Runs on NYU HPC inside the container, through slurm/smoke_test.sbatch. It follows the loop of
LeRobot's own `lerobot-eval` (eager path), with three additions: the flow noise of every decision is
generated from (seed, episode, step) and passed through `select_action(noise=...)`; policy calls and
environment steps are counted; time is split into policy, simulator and pre/post-processing.

It checks and records:
  1. the snapshot directory is the pinned checkpoint revision (ledger A18);
  2. the settings reported to move SmolVLA's LIBERO numbers: observation size, n_action_steps,
     mujoco version, installed LeRobot commit (ledger D16-D19);
  3. the same noise reproduces the action and different noise changes it (ledger D15);
  4. environment steps per policy call, the runtime horizon H (ledger A4);
  5. seconds per episode and where they go.

Writes summary.json to --out (on scratch; never committed by a job) and exits non-zero if a check fails.
Written against LeRobot 0.7.0's public API. At the pinned commit on NYU HPC (Dec 5) it ran up to and
through env.reset(); the end-to-end run is still pending.

    python scripts/smoke_test.py --out /scratch/$USER/aec/smoke/manual
"""

import argparse
import json
import os
import platform
import sys
import time
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must be set before mujoco is imported

CHECKPOINT = "HuggingFaceVLA/smolvla_libero"
REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
LEROBOT_COMMIT = "d490e472a5d1a207cfe0255caaaf74b6d66e4656"
EXPECTED_PARAMETERS = 604_934_176  # ledger A18; the manifest task is what verifies it


def installed_commit(package: str) -> str | None:
    """The git commit a package was pip-installed from, if pip recorded one."""
    try:
        text = distribution(package).read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None


def package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def shapes(obj):
    """Shapes of every array in a nested observation, for the record."""
    if isinstance(obj, dict):
        return {k: shapes(v) for k, v in obj.items()}
    return list(obj.shape) if hasattr(obj, "shape") else type(obj).__name__


def episode_success(info: dict) -> bool:
    """Read `is_success` the way lerobot-eval does, for a vector env with one sub-environment."""
    source = info.get("final_info", info)
    if isinstance(source, dict):
        value = source.get("is_success", False)
        return bool(value.tolist()[0] if hasattr(value, "tolist") else value)
    return any(isinstance(item, dict) and bool(item.get("is_success")) for item in source)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obs-size", type=int, default=256, help="decided Dec 2: 256 for every arm")
    parser.add_argument("--max-steps", type=int, default=None, help="cap the episode (debugging only)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import mujoco
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.utils import prepare_canonical_observation, validate_checkpoint
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.processor import (
        bind_relative_anchor,
        policy_output_to_transition,
        transition_to_policy_action,
    )
    from lerobot.utils.constants import ACTION
    from lerobot.utils.random_utils import set_seed

    from aec.eval.noise import decision_noise

    checks: dict[str, bool] = {}
    report: dict = {"args": {k: str(v) for k, v in vars(args).items()}, "checks": checks}

    # --- versions -------------------------------------------------------------------------------
    report["versions"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mujoco": mujoco.__version__,
        "lerobot": package_version("lerobot"),
        "lerobot_commit": installed_commit("lerobot"),
        "hf_libero": package_version("hf-libero"),
        "robosuite": package_version("robosuite"),
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
    }
    checks["lerobot_is_pinned_commit"] = report["versions"]["lerobot_commit"] == LEROBOT_COMMIT
    print(json.dumps(report["versions"], indent=2), flush=True)

    # --- checkpoint revision --------------------------------------------------------------------
    snapshot = Path(snapshot_download(CHECKPOINT, revision=REVISION))
    report["snapshot_dir"] = str(snapshot)
    checks["snapshot_is_pinned_revision"] = snapshot.name == REVISION

    # --- policy and environment, built the way lerobot-eval builds them --------------------------
    policy_cfg = PreTrainedConfig.from_pretrained(CHECKPOINT, revision=REVISION)
    device = torch.device(policy_cfg.device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True  # lerobot-eval's default (tf32=True)
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)

    env_cfg = LiberoEnvConfig(
        task=args.suite,
        task_ids=[args.task_id],
        observation_height=args.obs_size,
        observation_width=args.obs_size,
    )
    envs = make_env(env_cfg, n_envs=1)
    env = next(e for tasks in envs.values() for e in tasks.values())
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    descriptor = getattr(env, "descriptor", None)
    if descriptor is not None:
        validate_checkpoint(
            descriptor,
            policy_cfg,
            {},
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
        )

    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        pretrained_revision=policy_cfg.pretrained_revision,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    bind_relative_anchor(policy, preprocessor)

    config = policy.config
    n_parameters = sum(p.numel() for p in policy.parameters())
    report["policy"] = {
        "device": str(device),
        "use_amp": bool(config.use_amp),
        "n_action_steps": config.n_action_steps,
        "chunk_size": config.chunk_size,
        "num_steps": getattr(config, "num_steps", None),
        "max_action_dim": config.max_action_dim,
        "input_features": {k: list(v.shape) for k, v in config.input_features.items()},
        "parameters": n_parameters,
        "parameters_match_ledger": n_parameters == EXPECTED_PARAMETERS,
        "dtypes": sorted({str(p.dtype) for p in policy.parameters()}),
    }
    noise_shape = (1, config.chunk_size, config.max_action_dim)

    def prepare(observation):
        prep = (
            prepare_canonical_observation
            if env.metadata.get("canonical_observations", False)
            else preprocess_observation
        )
        observation = prep(observation)
        observation["task"] = list(env.call("task_description"))
        return preprocessor(env_preprocessor(observation))

    def act(batch, noise):
        """One select_action call; returns the policy's action before post-processing."""
        return transition_to_policy_action(
            policy_output_to_transition(policy.select_action(batch, noise=noise))
        )

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    autocast = torch.autocast(device_type=device.type) if config.use_amp else nullcontext()
    with torch.inference_mode(), autocast:
        # --- reset and observation size ----------------------------------------------------------
        policy.reset()
        raw_observation, _ = env.reset(seed=[args.seed])
        report["raw_observation_shapes"] = shapes(raw_observation)
        report["task"] = list(env.call("task_description"))[0]
        max_steps = env.call("_max_episode_steps")[0]
        if args.max_steps is not None:
            max_steps = min(max_steps, args.max_steps)
        report["max_steps"] = int(max_steps)
        # LeRobot's LocalVectorEnv.call() exposes only a few attributes (sim/local_vector_env.py:362-376 at
        # the pin), so read the LIBERO env itself. Its reset() uses init_state_id, then adds the reset
        # stride (n_envs) to it (sim/integrations/libero.py:380-382), so the state used is one stride back.
        libero_env = env._envs[0]
        attr = getattr(libero_env, "get_wrapper_attr", lambda name: getattr(libero_env, name))
        report["init_state_id_after_reset"] = int(attr("init_state_id"))
        report["init_state_id_used"] = int(attr("init_state_id")) - int(attr("_reset_stride"))

        # --- noise check: same noise, same action; different noise, different action -------------
        batch = prepare(raw_observation)
        noise_a = decision_noise(args.seed, 0, 0, noise_shape)
        noise_b = decision_noise(args.seed + 1, 0, 0, noise_shape)
        actions = []
        for noise in (noise_a, noise_a, noise_b):
            policy.reset()
            actions.append(act(dict(batch), noise).float().cpu())
        same = float((actions[0] - actions[1]).abs().max())
        other = float((actions[0] - actions[2]).abs().max())
        # A small tolerance: GPU kernels need not be bit-reproducible. The exact values are recorded.
        checks["same_noise_reproduces_action"] = same < 1e-4
        checks["different_noise_changes_action"] = other > 100 * max(same, 1e-6)
        report["noise_check"] = {
            "noise_shape": list(noise_shape),
            "bitwise_identical_same_noise": bool(torch.equal(actions[0], actions[1])),
            "max_abs_diff_same_noise": same,
            "max_abs_diff_other_noise": other,
        }

        # --- one episode -------------------------------------------------------------------------
        # Continue from the observation above. A second env.reset() would move to the next initial
        # state: LeRobot's LIBERO wrapper advances its init-state index on every reset.
        policy.reset()
        seconds = {"policy": 0.0, "simulator": 0.0, "processing": 0.0}
        env_steps = policy_calls = 0
        success = False
        episode_start = time.perf_counter()
        while env_steps < max_steps:
            t0 = time.perf_counter()
            batch = prepare(raw_observation)
            t1 = time.perf_counter()
            # select_action runs the model only when its action queue is empty.
            policy_calls += int(len(policy._queues[ACTION]) == 0)
            sync()
            t2 = time.perf_counter()
            action = act(batch, decision_noise(args.seed, 0, env_steps, noise_shape))
            sync()
            t3 = time.perf_counter()
            action = env_postprocessor({ACTION: postprocessor(action)})[ACTION]
            action_numpy = action.to("cpu").numpy()
            assert action_numpy.ndim == 2, "action should be (batch, action_dim)"
            t4 = time.perf_counter()
            raw_observation, _, terminated, truncated, info = env.step(action_numpy)
            t5 = time.perf_counter()
            seconds["processing"] += (t1 - t0) + (t2 - t1) + (t4 - t3)
            seconds["policy"] += t3 - t2
            seconds["simulator"] += t5 - t4
            env_steps += 1
            if bool(np.any(terminated)) or bool(np.any(truncated)):
                success = episode_success(info)
                break
        episode_seconds = time.perf_counter() - episode_start

    env.close()
    checks["episode_ran"] = env_steps > 0
    report["episode"] = {
        "success": success,
        "env_steps": env_steps,
        "policy_calls": policy_calls,
        "env_steps_per_policy_call": env_steps / max(policy_calls, 1),
        "seconds": round(episode_seconds, 2),
        "seconds_split": {k: round(v, 2) for k, v in seconds.items()},
        "ms_per_policy_call": round(1000 * seconds["policy"] / max(policy_calls, 1), 2),
        "action_shape": list(action_numpy.shape),
    }
    # The first call includes one-off CUDA start-up, so the split is indicative; the pilot measures properly.

    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    failed = [name for name, ok in checks.items() if not ok]
    print("SMOKE TEST " + ("PASSED" if not failed else f"FAILED: {', '.join(failed)}"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

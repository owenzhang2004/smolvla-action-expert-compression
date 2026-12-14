"""Closed-loop LIBERO episodes for one arm, paired across arms (the evaluation harness).

Runs on NYU HPC through slurm/eval.sbatch. The policy and the simulator are built the way
scripts/smoke_test.py builds them (LeRobot's eager path, 256 px, batch 1); the loop, the episode
identity and the records are in src/aec/eval/harness.py. Before any episode it checks the pins and
the loaded model against the header manifest, then compresses the expert MLPs for the arm.

    python scripts/run_eval.py --arm r0 --suite libero_spatial --tasks stage1 --out /scratch/$USER/aec/eval
    python scripts/run_eval.py --arm r0 --suite libero_10 --tasks all --init-states 1 --warmup   # pilot

Arms: r0 (dense reference), rtn<bits>, svd-w<bits>, and gptq<bits> and wsvd-w<bits> (both need
--moments) (src/aec/compress/apply.py).
Writes <out>/<arm>/<suite>.jsonl (one line per episode) and <suite>.meta.json. Rerunning the same
command continues where the file stops. Nothing is committed by a job (CLAUDE.md rule 7).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from smoke_test import LEROBOT_COMMIT, episode_success, installed_commit, package_version

from aec.compress.apply import NEEDS_MOMENTS, compress_expert, parse_arm
from aec.eval import harness
from aec.manifest import BACKBONE, BACKBONE_REVISION, REPO, REVISION, diff_loaded

START = time.perf_counter()


def git_sha() -> str:
    """The commit being run: passed in by the Slurm script (the container may have no git)."""
    if sha := os.environ.get("AEC_GIT_SHA"):
        return sha
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", required=True, help="r0, rtn<bits>, gptq<bits>, svd-w<bits> or wsvd-w<bits>")
    parser.add_argument("--moments", type=Path, help="gptq and wsvd: the file from capture_activations.py")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--tasks", default="stage1", help="stage1, stage2, all, or a list such as 0,3")
    parser.add_argument("--init-states", type=int, default=harness.INIT_STATES_PER_TASK, help="per task")
    parser.add_argument("--seed", type=int, default=harness.SEED)
    parser.add_argument("--warmup", action="store_true", help="run one unrecorded-in-means episode first")
    parser.add_argument("--max-steps", type=int, default=None, help="cap episodes (debugging only)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (parse_arm(args.arm)[0] in NEEDS_MOMENTS) != (args.moments is not None):
        parser.error("--moments is required for gptq and wsvd arms and only for them")
    tasks = harness.select_tasks(args.tasks, args.seed)
    out_dir = args.out / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{args.suite}.jsonl"
    todo = harness.pending(tasks, range(args.init_states), harness.read_records(jsonl))
    print(f"{args.arm} {args.suite}: {len(todo)} episodes to run, file {jsonl}", flush=True)
    if not todo:
        print(json.dumps(harness.summarize(harness.read_records(jsonl)), indent=2))
        return 0

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.utils import prepare_canonical_observation
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.processor import (
        bind_relative_anchor,
        policy_output_to_transition,
        transition_to_policy_action,
    )
    from lerobot.utils.constants import ACTION
    from lerobot.utils.random_utils import set_seed

    # --- pins: refuse to run on anything else ------------------------------------------------------
    if installed_commit("lerobot") != LEROBOT_COMMIT:
        raise SystemExit(f"LeRobot is at {installed_commit('lerobot')}, not the pin {LEROBOT_COMMIT}")
    if Path(snapshot_download(REPO, revision=REVISION)).name != REVISION:
        raise SystemExit("the checkpoint snapshot is not the pinned revision")

    policy_cfg = PreTrainedConfig.from_pretrained(REPO, revision=REVISION)
    device = torch.device(policy_cfg.device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True  # lerobot-eval's defaults, as in the smoke test
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)

    def env_config(task: int) -> LiberoEnvConfig:
        return LiberoEnvConfig(
            task=args.suite, task_ids=[task], observation_height=256, observation_width=256
        )

    policy = make_policy(cfg=policy_cfg, env_cfg=env_config(tasks[0]), rename_map={})
    policy.eval()
    # LeRobot loads the backbone's processor and tokenizer from this repo's main branch; what it
    # resolved to must be the recorded revision, or arms run on different tokenizers.
    cached = try_to_load_from_cache(BACKBONE, "config.json")
    backbone_revision = Path(cached).parent.name if isinstance(cached, str) else None
    if backbone_revision != BACKBONE_REVISION:
        raise SystemExit(f"{BACKBONE} resolved to {backbone_revision}, not the pin {BACKBONE_REVISION}")
    if diffs := diff_loaded(policy.state_dict()):
        raise SystemExit("the loaded model differs from the header manifest:\n" + "\n".join(diffs[:20]))
    if policy.config.n_action_steps != 1:
        raise SystemExit(f"n_action_steps is {policy.config.n_action_steps}; the design runs H = 1")

    moments = torch.load(args.moments) if args.moments else None
    compression = compress_expert(policy, args.arm, moments=moments)
    if moments:
        compression["moments"] = moments["report"]
    print(json.dumps(compression), flush=True)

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
    noise_shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
    run = {
        "git_sha": git_sha(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "arm": args.arm,
        "suite": args.suite,
        "seed": args.seed,
    }
    meta = run | {
        "compression": compression,
        "pins": {"lerobot": LEROBOT_COMMIT, "checkpoint": REVISION, "backbone": backbone_revision},
        "versions": {
            "torch": torch.__version__,
            "mujoco": package_version("mujoco"),
            "robosuite": package_version("robosuite"),
            "hf_libero": package_version("hf-libero"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "stage1_tasks": harness.stage1_tasks(args.seed),
        "tasks": tasks,
        "init_states": args.init_states,
        "obs_size": 256,
        "use_amp": bool(policy.config.use_amp),
    }

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    autocast = torch.autocast(device_type=device.type) if policy.config.use_amp else nullcontext()

    def run_task(task: int, init_states: list[int]) -> None:
        """Build this task's environment, run its episodes, append one record each."""
        t_build = time.perf_counter()
        env_cfg = env_config(task)
        env = next(e for by_task in make_env(env_cfg, n_envs=1).values() for e in by_task.values())
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        max_steps = int(env.call("_max_episode_steps")[0])  # this call builds the simulator
        libero = env._envs[0].unwrapped  # LocalVectorEnv.call() does not expose init_state_id
        seconds_env_build = round(time.perf_counter() - t_build, 2)
        if args.max_steps is not None:
            max_steps = min(max_steps, args.max_steps)
        canonical = env.metadata.get("canonical_observations", False)
        prepare = prepare_canonical_observation if canonical else preprocess_observation

        def decide(observation, noise):
            observation = prepare(observation)
            # Readable only after a reset (LocalVectorEnv.latest), so read here as the smoke test does.
            observation["task"] = list(env.call("task_description"))
            batch = preprocessor(env_pre(observation))
            action = transition_to_policy_action(
                policy_output_to_transition(policy.select_action(batch, noise=noise))
            )
            action = env_post({ACTION: postprocessor(action)})[ACTION].to("cpu").numpy()
            sync()
            return action

        def step(action):
            observation, _, terminated, truncated, info = env.step(action)
            done = bool(np.any(terminated)) or bool(np.any(truncated))
            return observation, done, done and episode_success(info)

        def episode(init_state: int, warmup: bool = False) -> dict:
            """Reset to one of LIBERO's initial states and run. reset() uses init_state_id, then
            advances it by the stride (ledger D19), so the index is set before every reset."""
            n_states = len(libero._init_states)
            if init_state >= n_states:
                raise SystemExit(f"task {task} has {n_states} initial states, asked for {init_state}")
            t0 = time.perf_counter()
            policy.reset()
            libero.init_state_id = init_state
            observation, _ = env.reset(seed=[args.seed])
            if libero.init_state_id - libero._reset_stride != init_state:
                raise SystemExit("env.reset() did not use the requested initial state")
            seconds_reset = time.perf_counter() - t0
            key = harness.episode_index(task, init_state)
            result = harness.rollout(observation, decide, step, max_steps, args.seed, key, noise_shape)
            timing = {
                "seconds_reset": round(seconds_reset, 3),
                "seconds": round(time.perf_counter() - t0, 3),
                "seconds_env_build": seconds_env_build,
                "warmup": warmup,
            }
            return run | {"task": task, "init_state": init_state, "max_steps": max_steps} | result | timing

        for init_state in init_states:
            if args.warmup and "startup_seconds" not in meta:
                # CUDA start-up and the first render are one-off costs: run the job's first episode once
                # unmeasured, then again for the record. Its noise and state are the same both times.
                harness.append_record(jsonl, episode(init_state, warmup=True))
            if "startup_seconds" not in meta:  # seconds from process start to the first measured episode
                meta["startup_seconds"] = round(time.perf_counter() - START, 1)
                (out_dir / f"{args.suite}.meta.json").write_text(json.dumps(meta, indent=2))
            record = episode(init_state)
            harness.append_record(jsonl, record)
            print(json.dumps(record), flush=True)
        env.close()

    with torch.inference_mode(), autocast:
        for task in sorted({t for t, _ in todo}, key=tasks.index):
            run_task(task, [i for t, i in todo if t == task])

    summary = harness.summarize(harness.read_records(jsonl))
    print(json.dumps(summary, indent=2), flush=True)
    (out_dir / f"{args.suite}.summary.json").write_text(json.dumps(run | summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

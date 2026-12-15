"""Capture what the expert MLPs read on the calibration set: one H = X^T X per MLP input.

GPTQ and whitened SVD both need the second moments of each layer's inputs. For every calibration
frame (analysis/outputs/calibration_libero_spatial.json) the policy makes one decision on LeRobot's
real sampler: all 10 denoising steps, with that frame's decision noise. Forward hooks sum X^T X over
every action token of every step, for each of the 32 expert layers:
  gate_up  480 x 480    the input of gate and up (they read the same vector)
  down     1280 x 1280  the input of down
Runs on the GPU through slurm/capture.sbatch (a few minutes), or on a laptop for a few frames.

    python scripts/capture_activations.py --out /scratch/$USER/aec/calibration/moments.pt

Writes one .pt file (about 480 MB, float64; scratch only, never committed) and a small .json next
to it with the settings and checks.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from aec.calibration import DATASET, DATASET_REVISION
from aec.compress.apply import expert_mlps
from aec.eval.noise import decision_noise
from aec.manifest import BACKBONE, BACKBONE_REVISION, REPO, REVISION, diff_loaded

INDEX = Path(__file__).resolve().parents[1] / "analysis" / "outputs" / "calibration_libero_spatial.json"


def attach_hooks(policy) -> tuple[dict, list]:
    """Sum X^T X of each expert MLP input. Returns ({name: [per-layer float64 matrix]}, hook handles)."""
    import torch

    mlps = expert_mlps(policy)
    moments = {
        "gate_up": [
            torch.zeros(b["gate"].in_features, b["gate"].in_features, dtype=torch.float64)
            for b in mlps.values()
        ],
        "down": [
            torch.zeros(b["down"].in_features, b["down"].in_features, dtype=torch.float64)
            for b in mlps.values()
        ],
        "rows": [0] * len(mlps),
    }

    def hook(name: str, layer: int):
        def record(_module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            moments[name][layer] += (
                (x.T @ x).cpu().double()
            )  # float32 product on the device (MPS has no float64)
            if name == "down":
                moments["rows"][layer] += x.shape[0]

        return record

    handles = []
    for layer, block in mlps.items():
        handles.append(block["gate"].register_forward_pre_hook(hook("gate_up", layer)))
        handles.append(block["down"].register_forward_pre_hook(hook("down", layer)))
    return moments, handles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="the .pt file to write")
    parser.add_argument("--index", type=Path, default=INDEX, help="index file from calibration_set.py")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N frames (testing)")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from huggingface_hub import try_to_load_from_cache
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    index = json.loads(args.index.read_text())
    if (index["dataset"], index["revision"]) != (DATASET, DATASET_REVISION):
        raise SystemExit("the index file was drawn from another dataset revision")
    frames = index["frames"][: args.limit]

    policy = SmolVLAPolicy.from_pretrained(REPO, revision=REVISION).eval()
    cached = try_to_load_from_cache(BACKBONE, "config.json")
    if not isinstance(cached, str) or Path(cached).parent.name != BACKBONE_REVISION:
        raise SystemExit(f"{BACKBONE} did not resolve to the pin {BACKBONE_REVISION}")
    if diffs := diff_loaded(policy.state_dict()):
        raise SystemExit("the loaded model differs from the header manifest:\n" + "\n".join(diffs[:20]))
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=REPO,
        pretrained_revision=REVISION,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}},
    )

    episodes = sorted({episode for _, episode, _ in frames})
    try:
        dataset = LeRobotDataset(DATASET, revision=DATASET_REVISION, episodes=episodes)
    except ValueError:
        # The local copy holds only the files of episodes asked for before; LeRobot then finds no
        # rows for new episodes and raises instead of downloading. Ask it to sync first.
        dataset = LeRobotDataset(DATASET, revision=DATASET_REVISION, episodes=episodes, force_cache_sync=True)
    # With `episodes=`, items are indexed over the kept episodes in order; each item says which
    # (episode, frame) it is, and that is checked below.
    start, position = {}, 0
    for episode in episodes:
        start[episode] = position
        position += int(dataset.meta.episodes[episode]["length"])
    if position != len(dataset):
        raise SystemExit(f"expected {position} frames in the kept episodes, the dataset has {len(dataset)}")

    moments, handles = attach_hooks(policy)
    noise_shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for k, (task, episode, frame) in enumerate(frames):
            item = dataset[start[episode] + frame]
            if (int(item["episode_index"]), int(item["frame_index"]), int(item["task_index"])) != (
                episode,
                frame,
                task,
            ):
                raise SystemExit(f"frame {k}: the dataset returned another (episode, frame, task)")
            if item["task"] != index["tasks"][str(task)]:
                raise SystemExit(f"frame {k}: task sentence differs from the index file")
            batch = {key: value.unsqueeze(0) for key, value in item.items() if key.startswith("observation.")}
            batch["task"] = [item["task"]]
            policy.reset()
            policy.select_action(preprocessor(batch), noise=decision_noise(index["seed"], k, 0, noise_shape))
            if k % 16 == 0:
                print(f"frame {k + 1}/{len(frames)}  {time.perf_counter() - t0:.0f} s", flush=True)
    for handle in handles:
        handle.remove()

    rows_expected = len(frames) * policy.config.num_steps * policy.config.chunk_size
    report = {
        "index": args.index.name,
        "frames": len(frames),
        "rows_per_layer": moments["rows"][0],
        "rows_expected": rows_expected,  # frames x denoising steps x action tokens
        "seconds": round(time.perf_counter() - t0, 1),
        "device": str(policy.config.device),
        "torch": str(torch.__version__),  # a TorchVersion object would not load back
        "pins": {"checkpoint": REVISION, "backbone": BACKBONE_REVISION, "dataset": DATASET_REVISION},
        "index_seed": index["seed"],
        "min_diagonal": min(
            float(torch.diag(m).min()) for name in ("gate_up", "down") for m in moments[name]
        ),
    }
    if set(moments["rows"]) != {rows_expected}:
        raise SystemExit(f"hooks saw {sorted(set(moments['rows']))} rows per layer, expected {rows_expected}")
    torch.save({"gate_up": moments["gate_up"], "down": moments["down"], "report": report}, args.out)
    torch.load(args.out)  # the file must read back with torch's default safe loader, as run_eval.py reads it
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

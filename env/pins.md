# Pins

Three outside ingredients can change underneath the project: the LeRobot code, the checkpoint weights,
and the software environment. Each is frozen here. A difference between two arms must come from the
compression and nothing else.

| Ingredient | Pin | How it was established |
| --- | --- | --- |
| LeRobot | commit `d490e472a5d1a207cfe0255caaaf74b6d66e4656`, version 0.7.1, dated Nov 6, 2026 | Verified: fetched from GitHub on Nov 10, 2026 (ledger A20) |
| Checkpoint | `HuggingFaceVLA/smolvla_libero` at revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` (last modified 2025-09-17) | Read from the Hub API through a fetch summary on Nov 10, 2026 (ledger A18). **Confirm at first download** |
| Backbone | `HuggingFaceTB/SmolVLM2-500M-Instruct` at revision `4cde9d208e19519c36917aa170fffc7e381aa0ad` (last modified 2026-11-13) | Verified: Hub API, Dec 6, 2026. LeRobot loads it from `main` without a revision, so `scripts/run_eval.py` refuses to run if the cache resolved `main` to anything else. Whether HPC's Dec 5 download is this revision is checked by the first evaluation job |
| Python | 3.12 or newer | Verified: LeRobot's `requires-python` at the pinned commit |
| torch | LeRobot allows `>=2.7,<2.16`. The exact version is whatever the first working HPC install resolves; record it in `env/freeze-hpc.txt` | The toy scripts and the `torch.compile` claims (ledger C24) used 2.15.0 |
| transformers | 5.22.x, pulled in by `lerobot[smolvla]` | Verified: `pyproject.toml` at the pinned commit |
| Calibration dataset | `lerobot/libero` at revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` (last modified 2026-06-08; 1,693 episodes, 40 tasks: the four 10-task suites) | Verified: Hub API and the parquet metadata, Dec 14, 2026 (`analysis/calibration_set.py`) |
| Container image | **to be recorded** | Not built yet |

The checkpoint is public and not gated, so downloading it needs no Hugging Face token.

## HPC setup (worked Dec 5, NYU Cloud Bursting)

These are the commands that built the environment and passed the smoke test (job 57867, commit 957f020,
`results/LOG.md`). Traps and their causes are in `docs/HANDOFF.md` ("Traps").

- Access: Open OnDemand (https://ood.burst.hpc.nyu.edu/, NYU VPN off campus) → Interactive Apps →
  Jupyter (JupyterLab, 0 GPUs, account `csci_ga_3033-2026fa`, partition `n2c48m24`) → Terminal. That
  terminal is on the compute node and has `singularity` (no `apptainer`), `sbatch` and `git`. Code
  Server's terminal and OOD's Files → Open in Terminal do not work.
- Image: `/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif`. Overlay:
  `/scratch/$USER/aec/env/aec.ext3`, copied from `/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz`.
- GPU: `c12m85-a100-1`, A100-SXM4-40GB, driver 610.43.02. Installed: torch 2.15.0+cu132, mujoco 3.8.1,
  robosuite 1.4.0, hf_libero 0.1.5; full list in `env/freeze-hpc.txt`.

```bash
cd /scratch/$USER && git clone https://github.com/owenzhang2004/smolvla-action-expert-compression.git
cd smolvla-action-expert-compression
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
bash scripts/setup_env.sh                               # once; no FAKEROOT on this cluster
sbatch --export=ALL,SIF=$SIF slurm/smoke_test.sbatch    # one A100, about 10 min incl. node boot
```

Every job that renders sets `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl` and
`__EGL_VENDOR_LIBRARY_FILENAMES=<repo>/env/egl_vendor_nvidia.json`, and starts the container with `--nv`
and the overlay `:ro` (as `slurm/smoke_test.sbatch` does). The checkpoint is downloaded at the pinned
revision into `HF_HOME=/scratch/$USER/hf`; LIBERO's assets go to `~/.cache/libero/assets` on first use.

## Open questions for NYU HPC

- Do the course GPU-hours expire at the end of term?
- Is a job that runs several simulator environments on one GPU billed per GPU-hour?
- What is the scratch purge policy? Per-episode outputs live on scratch, so summaries must be copied off
  promptly.
- Whether building or pulling an Apptainer image is allowed on the bursting nodes (partition names are
  confirmed above).

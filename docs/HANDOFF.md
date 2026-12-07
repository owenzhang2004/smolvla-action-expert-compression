# Handoff

Last updated: Dec 4, 2026. Three things only: where things stand, what to do next, what is open.
Decisions live in `course-design.md` (history in `research-record.md` §5); rules in `CLAUDE.md`.

## Where things stand

- **Presentation Dec 16, project complete before it; report Dec 20.** Behind schedule: the Dec 2–4 HPC
  task 1 finished on Dec 5.
- **Smoke test PASSED on HPC (Dec 5, job 57867, commit 957f020, `results/LOG.md`).** One LIBERO-Spatial
  episode, eager, 256 px, pinned LeRobot and checkpoint: success in 78 steps, 78 policy calls (H = 1,
  ledger A4 now Verified at runtime), 56.12 s of which policy 53.06 s, 680 ms per policy call (one
  episode, includes CUDA start-up: indicative only). Same noise gives a bitwise-identical action,
  different noise a different one. 604,934,176 parameters loaded (A18 confirmed).
- **Works on the laptop** (`.venv`, Python 3.12.0, torch 2.15.0; 162 CPU and 2 network tests pass):
  byte arithmetic (`storage.py`), RTN and plain SVD (`rtn.py`, `svd.py`; stored bytes equal `storage.py`),
  whitened SVD (`whiten.py`, synthetic inputs only so far), per-decision noise (`eval/noise.py`),
  header-only manifest (`manifest.py`), power and latency scripts, pin consistency (`tests/test_pins.py`).
- **Manifest (Verified, header, Dec 2):** every shape the design assumes holds: 32 layers alternating self
  (even) / cross (odd); E = 480, F = 1280; Q 480→960, O 960→480; K, V 480→320 (self), 320→320 (cross);
  604,934,176 parameters, 96,696,800 in `lm_expert`. Cross-attention K/V, the timestep path and the
  action/state projections are stored **F32**; whether LeRobot keeps them F32 at load is open (the byte
  points are MLP-only and all-BF16, so they are unaffected). Re-checked Dec 4:
  `huggingface_hub.get_safetensors_metadata` at the pinned revision gives the same 788 tensors, dtypes and
  shapes. **Loaded model (Verified, Dec 6, laptop, `results/LOG.md`):** same 788 names, shapes and dtypes,
  and every loaded value equals the file's, so the checkpoint overwrites the SmolVLM2 download and
  cross-attention K/V stay F32. Ledger A17 updated. `scripts/run_eval.py` repeats the name, shape and
  dtype check on HPC before every run.
- **Real-weight error (Verified, Dec 3, `analysis/outputs/expert_weight_error.txt`, commit dda5ca7):** mean
  MLP block error over 32 layers, RTN 0.554 / 0.223 / 0.104 / 0.025 / 0.006 at 2/3/4/6/8 bits; plain SVD at
  the matched ranks 0.886 / 0.838 / 0.792 / 0.703 / 0.617. An i.i.d. Gaussian control gives nearly the same
  numbers: the MLP spectra are as flat as noise. Hypothesis: plain SVD at the W4-matched rank loses heavily
  closed loop, and importance-aware allocation cannot rescue it much. Weight error does not predict
  closed-loop success (§8, C25).
- **P2 approved by Owen (Dec 4; design §3.1 Spectral analysis, record §5 round 15).** Part 1 done:
  `src/aec/compress/whiten.py` (whitened SVD, same bf16 factor bytes as plain SVD) with tests on synthetic
  inputs. Part 2, the real measurement, needs activations: see "In parallel" below.
- **HPC scripts work** (`scripts/setup_env.sh`, `slurm/smoke_test.sbatch`, `scripts/smoke_test.py`),
  after the Dec 5 fixes in the traps below. The pilot is `scripts/run_eval.py` (task 2 below). Seconds per episode: one data point
  (56 s for a 78-step success); failed episodes run to the 280-step cap, so roughly 3.5 times longer
  at the same per-call time (Estimate). The schedule still uses a 60 s placeholder until the pilot.
- **Dec 4 housekeeping** (no decision changed; record §5 round 14): latency model moved to
  `analysis/svd_rank_budget.py`; legacy 720/2048 run removed; toy harness and record §3.1/§3.3 archived.

## Working arrangement

- **Laptop (VS Code)** is the main workspace: code and CPU tests. Setup in `README.md`. The pre-commit hook
  runs `pytest` from PATH, so commit with `.venv` activated.
- **HPC** only through the OOD browser terminal: Owen runs `git pull`, `scripts/setup_env.sh` and `sbatch`
  and pastes the output back. Push from the laptop first.
- **One writer per file.** The laptop session owns `src/aec/compress/` and the manifest; a cloud session
  owns `scripts/` and `slurm/`. Both pull first and commit to `main` in small commits.

## Next, in order

### 1. Environment and one headless episode (HPC)

Open OnDemand only (https://ood.burst.hpc.nyu.edu/, NYU VPN off campus). Slurm account
`csci_ga_3033-2026fa`. Partitions: `n2c48m24` (CPU; build the environment here), `c12m85-a100-1`
(1 × A100 40GB), `c24m170-a100-2` (2 × A100, billing unconfirmed), `interactive`. From the course
announcement, not yet confirmed on the cluster. Environment: conda inside an Apptainer overlay (NYU's
apptainer_with_conda guide); mount it `:rw` only while installing, `:ro` for jobs; install on a compute
node; do not leave interactive GPU sessions idle. NYU's guide (read Dec 4) mounts the read-write overlay
with `--fakeroot` on Torch, so run `setup_env.sh` with `FAKEROOT=1` unless the first try works without it;
remove any `conda initialize` block from `~/.bashrc` first; login nodes have 2 GB of memory, so install
on a compute node.

**Status Dec 5: done.** `env/pins.md` "HPC setup" holds the commands that worked; the pin contains the
init-state fix 5eba4ce (D19, checked with GitHub's compare API). Original criteria:
Done when: one LIBERO episode completes in the container with `MUJOCO_GL=egl` at the pinned LeRobot and
checkpoint; the snapshot directory confirms revision `6721902b…` (A18); policy calls per environment step
are counted (expected 1, A4); the same noise through `select_action(noise=...)` reproduces the action and
different noise changes it (D15); the observation size the environment actually uses (default reported
360; checkpoint declares 256), `n_action_steps`, the mujoco version and whether the pin contains the
initial-state fix (`git merge-base --is-ancestor 5eba4ce d490e47`) are logged (D16–D19);
`env/freeze-hpc.txt` is committed and `env/pins.md`'s "HPC setup" section is replaced by the commands that
worked; `results/LOG.md` has an entry.

**How to run task 1** (what worked on NYU Cloud Bursting, Dec 5; the environment is already built at
`/scratch/oz2048/aec/env/aec.ext3`):

```bash
# OOD → Interactive Apps → Jupyter (JupyterLab, 0 GPUs, account csci_ga_3033-2026fa, partition n2c48m24)
# → Terminal. Clone or pull the repository under /scratch/$USER, then from its root:
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
bash scripts/setup_env.sh                    # only to (re)build; no FAKEROOT on this cluster
sbatch --export=ALL,SIF=$SIF slurm/smoke_test.sbatch
squeue -u $USER                              # PD waiting, CF node booting (minutes), R running
tail -n 60 slurm-aec-smoke-<job id>.out      # ends with SMOKE TEST PASSED / FAILED
```

`scripts/smoke_test.py` follows `lerobot-eval`'s loop and adds per-decision noise from
`aec.eval.noise.decision_noise` (tested on CPU in `tests/test_noise.py`). Status Dec 5: the environment
builds, the model loads, EGL renders on the A100 with the vendor file, and `env.reset()` passes; the
first full episode is the next run.

### 2. Throughput pilot, then R0 stage 1 (HPC; the code is written, not yet run on HPC)

Written Dec 6: `src/aec/compress/apply.py` (arms `r0`, `rtn<bits>`, `svd-w<bits>`: expert MLP weights
overwritten in place with their reconstruction, bytes checked against `storage.py`),
`src/aec/eval/harness.py` (episode identity, rollout loop, resumable JSONL, Wilson summary),
`scripts/run_eval.py` and `slurm/eval.sbatch`. Tested on the laptop: CPU tests, and on the real
checkpoint the applied error equals the offline one (RTN-4 0.1042, SVD rank 99 0.7922).
**Not verified: the simulator half of `run_eval.py`** (LIBERO is Linux-only): setting
`init_state_id` before `env.reset()`, one environment per task, timing. The pilot is its first run.

```bash
cd /scratch/$USER/smolvla-action-expert-compression && git pull
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
# Pilot: 10 tasks x 1 episode per suite, plus one warm-up episode (about 30 min each, Estimate)
sbatch --export=ALL,SIF=$SIF,OUT=/scratch/$USER/aec/pilot,EVAL_ARGS="--arm r0 --suite libero_spatial --tasks all --init-states 1 --warmup" slurm/eval.sbatch
sbatch --export=ALL,SIF=$SIF,OUT=/scratch/$USER/aec/pilot,EVAL_ARGS="--arm r0 --suite libero_10 --tasks all --init-states 1 --warmup" slurm/eval.sbatch
cat /scratch/$USER/aec/pilot/r0/*.summary.json /scratch/$USER/aec/pilot/r0/*.meta.json
sacct -j <ids> --format=JobID,Submit,Start,End,Elapsed,State     # queue wait and job overhead
# After Owen confirms the suite and stage-1 size: R0 stage 1 (tasks 1, 2, 4, 6, 8; 50 episodes each)
sbatch --export=ALL,SIF=$SIF,EVAL_ARGS="--arm r0 --suite libero_spatial --tasks stage1" slurm/eval.sbatch
```

- The summary gives success with a Wilson interval, cap hits, and mean seconds split into policy,
  simulator and reset, for successes and failures separately; `meta.json` gives seconds from process
  start to the first measured episode. Environments per process: 1.
- Project GPU time: expected = episodes × mean seconds per episode; worst case = episodes × cap × seconds
  per step (failed episodes run to the cap).
- Pilot done when `results/LOG.md` has those numbers for both suites. Owen then confirms the suite (§6.2
  suite rule; Spatial is the provisional default) and the stage-1 size (50 per task, provisional).
- A job continues from its episode file when resubmitted. Never run two jobs on the same arm and
  suite at once: both would append to one `<arm>/<suite>.jsonl`.
- Model card's training suites still to read (A19).

### 3. Compressed arms (after R0 stage 1 starts)

`--arm svd-w4` is S-W4 (plain SVD, rank 99). `--arm rtn4` is RTN at G4's bytes: design §8's fallback
if GPTQ slips, and the open-loop floor otherwise; running it closed loop in G4's place is Owen's call.
GPTQ itself (G4) is not written: it needs the calibration set and activation capture below.

### In parallel on the laptop

GPTQ code and CPU tests (calibrated only after the kernel check sets the group size); the seeded
calibration-set file (§3.1 Calibration; needs `lerobot/libero`).
P2 part 2: with the calibration set and a loaded model (HPC, after task 1), record each layer's MLP input
second moments (gate/up input, 480 wide; down input, 1280 wide) with forward hooks over all denoising
steps with per-decision noise, then report whitened SVD, plain SVD and RTN by output error at the
matched ranks (an analysis script next to `expert_weight_error.py`).
Optional, untested: a CPU dry run of `scripts/smoke_test.py` in a Linux cloud session (CPU torch, the
LIBERO extra, a few steps via `--max-steps`, `MUJOCO_GL=osmesa`) to catch script errors before HPC; it
cannot measure timing, and software rendering may need extra system libraries.

### After that (`course-design.md` §6.1)

1. **Dec 4–5:** W4A16 kernel compatibility (§7.1, GPU): sets the group size, so it comes before GPTQ is
   calibrated. Weight spectra.
2. **Dec 5–6:** paired evaluation harness (`src/aec/eval/`: seed manifest fixing initial state and noise per
   decision; per-episode JSONL with git SHA, config hash and pins; resumable after preemption) and its
   Slurm job; **R0** stage 1 (250 episodes, eager); calibration set; GPTQ calibration.
3. **Dec 7–11:** open-loop screen; **G4 and S-W4** stage 1; then stage 2 for R0 and every non-futile arm
   (§6.2). Importance-aware SVD replaces plain SVD only if ready by Dec 8. **Q5 microbenchmarks** as
   separate jobs (dense bf16, W4A16, SVD rank sweep; eager and CUDA graphs; kernel counts).
4. **Dec 12–13:** analysis and figures. **Dec 14–15:** slides. **Dec 16:** presentation.

## Traps not written down elsewhere

- **This is not the paper's SmolVLA** (0.6B, 32-layer, 480-wide expert). Do not expect the paper's 87%:
  independent runs report Spatial 63–79% and LIBERO-10 56% (D18, C28; Secondary report).
- **Every `env.reset()` advances LeRobot's initial-state index** (D19). The harness sets the index itself
  and logs it; never reset twice to "start over". Use hard resets and fixed initial states.
- **The open-loop screen does not predict closed-loop success** (§8, C25): use it to catch broken
  compressors and to plot error against bytes.
- **Cloud sessions' network access is an environment setting.** It blocked Hugging Face and arxiv.org
  until Owen opened it to all domains on Dec 2, and it can change. If a download fails with 403, check
  the network policy first.
- **NYU Cloud Bursting (Dec 5, first HPC session; Verified by Owen's terminal output).** Only a
  JupyterLab terminal works: OOD's Files → Open in Terminal drops the connection, and Code Server's
  terminal runs inside its own container (`Singularity>`, no `singularity`, no `sbatch`). The Jupyter
  terminal is on the compute node itself, with `/usr/bin/singularity` (no `apptainer`), `sbatch` and
  `git`. Run `setup_env.sh` **without** `FAKEROOT=1`: with it, singularity fails on a missing
  `/tmp/singularity-cache-$USER`; without it the overlay mounts read-write. Jupyter sets conda variables
  for `/share/apps/pyenv/py3.9`, which leak into the container, so `conda install` targets that
  read-only environment: unset `CONDA*`, `_CE_*`, `PYTHONPATH`, `PYTHONHOME`, `VIRTUAL_ENV` before
  installing. GPU nodes are cloud machines: `CF` (configuring) for several minutes, and one boot
  failed and was retried on another node. Applied Dec 5 with Owen's approval: `setup_env.sh` and
  `smoke_test.sbatch` clear those variables, and `setup_env.sh` advises against FAKEROOT here.
- **Headless rendering needs NVIDIA's EGL vendor file (Verified, job 57838).** The CUDA image registers
  only Mesa with glvnd, so EGL's device 0 is Mesa on `/dev/dri/card0` (permission denied) and robosuite
  fails with "Cannot initialize a EGL device display". `--nv` already binds `libEGL_nvidia.so.0`; set
  `__EGL_VENDOR_LIBRARY_FILENAMES` to a JSON `{"file_format_version":"1.0.0","ICD":{"library_path":
  "libEGL_nvidia.so.0"}}` and EGL sees one device, the A100. Every GPU job that renders needs this: the
  file is `env/egl_vendor_nvidia.json`, and `slurm/smoke_test.sbatch` sets the variable.

## Open items

| Item | Who | Matters for |
| --- | --- | --- |
| Do course GPU-hours expire at term end? Is a 2-GPU job billed per GPU-hour? | Owen asks NYU HPC | Sizing episodes per arm |
| Scratch purge policy | Owen asks NYU HPC | Where run outputs live |
| Resolved Dec 5: both exist on Cloud Bursting; image `cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif`; A100 driver 610.43.02 (job 57774 log) | — | Task 1 |
| Resolved Dec 6: the SmolVLM2 backbone, processor and tokenizer are pinned at revision `4cde9d20` (`env/pins.md`); `run_eval.py` refuses to run if the cache resolved `main` to anything else. The checkpoint overwrites the downloaded weights (Verified Dec 6: all loaded values equal the file's). Whether HPC's Dec 5 download is that revision shows in the first evaluation job | — | Same tokenizer and processor in every arm |
| Which LIBERO suites the checkpoint was trained on (Unverified, ledger A19) | Read the model card at download | Calibration data comes from suites other than the evaluated one (§3.1) |
| Resolved Dec 6: config values read verbatim from `config.json` at the pinned revision, and the loaded model matches the header (ledger A17) | — | §2.1 |
| Cross-attention K/V and the timestep path stay F32 after loading (Verified Dec 6). Which dense baseline for their bytes is open only if attention is compressed (P1) | Owen, with P1 | Byte accounting if attention is compressed |
| The SmolVLM2-500M-Instruct text config is assumed equal to the Video-Instruct variant's | Manifest task | A17 |
| Dataset revision of `lerobot/libero` | Whoever first downloads it | `env/pins.md` |
| Fused W4A16 kernel that accepts 480 / 1280 / 960 shapes; GPTQ library for a non-LLM expert | Dec 4–5 | Group size; §7.1, §7.3 |
| A100 memory bandwidth from the datasheet (ledger B6) | Any session with web access | §3.2 predictions |
| Unopened related work (ledger C23, C25–C29), D12 in full, C8, D9, D11. LoopQ (C25) first | Before the report; cloud sessions can reach arxiv.org since Dec 2 | Related work; gated additions |
| Seconds per episode at n\_action\_steps = 1 (the config's value, one policy call per step). Maintainers moved the sibling checkpoint to 10 (D17) | Throughput pilot | Whether H = 1 fits the calendar; changing H is a design change |

## Proposed design changes (awaiting Owen)

**Open, no proposal written yet (Owen, Dec 3):** tighten the §6.2 extension rule: which interval decides
"straddles −5", priority when both G4 and S-W4 straddle, and whether a large G4 vs S-W4 gap should
trigger extension.

**P1 (Dec 2): RTN/GPTQ group size for inputs of width 960 and 320.** Design §3.1 fixes groups only
along 480 (120) and 1280 (128). If quantization also covers attention, two inputs have no group size:
O reads 960 (proposal: 120, so every 480- and 960-wide input uses 120) and cross-attention K/V read 320
(120 and 128 do not divide it; proposal: 64, or 80, or leave cross K/V in bf16). The W4A16 kernel check
(§7.1) may override all of these. Tests use 120 and 64 as placeholders. Related open point: `storage.py`
matches bytes per MLP block only; whether attention projections are compressed in the closed-loop arms,
and at which matched point, is not written down in §3.1 or §3.3.

**Open, follows P2 (approved Dec 4):** whether whitened SVD may replace plain SVD in the closed-loop
S-W4 arm (like the Dec 8 rule for importance-aware SVD). Decide when part 2's numbers exist.

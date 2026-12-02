# Handoff

Last updated: Dec 2, 2026 (re-plan for a Dec 16 presentation). Update this file whenever the state of the work changes.

## Where things stand

- **Presentation Dec 16; the project must be complete before it.** Report Dec 20.
- **No model has been loaded and no episode has run.** Nothing has run on HPC; the environment does not exist yet.
- The repository holds the design, the record, the byte arithmetic, the non-inferiority power script, the
  toy scripts with their recorded outputs, and the version pins. 31 CPU tests pass (`python -m pytest`).
- On Dec 2 the design was re-planned: scope cuts (1)–(5) of `course-design.md` §6.2 applied at once
  (`research-record.md` §5, round 9). Closed-loop arms are now R0, G4 and S-W4 (never cut), in two stages: 5
  tasks × 50 episodes, then the other 5 (§6.2); G3 and S-W8 are held until stage 1 is read. Plain SVD is guaranteed; importance-aware SVD replaces it only if
  ready by Dec 8. Q5 is answered with per-layer microbenchmarks, eager and with CUDA graphs. Every arm runs
  on the eager path.
- Everything the design says about the model's shape (expert hidden 480, intermediate 1280, 32 layers,
  about 96.7M expert parameters) still comes from the config and pinned code (ledger A17). The manifest
  confirms it.

## Next: Dec 2–4 critical path, in this order

### 1. Environment and one headless episode (HPC)

Access is through Open OnDemand only (https://ood.burst.hpc.nyu.edu/, NYU VPN off campus): no SSH from a
laptop. Workflow: edit and push from a session, then `git pull` and `sbatch` in an OOD Jupyter terminal.
Slurm account `csci_ga_3033-2026fa`. Partitions: `interactive`, `n2c48m24` (CPU only; build the
environment here), `c12m85-a100-1` (1 × A100 40GB), `c24m170-a100-2` (2 × A100; billing
unconfirmed, see open items). These facts are from the course announcement and are not yet confirmed on the
cluster. Environment: conda inside an Apptainer overlay (NYU's apptainer_with_conda guide). First check that
the guide's paths exist on Cloud Bursting nodes: `ls /share/apps/overlay-fs-ext3 /share/apps/images`.

Done when all of these hold:

- One LIBERO episode completes inside the container with `MUJOCO_GL=egl`, using the pinned LeRobot and
  the checkpoint at the pinned revision.
- The snapshot directory confirms the checkpoint revision `6721902b…` (ledger A18).
- Policy calls per environment step are counted. Expected: one call per step, so H = 1 (ledger A4).
- Noise passed through `select_action(noise=...)` changes the action, and the same noise reproduces it
  (the mechanism the pairing invariant rests on, ledger D15).
- The settings that have been reported to move SmolVLA's LIBERO numbers are printed and logged (ledger
  D16–D19, Secondary report): the observation height and width the environment actually uses (default
  reported as 360; the checkpoint declares 256), `n_action_steps` from the loaded config, the mujoco
  version, and whether the pin contains the initial-state fix
  (`git merge-base --is-ancestor 5eba4ce d490e47`).
- `env/freeze-hpc.txt` is committed, and the "HPC setup" section of `env/pins.md` is replaced by the
  commands that actually worked.
- `results/LOG.md` has an entry.

**How to run task 1** (untested drafts, written Dec 2 against LeRobot 0.7.0's API; expect to fix
things on the first run and commit the fixes):

```bash
# OOD Jupyter terminal, on a CPU compute node (partition n2c48m24), from the repository root
ls /share/apps/overlay-fs-ext3 /share/apps/images
SIF=/share/apps/images/<cuda-image>.sif bash scripts/setup_env.sh      # builds /scratch/$USER/aec/env/aec.ext3
sbatch --export=ALL,SIF=/share/apps/images/<cuda-image>.sif slurm/smoke_test.sbatch
cat /scratch/$USER/aec/smoke/<job id>/summary.json                     # ends the log with SMOKE TEST PASSED / FAILED
```

`scripts/smoke_test.py` follows `lerobot-eval`'s loop and adds per-decision noise from
`aec.eval.noise.decision_noise` (tested on CPU in `tests/test_noise.py`). If rendering fails, the usual
causes are a container image without EGL libraries or a missing `--nv`.

### 2. Checkpoint manifest (`src/aec/manifest.py` and its test)

Runs inside the smoke-test job on HPC, where the model is loaded anyway (web sessions cannot reach
Hugging Face). Records every tensor's name, shape and dtype, grouped per layer (MLP gate / up / down;
attention Q / K / V / O; self-attention or cross-attention layer; timestep path), with parameters and
bytes per group, from both the `model.safetensors` header and the loaded model's `named_parameters()`.

- The test asserts what the design assumes: 32 expert layers; E = 480; F = 1280; Q 480→960; O 960→480;
  K and V 480→320 in even (self-attention) layers and 320→320 in odd (cross-attention) layers;
  604,934,176 parameters in total.
- **If anything differs, stop and report it.** The byte points, `tests/test_storage.py` and
  `course-design.md` §2.1 and §3 all rest on these numbers.
- Done when the manifest file is committed (it is small), the test passes, and ledger A17 says
  "Verified (loaded model)" with the commit. Also read the model card for the training suites (A19).

### 3. Throughput pilot (HPC)

Ten episodes each on `libero_spatial` and `libero_10`, eager path, 256 px, one policy call per step. No
pilot script exists yet: write it after the smoke test passes, reusing its loop (it needs to set the
initial-state index per episode, which the harness needs too).

- Log per episode: success, environment steps, whether the step cap was hit (280 Spatial, 520 LIBERO-10),
  and seconds split into policy, simulator and reset.
- Project GPU time two ways: expected = episodes × mean seconds per episode; worst case = episodes × cap ×
  seconds per step (failed episodes run to the cap).
- Done when `results/LOG.md` has those numbers for both suites.
- Owen then decides the suite and confirms the stage-1 size (50 per task, provisional). The 5 tasks are a seeded random draw recorded in the seed manifest before
  R0 runs, never chosen by success (§5.1).

### In parallel, on CPU (web or laptop session)

RTN and plain SVD with unit tests on synthetic matrices of the real shapes (Dec 3–4), then GPTQ (after the
kernel check). The HPC scripts exist as untested drafts (see "How to run task 1" below).

## After Dec 4, in order (`course-design.md` §6.1)

1. **Dec 4–5: W4A16 kernel compatibility** (§7.1). It sets the quantization group size, so it comes
   **before** GPTQ is calibrated. GPTQ code and tests on CPU; weight spectra.
2. **Dec 5–6: paired evaluation harness** (`src/aec/eval/`: a seed manifest fixing initial state and
   per-decision noise for every arm; per-episode JSONL with git SHA, config hash and pins; resumable after
   preemption) and **R0** stage 1, 250 episodes, eager path; then the calibration set and GPTQ calibration. The eval Slurm job is written with the harness.
3. **Dec 7–11: open-loop screen, then G4 and S-W4 stage 1**; then stage 2 for R0 and each arm that is
   not futile (§6.2). Further arms are decided after stage 1. Importance-aware SVD replaces plain SVD only if
   ready by Dec 8. **Q5 microbenchmarks** as separate jobs: dense bf16, W4A16 and an SVD rank sweep at the
   real shapes, eager and with CUDA graphs, with kernel counts.
4. **Dec 12–13: analysis and figures.** Every arm as a paired estimate with its interval; non-inferiority
   is underpowered below 500 episodes and the report says so (§5.1).
5. **Dec 14–15: slides. Dec 16: presentation.**

Deferred to future work (design text unchanged, list in §6.2): S3 and Q4, S-x, G2 and S-0.6 closed loop,
the optimized inference path and torch.compile paths, chunk-1 exactness and chunk latency, the profiler
breakdown, the fused Triton kernel, gated additions and recovery.

## Decisions made on Dec 2 (applied to the docs; log in `research-record.md` §5, round 9)

- Presentation Dec 16, project complete before it.
- Scope cuts (1)–(5) applied now. Never cut: R0, G4, S-W4, the paired design.
- Plain SVD guaranteed; importance-aware only if ready by Dec 8.
- Q5 by per-layer microbenchmarks, eager and CUDA graphs (Prof. Zhang's question). Optimized path deferred.
- Open-loop screen kept. W4A16 kernel check on Dec 4–5, before GPTQ.
- Below 500 paired episodes, P1 and P2 are not confirmatory; arms are reported as estimates with intervals.
- Weight spectra kept; parameterization controls and activation covariance only if time.
- Observations are 256 × 256 for every arm (§3.1 Benchmark; ledger D16).
- Q5 is judged per layer, not per expert step (§1.2).
- The 5 tasks are a seeded draw, recorded before R0 runs.
- Two stages (5 tasks × 50, then the other 5 by default); only futility skips stage 2; one test at 500
  pairs; G3 and S-W8 held until stage 1 is read (§6.2). Stage-1 size is provisional until the pilot.

## Decisions made on Nov 10 (still in force)

- The repository is the single source of truth. The Claude Doc is frozen.
- Per-episode outputs stay on HPC scratch. Only `results/LOG.md` and per-arm summaries are committed, by
  hand, never by a Slurm job.
- Commit to `main`; branch only when two sessions work at once.

## Traps a new session is likely to fall into

- **This is not the paper's SmolVLA.** The checkpoint is a 0.6B variant with a 32-layer, 480-wide expert.
  The paper's 0.45B / 16-layer / 0.75-width figures and its success numbers describe another configuration.
- **`lerobot-eval` does not give matched flow noise.** It draws from the global generator. The harness has
  to pass per-decision noise through `select_action(noise=...)` (ledger D15). Do not build the eval job
  on `lerobot-eval`.
- **Do not expect the paper's 87%.** Independent runs of this checkpoint report Spatial 63–79% and
  LIBERO-10 56% (ledger D18, C28; Secondary report). A baseline in that range is not by itself a bug.
- **The open-loop screen does not predict closed-loop success** (`course-design.md` §8, ledger C25). Use
  it to catch broken compressors and to draw error against bytes, nothing more.
- **Every `env.reset()` moves to the next LIBERO initial state** (LeRobot's wrapper advances its index
  on reset; ledger D19). The harness must set the initial-state index itself and log it; never reset
  twice to "start over".
- **LIBERO is Linux-only** (ledger A20). Nothing that imports it runs on the Mac.
- **Web sessions cannot reach Hugging Face** (Verified Dec 2: the proxy returned 403; this is an
  environment setting and may change). Anything that downloads the
  checkpoint or dataset runs on HPC or a laptop.
- **Bare `pytest` may run outside the project's Python** and fail with "No module named aec". Use
  `python -m pytest`.
- **Apptainer overlay:** mount `:rw` only while installing, `:ro` for jobs (lets jobs run in parallel).
  Install on a compute node, not the login node. Do not leave interactive GPU sessions idle.
- **128 does not divide 480.** Quantization groups are 120 along the hidden dimension and 128 along the
  intermediate dimension, until the kernel check replaces them.
- **Joint SVD is not available everywhere.** Gate and up share an input, and self-attention Q, K, V share
  an input, so those can be factored jointly. In cross-attention layers Q reads the action tokens while
  K and V read the VLM cache, so only per-matrix SVD applies there.
- **Importance scores need the flow-matching training loss.** A teacher–student reconstruction loss has
  zero gradient at the uncompressed weights (`research-record.md` §4.6). Use LeRobot's own loss function.
- **Use hard resets and fixed initial states** (LeRobot's defaults) for anything reported.
- **Statistics:** Wilson interval per configuration; paired bootstrap within task for differences against
  FP16; one-sided non-inferiority at −5 points, confirmatory only at 500 paired episodes (§5.1).

## Open items

| Item | Who | Matters for |
| --- | --- | --- |
| Do course GPU-hours expire at term end? Is a 2-GPU job billed per GPU-hour? | Owen asks NYU HPC | Sizing episodes per arm |
| Scratch purge policy | Owen asks NYU HPC | Where run outputs live |
| Do `/share/apps/overlay-fs-ext3` and `/share/apps/images` exist on Cloud Bursting nodes? Which CUDA image? | Owen, first OOD session | Task 1 |
| Which LIBERO suites the checkpoint was trained on (Unverified, ledger A19) | Read the model card at download | Calibration data comes from suites other than the evaluated one (§3.1) |
| Config values were read through a fetch summary, not verbatim (ledger A17, A18) | Manifest task | Everything in §2.1 |
| The SmolVLM2-500M-Instruct text config is assumed equal to the Video-Instruct variant's | Manifest task | A17 |
| Dataset revision of `lerobot/libero` | Whoever first downloads it | `env/pins.md` |
| Fused W4A16 kernel that accepts 480 / 1280 / 960 shapes; GPTQ library for a non-LLM expert | Dec 4–5 | Group size; §7.1, §7.3 |
| A100 memory bandwidth from the datasheet (ledger B6) | Any session with web access | §3.2 predictions |
| Unopened related work (ledger C23, C25–C29), D12 in full, C8, D9, D11. LoopQ (C25) first | Before the report; needs a machine that can reach arxiv.org | Related work; gated additions |
| Seconds per episode at n\_action\_steps = 1 (the config's value, one policy call per step). Maintainers moved the sibling checkpoint to 10 (D17) | Throughput pilot | Whether H = 1 fits the calendar; changing H is a design change |

## Proposed design changes (awaiting Owen)

1. **Calibration set: how the ~256 samples are drawn** (proposed Dec 2; `course-design.md` §3.1 gives the
   size and the "other suites" rule but no sampling method). Reasoning is Hypothesis; nothing was measured.
   - **Draw:** 256 frames by a seeded draw from `lerobot/libero`, from the suites not evaluated, cycling
     through their tasks in a seeded order so each task contributes 8 or 9 frames; within a task, a random
     episode and a random frame. Save the seed and the (episode, frame) indices to a small committed file,
     so every compressor uses the identical set.
   - **What each compressor does with it:** GPTQ collects layer inputs while the real sampler runs (all
     denoising steps, with the per-decision noise), because that is the input distribution at inference.
     Importance scores use LeRobot's training loss with seeded noise and time draws. RTN and plain SVD use
     no data.
   - **Why 256:** 256 × 50 action tokens is 12,800 input vectors per layer against 480 or 1,280 input
     dimensions (Estimate); tokens within a sample are correlated, so the effective count is lower.
   - **Stability check, open loop only:** if importance-aware SVD is built, compute the per-layer ranks on a
     second seeded set and compare; if they disagree, use 512 or 1,024 samples or the squared-gradient
     score. For GPTQ, compare open-loop error from two calibrations only if time allows. The size is never
     chosen from closed-loop results.

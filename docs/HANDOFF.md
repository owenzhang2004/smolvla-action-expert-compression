# Handoff

Last updated: Dec 3, 2026 (laptop verification; first compressor run on real weights). Update this file whenever the state of the work changes.

## Where things stand

- **Presentation Dec 16; the project must be complete before it.** Report Dec 20.
- **No model has been loaded through LeRobot and no episode has run.** Nothing has run on HPC; the
  environment does not exist yet. The expert's MLP weights have been read from `model.safetensors` (Dec 3).
- The repository holds the design, the record, the byte arithmetic, the non-inferiority power script, the
  toy scripts with their recorded outputs, the version pins, the per-decision noise module, the RTN and SVD
  compressors, the header-only manifest, the real-weight error script, and untested drafts of the HPC setup
  and smoke-test scripts. On the laptop (Dec 3, Python 3.12.0, torch 2.15.0): 110 CPU tests and 2 network
  tests pass (`python -m pytest`; `python -m pytest -m network`).
- On Dec 2 the design was re-planned: scope cuts (1)–(5) of `course-design.md` §6.2 applied at once
  (`research-record.md` §5, round 9). Closed-loop arms are now R0, G4 and S-W4 (never cut), in two stages: 5
  tasks × 50 episodes, then the other 5 (§6.2); G3 and S-W8 are held until stage 1 is read. Plain SVD is guaranteed; importance-aware SVD replaces it only if
  ready by Dec 8. Q5 is answered with per-layer microbenchmarks, eager and with CUDA graphs. Every arm runs
  on the eager path.
- Decided on Dec 2 (all in `course-design.md`; log in `research-record.md` §5, rounds 9–13): two stages of
  5 tasks × 50 episodes; LIBERO-Spatial as the provisional suite; a 256-frame seeded calibration draw;
  256 × 256 observations. "Decisions made on Dec 2" below lists them.
- **Dec 2 (cloud session): RTN and plain SVD exist** (`src/aec/compress/rtn.py`, `svd.py`; tests
  `tests/test_rtn.py`, `tests/test_svd.py`, synthetic matrices at the HANDOFF shapes, CPU torch 2.15).
  Stored bytes are measured from the packed tensors and equal `storage.py` per matrix and per MLP block
  at every byte point. RTN uses GPTQ's symmetric grid (s = 2·max|w| / (2^b − 1), fixed zero point).
  Group sizes along 960 and 320 are open (proposal P1 below).
- **Dec 3: RTN and plain SVD on the real expert MLPs, weight space only** (`analysis/expert_weight_error.py`,
  output `analysis/outputs/expert_weight_error.{json,txt}`, test `tests/test_expert_weight_error.py`,
  commit dda5ca7, `results/LOG.md`). Mean block error ‖W − Ŵ‖_F / ‖W‖_F over 32 layers: RTN 0.554 / 0.223 /
  0.104 / 0.025 / 0.006 at 2/3/4/6/8 bits; SVD at the matched ranks 0.886 / 0.838 / 0.792 / 0.703 / 0.617.
  An i.i.d. Gaussian matrix of the same shapes gives nearly the same numbers (SVD 0.798 at rank 99): the
  MLP weight spectra are as flat as noise. Hypothesis: plain SVD at the W4-matched rank will lose heavily
  closed loop, and importance-aware rank allocation cannot rescue it much, since every layer is equally flat.
  Weight error does not predict closed-loop success (§8, C25); see proposal P2.
- **Dec 2: the header-only manifest confirms every shape the design assumes** (Verified from the
  `model.safetensors` header at revision 6721902b; `src/aec/manifest.py`, `tests/test_manifest.py`, output
  `analysis/outputs/manifest_header.json`): 32 expert layers alternating self (even) / cross (odd);
  E = 480, F = 1280; Q 480→960, O 960→480; K, V 480→320 (self) and 320→320 (cross); 604,934,176 parameters
  in total, 96,696,800 in `lm_expert`. The loaded-model part (`named_parameters()` on HPC) is still to do,
  and ledger A17 has not been updated yet.
- **Dtype finding (Verified, header):** MLP, Q and O are BF16 in every layer, but cross-attention K/V
  (16 layers × 2) and the timestep path and action/state projections (`action_time_mlp_in/out`,
  `action_in_proj`, `action_out_proj`, `state_proj`) are stored as **F32**. `storage.py`'s byte points are
  MLP-only and all-BF16, so they are unaffected. Whether LeRobot keeps these F32 at load time, and what
  "dense" bytes mean for cross-attention K/V, is open until the loaded-model check.

## Working arrangement (Owen, Dec 2)

- **VS Code on Owen's laptop is the main workspace** for code and CPU tests. It can reach Hugging Face.
  Use the project `.venv` (Python 3.12.0, torch 2.15.0): the default Anaconda Python is 3.11 without torch.
  The pre-commit hook calls `pytest` from PATH, so commit with `.venv/bin` first on PATH (or activate it).
- **HPC is reached only through the OOD browser terminal.** Owen runs `git pull`, `scripts/setup_env.sh` and
  `sbatch` there and pastes the output back into a session.
- **One writer per file.** The VS Code session owns `src/aec/compress/` and the manifest. A cloud session
  touches only the HPC scripts (`scripts/`, `slurm/`). Both commit to `main` in small commits and pull first.
- **Cloud sessions' network** was opened to all domains by Owen on Dec 2. Verified the same day from a cloud
  session: huggingface.co, arxiv.org, the pinned checkpoint's `config.json` and the CPU torch index all
  returned HTTP 200. It is an environment setting and can change.

## Still unverified (Dec 2)

- **All three HPC scripts** (`scripts/setup_env.sh`, `slurm/smoke_test.sbatch`, `scripts/smoke_test.py`) have
  never run. They were written against LeRobot 0.7.0 from PyPI; the pin is one version later.
- **No pilot script exists.**
- **Seconds per episode at one policy call per step is unknown**; the whole schedule's GPU arithmetic uses a
  placeholder of 60 s.
- Cluster paths, the container image, and EGL rendering inside Apptainer.
- `tests/test_noise.py` passed in a cloud session (Dec 2) and on the laptop (Dec 3), both CPU torch 2.15.0;
  it has not run on HPC.
- **Optional, untested:** a CPU dry run of `scripts/smoke_test.py` in a Linux cloud session (install CPU
  torch and the LIBERO extra, `--max-steps` at a few steps, `MUJOCO_GL=osmesa` or `egl` if available) to
  catch script errors before HPC. It cannot measure timing, and software rendering may need extra system
  libraries.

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

**Header part done Dec 2** (Verified): `python -m aec.manifest` writes `analysis/outputs/manifest_header.json`
with every tensor and totals for the expert's MLP, self- and cross-attention, timestep path and action I/O
(every layer of one kind has identical shapes, so per-kind totals replace per-layer ones). Remaining: the
loaded-model part on HPC, ledger A17, model card (A19).

Two parts. The header-only part reads tensor names, shapes and dtypes from the first bytes of
`model.safetensors` and runs on the laptop (or any machine that reaches Hugging Face); the loaded-model
part compares against `named_parameters()` and runs on HPC. Records every tensor's name, shape and dtype, grouped per layer (MLP gate / up / down;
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
- Record cap-hit counts and steps per successful episode for both suites next to seconds per episode.
  Spatial is the provisional default; Owen confirms or switches using the suite rule (§6.2), and confirms
  the stage-1 size (50 per task, provisional). The 5 tasks are a seeded random draw recorded in the seed manifest before
  R0 runs, never chosen by success (§5.1).

### In parallel, on CPU (web or laptop session)

RTN and plain SVD with unit tests on synthetic matrices of the real shapes (Dec 3–4), then GPTQ (after the
kernel check). The compressors and the manifest's header-only part are the VS Code session's first tasks.
SVD takes a rank per matrix as input, so importance-aware allocation can reuse it.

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

## Decisions made on Dec 2 (applied to the docs; log in `research-record.md` §5, rounds 9–13)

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
- Suite: LIBERO-Spatial is the provisional default; the pilot can overturn it only for a gross problem
  (§6.2 suite rule). Calibration then comes from Object, Goal and LIBERO-10.
- Calibration: 256 frames by a seeded, task-balanced draw from the non-evaluated suites; indices saved to a
  committed file; stability checked open loop only (§3.1 Calibration).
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
- **Network access of cloud sessions is a setting.** It blocked Hugging Face and arxiv.org until Owen
  opened it on Dec 2. If a download fails with 403, check the environment's network policy first.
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
| Config values were read through a fetch summary, not verbatim (ledger A17, A18). Shapes now Verified from the header; the loaded model and A17's row are still to do | Manifest task, loaded-model part | Everything in §2.1 |
| Cross-attention K/V and the timestep path are F32 in the file: kept F32 at load? Which dense baseline for their bytes? | Loaded-model manifest | Byte accounting if attention is compressed (P1) |
| The SmolVLM2-500M-Instruct text config is assumed equal to the Video-Instruct variant's | Manifest task | A17 |
| Dataset revision of `lerobot/libero` | Whoever first downloads it | `env/pins.md` |
| Fused W4A16 kernel that accepts 480 / 1280 / 960 shapes; GPTQ library for a non-LLM expert | Dec 4–5 | Group size; §7.1, §7.3 |
| A100 memory bandwidth from the datasheet (ledger B6) | Any session with web access | §3.2 predictions |
| Unopened related work (ledger C23, C25–C29), D12 in full, C8, D9, D11. LoopQ (C25) first | Before the report; cloud sessions can reach arxiv.org since Dec 2 | Related work; gated additions |
| Seconds per episode at n\_action\_steps = 1 (the config's value, one policy call per step). Maintainers moved the sibling checkpoint to 10 (D17) | Throughput pilot | Whether H = 1 fits the calendar; changing H is a design change |

## Proposed design changes (awaiting Owen)

**P1 (Dec 2): RTN/GPTQ group size for inputs of width 960 and 320.** Design §3.1 fixes groups only
along 480 (120) and 1280 (128). If quantization also covers attention, two inputs have no group size:
O reads 960 (proposal: 120, so every 480- and 960-wide input uses 120) and cross-attention K/V read 320
(120 and 128 do not divide it; proposal: 64, or 80, or leave cross K/V in bf16). The W4A16 kernel check
(§7.1) may override all of these. Tests use 120 and 64 as placeholders. Related open point: `storage.py`
matches bytes per MLP block only; whether attention projections are compressed in the closed-loop arms,
and at which matched point, is not written down in §3.1 or §3.3.

**P2 (Dec 3): run the activation-whitened spectra before S-W4 is calibrated, not "only if time".**
Evidence: `analysis/outputs/expert_weight_error.txt` (commit dda5ca7). The MLP weight spectra are as flat
as an i.i.d. Gaussian matrix's at every matched rank (SVD error 0.792 vs 0.798 at rank 99), so plain SVD
will very likely collapse (Hypothesis), as in GLUESTICK's backbone result (§2.3). Weight spectra are
parameterization-dependent (§2.4); what matters for the output is ‖(W − Ŵ)X‖, and if the expert's
activations X are strongly anisotropic, a whitened SVD (SVD-LLM style, the control §2.4 already names)
could be far better than plain SVD at the same bytes. Proposal: measure per-layer activation covariance
on the calibration set and the whitened spectra as soon as the calibration set exists (Dec 5–6), and
report the open-loop error of whitened SVD next to plain SVD. Whether whitened SVD may replace plain SVD
in the closed-loop S-W4 arm (like the Dec 8 rule for importance-aware SVD) is a separate decision for Owen.
Cost: CPU or a few GPU-minutes, plus implementation time competing with GPTQ (Dec 4–5).

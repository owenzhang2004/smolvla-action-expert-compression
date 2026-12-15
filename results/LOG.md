# Run log

Append-only. One entry per run or batch of runs, newest at the bottom. Numbers are copied from script
output, never typed from memory. Per-episode files stay on HPC scratch; this file and small per-arm
summaries are what gets committed.

Template:

```
## YYYY-MM-DD  short title
- What: one line
- Command: exact command or Slurm script
- Code: git commit SHA            Config: arm file and its hash (if any)
- Environment: machine, LeRobot commit, checkpoint revision, torch version
- Outputs: where they live (scratch path) and what was committed
- Result: the headline numbers, with intervals where they exist
- Notes: anything unexpected; what was not verified
```

---

## 2026-11-10  Repository setup (no model runs)
- What: byte-point table and two-term latency model recomputed at the checkpoint's dimensions (E = 480, F = 1280).
- Command: `python -m aec.compress.storage`; `python analysis/toy/svd_rank_budget.py`; `python analysis/toy/svd_rank_budget.py --legacy`; `pytest`
- Code: the initial setup commit. Config: none.
- Environment: cloud container, CPU, Python 3.13.18, torch 2.15.0 (only the toy harness needs torch).
- Outputs: `analysis/toy/outputs/svd_rank_budget.txt`, `analysis/toy/outputs/svd_rank_budget.legacy_720_2048.txt` (committed).
- Result: 2 / 3 / 4 / 6 / 8-bit points = 490,880 / 721,280 / 951,680 / 1,412,480 / 1,873,280 B, matched ranks 51 / 75 / 99 / 147 / 195; dense bf16 3,686,400 B = rank 384. 29 CPU tests pass.
- Notes: formula bytes only; nothing has been loaded or measured. `compounding_harness.py` was not rerun; its outputs are the Nov 5 recordings.

## 2026-12-02  Non-inferiority power at the re-plan sample size (no model runs)
- What: paired non-inferiority power and Wilson half-widths at 150 / 250 / 300 / 500 paired episodes.
- Command: `python analysis/noninferiority_power.py`; `python -m pytest`
- Code: the Dec 2 re-plan commit. Config: none.
- Environment: cloud container, CPU, Python 3.13.18, standard library only.
- Outputs: `analysis/outputs/noninferiority_power.txt` (committed).
- Result: at 500 episodes it reproduces §5.1 (SE 2.00, pass above −1.71, power 0.80 / 0.44 at 20% discordance). At 150: SE 3.65, pass above +1.01, power 0.39 at a true difference of 0 (0.27 at 35% discordance); Wilson half-width at 90% success 4.8 vs 2.6 points. 31 CPU tests pass.
- Notes: normal approximation, as in §5.1; discordance is still an assumption until R0 and the first arm run. Bare `pytest` failed in this container because its pytest runs outside the project's Python; `python -m pytest` works.

## 2026-12-02  First run of the decision-noise test (no model runs)
- What: `tests/test_noise.py` run for the first time, after the cloud environment's network was opened.
- Command: `pip install torch --index-url https://download.pytorch.org/whl/cpu`; `python -m pytest`
- Code: commit 60f01cc. Config: none.
- Environment: cloud container, CPU, Python 3.13.18, torch 2.15.0+cpu.
- Outputs: none.
- Result: 38 tests pass (31 earlier tests plus 7 noise tests).
- Notes: CPU only; not yet run on the laptop or inside the HPC container. Network check the same day:
  huggingface.co, arxiv.org and the pinned checkpoint's config.json returned HTTP 200.

## 2026-12-02  Header-only checkpoint manifest; RTN and SVD unit tests (no model runs)
- What: tensor names, shapes and dtypes read from the `model.safetensors` header at the pinned revision (two HTTP range requests; no weights downloaded).
- Command: `python -m aec.manifest`; `python -m pytest`; `python -m pytest -m network`
- Code: parent commit a27a029 plus the manifest commit that adds this entry. Config: none.
- Environment: cloud container, CPU, Python 3.13.18, torch 2.15.0+cpu; checkpoint `HuggingFaceVLA/smolvla_libero` @ 6721902bc4d61e50a3bfdb11dfb4cb626f05d102 (header only).
- Outputs: `analysis/outputs/manifest_header.json` (committed; header sha256 a29961e0eddb59562ae91632088caba2b15a07364e27b8bb64fefb0bd25b3b74).
- Result: 788 tensors, 604,934,176 parameters, 1,217,932,096 B (BF16 746, F32 42); `lm_expert` 96,696,800 parameters, 199,947,200 B; 32 expert layers, 16 self and 16 cross. All shapes as the design assumes. 137 CPU tests pass; the network test passes.
- Notes: cross-attention K/V, the timestep path and the action/state projections are F32 in the file (HANDOFF). Not verified: the loaded model's dtypes and parameter names; the CPU tests were not run on the laptop or HPC.

## 2026-12-03  RTN and plain SVD weight error on the real expert MLPs (open loop, weights only)
- What: first run of the compressors on real weights. Each of the 32 expert layers' MLP block (gate, up, down) compressed with RTN at 2/3/4/6/8 bits (groups 120 along E, 128 along F) and plain SVD (joint gate-up plus down, bf16 factors) at the matched ranks 51/75/99/147/195; relative Frobenius error ‖W − Ŵ‖_F / ‖W‖_F per block and per matrix, the float64 Eckart–Young floor, and an i.i.d. Gaussian control of the same shapes. Also the laptop's first full test run.
- Command: `pip install -e ".[dev]"`; `python -m pytest`; `python -m pytest -m network`; `python analysis/expert_weight_error.py`
- Code: commit dda5ca7. Config: none.
- Environment: Owen's laptop (macOS), CPU, project `.venv`, Python 3.12.0, torch 2.15.0; checkpoint `HuggingFaceVLA/smolvla_libero` @ 6721902bc4d61e50a3bfdb11dfb4cb626f05d102, `model.safetensors` sha256 71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f (header matches the committed manifest).
- Outputs: `analysis/outputs/expert_weight_error.json`, `analysis/outputs/expert_weight_error.txt` (committed). Weights stay in the Hugging Face cache, not the repository.
- Result (block error, mean over 32 layers, from the .txt): RTN 0.554 / 0.223 / 0.104 / 0.025 / 0.006 at 2/3/4/6/8 bits; SVD at the matched ranks 0.886 / 0.838 / 0.792 / 0.703 / 0.617. Layers differ by under 0.01. Gaussian control: RTN 0.548 / 0.236 / 0.110 / 0.026 / 0.006, SVD 0.892 / 0.844 / 0.798 / 0.708 / 0.622. bf16 factors add under 0.0001 over the Eckart–Young floor. Stored bytes equal `storage.py` at every point. Before the new test: 103 CPU tests and 1 network test pass on the laptop; after: 110 CPU and 2 network.
- Notes: weight space only, which does not predict closed-loop success (§8, C25). The expert's MLP spectra are as flat as a random matrix's at these ranks, so at matched bytes plain SVD has 7.6× the relative error of RTN at 4 bits (0.792 / 0.104). Not covered: attention projections, the F32 tensors, activations. The laptop's default Anaconda Python is 3.11 without torch; the project `.venv` had a broken pip (repaired with `ensurepip`). The pre-commit hook needs the `.venv` on PATH.

## 2026-12-05  First HPC session: environment built, smoke test fails at EGL rendering
- What: `scripts/setup_env.sh` on a CPU node (NYU Cloud Bursting, OOD JupyterLab terminal, job 57694,
  node b-10-17), then `slurm/smoke_test.sbatch` on one A100 (job 57774, node b-19-106).
- Command: `SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif bash scripts/setup_env.sh`
  (without FAKEROOT, conda variables unset; see HANDOFF traps); `sbatch --export=ALL,SIF=$SIF slurm/smoke_test.sbatch`
- Code: b819f08 (environment and tests); smoke test at the same commit. Config: none.
- Environment: image above, overlay `/scratch/oz2048/aec/env/aec.ext3`; LeRobot 0.7.1 at commit
  d490e472 (printed by setup_env.sh); torch 2.15.0+cu132; mujoco 3.8.1; robosuite 1.4.0; hf_libero 0.1.5;
  full list `env/freeze-hpc.txt` (174 lines, committed).
- Outputs: `/scratch/oz2048/aec/setup.log`, `slurm-aec-smoke-57774.out` (scratch). No summary.json.
- Result: CPU tests 161 of 162 at b819f08's parent (the Gaussian-control tolerance, fixed in b819f08),
  then all pass. Smoke test FAILED after 7 min 39 s: `env.reset()` raised robosuite's "Cannot initialize
  a EGL device display" (headless rendering), so no episode ran.
- Notes: the log's start (GPU driver, checkpoint download, policy load) was not yet read; an EGL
  diagnostic job is next. Copied from Owen's terminal output by hand; not re-run here.

## 2026-12-05  EGL fix verified; smoke test now fails after reset (job 57838)
- What: one A100 job (node b-19-79) that probes EGL without and with an NVIDIA vendor file, then runs
  `scripts/smoke_test.py` if the probe passes. Job script written ad hoc on scratch
  (`/scratch/oz2048/aec/egl_fix_smoke.sbatch`, not in the repo).
- Command: `sbatch /scratch/oz2048/aec/egl_fix_smoke.sbatch`
- Code: b819f08 (as printed by the job). Config: none.
- Environment: as the previous entry; driver 610.43.02, `CUDA_VISIBLE_DEVICES=0`.
- Outputs: `/scratch/oz2048/aec/egl-smoke-57838.out` (scratch). No summary.json.
- Result: without the vendor file, glvnd lists only `50_mesa.json`; EGL sees 2 devices, device 0 fails
  `eglInitialize` (Mesa, `/dev/dri/card0: Permission denied`), device 1 initializes; robosuite picks
  device 0 (from `CUDA_VISIBLE_DEVICES`) and fails. `--nv` does bind `libEGL_nvidia.so.0`. With
  `__EGL_VENDOR_LIBRARY_FILENAMES` pointing at a JSON whose ICD is `libEGL_nvidia.so.0`: 1 device,
  initializes, "robosuite EGL context OK". The smoke test then passed `env.reset()` and failed at
  `smoke_test.py:213`: `env.call("init_state_id")` raises "Environment attribute is not exposed"
  (LeRobot's `LocalVectorEnv.call` exposes only `_max_episode_steps`, `task`, `task_description`,
  `render`, `sim/local_vector_env.py:362-376` at the pin). No episode ran. 1 min 34 s.
- Notes: device 1 without the fix is probably Mesa's software renderer (names not printed;
  Hypothesis). LIBERO assets were cached from job 57774 (`~/.cache/libero/assets`). Copied from
  Owen's terminal output by hand.

## 2026-12-05  Smoke test PASSED: first headless LIBERO episode (job 57867)
- What: `slurm/smoke_test.sbatch` (one A100, node b-19-53): one LIBERO-Spatial episode, task 0, seed 0,
  256 px, eager path, per-decision noise through `select_action(noise=...)`.
- Command: `sbatch --export=ALL,SIF=$SIF slurm/smoke_test.sbatch` with
  `SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif`
- Code: 957f020. Config: none.
- Environment: LeRobot 0.7.1 at d490e472; checkpoint snapshot at 6721902b; torch 2.15.0+cu132; mujoco
  3.8.1; robosuite 1.4.0; hf_libero 0.1.5; A100-SXM4-40GB, driver 610.43.02; `env/freeze-hpc.txt`.
- Outputs: `/scratch/oz2048/aec/smoke/57867/summary.json`, `slurm-aec-smoke-57867.out` (scratch).
- Result: all five checks true (pinned LeRobot commit, pinned snapshot revision, same noise gives a
  bitwise-identical action, different noise changes it by up to 0.703, episode ran). Policy:
  n_action_steps 1, chunk_size 50, num_steps 10, max_action_dim 32, use_amp false, 604,934,176
  parameters, dtypes bf16 and f32; observations 256 x 256. Task "pick up the black bowl between the
  plate and the ramekin and place it on the plate", cap 280, initial state 0 (index 1 after reset).
  Episode: success in 78 environment steps, 78 policy calls (1.0 steps per call), 56.12 s: policy
  53.06, simulator 2.91, processing 0.14; 680.31 ms per policy call.
- Notes: one episode, and the first policy call includes CUDA start-up, so the timing is indicative;
  the throughput pilot measures properly. Policy time is 95% of the episode at n_action_steps = 1.
  Copied from Owen's terminal output by hand.

## 2026-12-06  Loaded-model check and compression applied to the real policy (laptop, no episodes)
- What: the pinned policy loaded with LeRobot on the laptop, compared with the header manifest and the
  file; RTN-4 and SVD-W4 applied in place with `aec.compress.apply`.
- Command: `SmolVLAPolicy.from_pretrained(REPO, revision=REVISION)`, then `aec.manifest.diff_loaded`,
  a value comparison against `model.safetensors`, and `compress_expert(policy, arm)`; repeatable as
  `python -m pytest -m network tests/test_apply.py` (the RTN-4 part).
- Code: the commit that adds `src/aec/compress/apply.py`. Config: none.
- Environment: MacBook (MPS), Python 3.12.0, torch 2.15.0, LeRobot d490e47, checkpoint 6721902b,
  backbone SmolVLM2-500M-Instruct 4cde9d20 (what `main` resolved to on Dec 6).
- Outputs: none saved; printed values below.
- Result: 788 tensors, no name, shape or dtype difference from the header; 0 of 788 loaded tensors
  differ in value from the file (so the checkpoint overwrites the backbone download; 746 bf16 and 42
  F32 kept). RTN-4: 32 blocks, 951,680 B per block, relative weight error 0.1042 (offline mean
  0.1042). SVD-W4: rank 99, 950,400 B per block, 0.7922 (offline mean 0.7922).
- Notes: loaded with `from_pretrained`, not `make_policy` with a LIBERO config (no LIBERO on macOS);
  the HPC smoke test loaded the same parameter count and dtypes through `make_policy`, and
  `scripts/run_eval.py` repeats the manifest check on HPC. No forward pass or episode was run: the
  simulator half of `run_eval.py` is untested until the pilot.

## 2026-12-14  Activation capture and open-loop output error (laptop, no episodes)
- What: X^T X of every expert MLP input on the 256 calibration frames, then the relative output error
  of RTN, GPTQ, plain SVD and whitened SVD at the five byte points.
- Command: `python scripts/capture_activations.py --out <scratchpad>/moments.pt`, then
  `python analysis/expert_output_error.py --moments <scratchpad>/moments.pt`
- Code: capture at c3e0f7d; analysis at the commit that adds this entry. Config: none.
- Environment: MacBook (MPS), Python 3.12.0, torch 2.15.0, LeRobot d490e47, checkpoint 6721902b,
  backbone 4cde9d20, dataset lerobot/libero a1aaacb7.
- Outputs: the moments file (478 MB) stays off the repository; committed
  `analysis/outputs/expert_output_error.{json,txt}`.
- Result: 256 frames, 128,000 input rows per layer (256 x 10 steps x 50 tokens, as expected), 726 s.
  At the 4-bit point, mean over 32 layers of ||(W - W_hat) X|| / ||W X||, gate+up / down:
  RTN 0.092 / 0.085; GPTQ 0.033 / 0.051; plain SVD rank 99 0.627 / 0.633; whitened SVD rank 99
  0.166 / 0.397. Full table in the .txt.
- Notes: in-sample: GPTQ and whitened SVD are fitted on the same frames the error is measured on, so
  their numbers are optimistic; no held-out frames were captured. Captured on MPS in bf16, not on the
  HPC GPU; the HPC capture (`slurm/capture.sbatch`) is what the G4 arm will use and may differ in the
  last digits. The first saved file did not read back with `torch.load` (the report held a
  TorchVersion object); the script now stores a string and reloads the file before exiting, and the
  laptop file was re-saved with that one field converted. No episode was run.


## 2026-12-14  Stage 1 on LIBERO-Spatial, interim (HPC, five arms, jobs still running)
- What: first closed-loop runs. r0, rtn4, gptq4, svd-w4, wsvd-w4 on stage-1 tasks 1, 2, 4, 6, 8 with
  20 initial states each; plus the 3-episode test and the calibration capture on HPC.
- Command: `slurm/eval.sbatch` with `--arm <arm> --suite libero_spatial --tasks stage1
  --init-states 20` (gptq4 and wsvd-w4 with `--moments /scratch/$USER/aec/calibration/moments.pt`);
  `slurm/capture.sbatch`; then `python analysis/paired_summary.py /scratch/$USER/aec/eval --suite
  libero_spatial`.
- Code: fa6b2ad on HPC for every job. Config: none.
- Environment: NYU Burst, partition c12m85-a100-1, A100-SXM4-40GB, torch 2.15.0+cu132, LeRobot
  d490e47, checkpoint 6721902b, backbone 4cde9d20.
- Outputs: `/scratch/$USER/aec/eval/<arm>/libero_spatial.jsonl`. Committed:
  `results/stage1_libero_spatial.json` (the script's output, copied from Owen's terminal paste) and
  `results/figures/{success,paired}.png` drawn from it.
- Result (interim): r0 85/100 (Wilson 76.7 to 90.7%), rtn4 85/100, gptq4 82/100 (73.3 to 88.3%),
  svd-w4 14/72, wsvd-w4 41/83. Paired against r0, one-sided 95% bounds: rtn4 0.00 (-0.04, +0.04),
  gptq4 -0.03 (-0.08, +0.02), svd-w4 -0.65 (-0.74, -0.57), wsvd-w4 -0.37 (-0.45, -0.30). Capture on
  HPC: 256 frames, 128,000 rows per layer, 417.9 s.
- Notes: svd-w4 and wsvd-w4 had not finished (72 and 83 episodes; task 8 missing or partial), so
  their rates are not yet over the same tasks as the others; replace this entry's files when they
  finish. The first job failed before any episode (task sentence read before reset; fixed in
  fa6b2ad). Episodes are not bit-reproducible (r0, task 1, initial state 0: 105, 106, 105 steps in
  three runs); a second r0 run is in `/scratch/$USER/aec/eval_repeat` and not summarized yet.
  Extension to 50 initial states was submitted for r0, rtn4 and gptq4. Below 500 pairs the
  non-inferiority flag in the file is an estimate, not the design's test.

## 2026-12-14  Weight and whitened spectra of the expert MLPs (laptop)
- What: share of energy a rank-r copy keeps, for gate+up and down in each of the 32 layers.
- Command: `python analysis/expert_spectra.py --moments <scratchpad>/moments.pt`
- Code: the commit that adds this entry. Config: none.
- Environment: MacBook (CPU), torch 2.15.0, checkpoint 6721902b; moments from the Dec 14 laptop
  capture (256 frames, MPS).
- Outputs: committed `analysis/outputs/expert_spectra.{json,txt}` and `results/figures/spectra.png`.
- Result: at rank 99, weight energy kept 0.352 (gate+up) and 0.413 (down); output energy kept on
  real inputs 0.970 and 0.830. Rank that keeps 90% of the weight energy: 377 and 340; of the output
  energy: 48 and 155 (means over layers; ranges in the .txt).
- Notes: the whitened spectrum is in-sample (same frames). Laptop moments, not the HPC capture.

## 2026-12-14  Held-out open-loop output error (P3, laptop)
- What: GPTQ and whitened SVD fitted on the 256 calibration frames, every method scored on 256 other
  frames of the same 30 tasks from other episodes.
- Command: `python analysis/calibration_set.py --seed 1 --exclude calibration_libero_spatial.json
  --out calibration_heldout.json`; `python scripts/capture_activations.py --index
  analysis/outputs/calibration_heldout.json --out <scratchpad>/calibration_heldout.pt`;
  `python analysis/expert_output_error.py --moments <scratchpad>/moments.pt --score
  <scratchpad>/calibration_heldout.pt --tag heldout`
- Code: 9317483. Config: none.
- Environment: MacBook (MPS capture, CPU analysis), torch 2.15.0, checkpoint 6721902b, backbone
  4cde9d20, dataset a1aaacb7.
- Outputs: committed `analysis/outputs/calibration_heldout.json` and
  `analysis/outputs/expert_output_error_heldout.{json,txt}`; the moments stay off the repository.
- Result: at the 4-bit point, held out (in-sample in brackets), gate+up / down: GPTQ 0.034 (0.033) /
  0.054 (0.051); whitened SVD 0.178 (0.166) / 0.408 (0.397); RTN 0.092 / 0.085 and SVD 0.628 / 0.633
  (they use no inputs, so only the scoring frames changed). The order of the four methods is the
  same at every byte point.
- Notes: both captures are on the laptop (MPS), fitted and scored with the uncompressed model's
  inputs. Same tasks, other episodes: not a test of other tasks (that is P4).

## 2026-12-14  Calibration mismatch, open loop (P4, laptop)
- What: on 256 held-out LIBERO-Spatial frames, the output error of GPTQ and whitened SVD fitted
  out-of-suite (the set every closed-loop arm uses) against the same methods fitted on 256 frames of
  other Spatial episodes.
- Command: `python analysis/calibration_set.py --suite spatial --out spatial_fit.json`; the same
  with `--seed 1 --exclude spatial_fit.json --out spatial_heldout.json`; a capture of each with
  `scripts/capture_activations.py --index`; then `python analysis/expert_output_error.py --moments
  <fit>.pt --score <scratchpad>/spatial_heldout.pt --tag spatial_from_outofsuite` (fit = the
  original moments) and `--tag spatial_from_spatial` (fit = spatial_fit).
- Code: a63606d. Config: none.
- Environment: MacBook (MPS capture, CPU analysis), torch 2.15.0, checkpoint 6721902b, backbone
  4cde9d20, dataset a1aaacb7.
- Outputs: committed the two index files and
  `analysis/outputs/expert_output_error_spatial_from_{outofsuite,spatial}.{json,txt}`.
- Result: at the 4-bit point on Spatial frames, fitted out-of-suite against fitted on Spatial,
  gate+up / down: GPTQ 0.039 against 0.031 / 0.057 against 0.050; whitened SVD 0.215 against 0.152 /
  0.430 against 0.390. RTN on the same frames 0.092 / 0.085, SVD 0.627 / 0.637.
- Notes: no closed-loop arm reads these sets. Out-of-suite GPTQ is still well below RTN on Spatial
  inputs, so the mismatch does not explain GPTQ's lack of a closed-loop gain over RTN. The mismatch
  is larger for whitened SVD. Open loop, uncompressed-model inputs, laptop captures.

## 2026-12-15  LIBERO-Spatial, final: five arms, r0 repeat, 500 pairs for the quantized arms
- What: replaces the Dec 14 interim entry. r0, rtn4, gptq4 on all 10 tasks x 50 initial states;
  svd-w4 and wsvd-w4 on the 5 stage-1 tasks x 20; a second r0 run on those 100 episodes.
- Command: `slurm/eval.sbatch` with `--arm <arm> --suite libero_spatial --tasks stage1
  [--init-states 20]`, then `--tasks stage2` (gptq4 and wsvd-w4 with `--moments`); the repeat with
  `OUT=/scratch/$USER/aec/eval_repeat`. Summary: `python analysis/paired_summary.py
  ~/Documents/aec-runs/final/eval --suite libero_spatial --repeat
  ~/Documents/aec-runs/final/eval_repeat`, run on the laptop on Owen's archive of the scratch files.
- Code: every episode record carries commit fa6b2ad; the summary script at the commit that adds
  this entry. Config: none.
- Environment: NYU Burst, partition c12m85-a100-1, A100-SXM4-40GB, torch 2.15.0+cu132, LeRobot
  d490e47, checkpoint 6721902b, backbone 4cde9d20. Jobs: 78294, 78335, 78389, 78296, 78298 (first
  100), 78412 (repeat), 78561 to 78563 (to 50 initial states), 78642 to 78644 (stage 2).
- Outputs: per-episode files on `/scratch/$USER/aec/{eval,eval_repeat}` and in Owen's archive
  (`aec-runs-1215-1551.tgz`), not in the repository. Committed:
  `results/stage1_libero_spatial.json` (the script's output) and
  `results/figures/{success,paired}_{stage1_20,stage1_50,all_50}.png`.
- Result:
  - 5 tasks x 20 (100 episodes, all arms): r0 85, rtn4 85, gptq4 82, wsvd-w4 51, svd-w4 16. Paired
    against r0, one-sided 95% bounds: rtn4 0.00 (-0.04, +0.04), gptq4 -0.03 (-0.08, +0.02),
    wsvd-w4 -0.34 (-0.42, -0.26), svd-w4 -0.69 (-0.76, -0.62). Episodes only r0 solved / only the
    arm solved: wsvd-w4 37 / 3, svd-w4 69 / 0.
  - 5 tasks x 50 (250): r0 207, rtn4 205, gptq4 203. rtn4 -0.008 (-0.040, +0.024), gptq4 -0.016
    (-0.044, +0.016).
  - 10 tasks x 50 (500): r0 382 (Wilson 72.5 to 79.9%), rtn4 387 (73.5 to 80.9%), gptq4 378 (71.7
    to 79.2%). rtn4 +0.010 (-0.010, +0.030), discordant 7.4%; gptq4 -0.008 (-0.030, +0.014),
    discordant 8.8%. Both lower bounds are above -0.05: non-inferior at the design's 500-pair test.
  - r0 repeat: 6 of 100 outcomes changed (3 success to failure, 3 the reverse); 85 successes in
    both runs.
- Notes: the low-rank arms stopped at 100 episodes (futility rule, upper bound below -0.05), so
  they cover 5 tasks, not 10. Checked on the archive: no duplicate (task, initial state) in any
  file and no line from the cancelled duplicate jobs 78576 and 78577. Measured discordance (7 to 9%)
  is well below the 20% the power estimate assumed. One suite, one seed, MLP-only compression, one
  action per decision; no speed measured (mean seconds per episode differ between arms only through
  episode length).


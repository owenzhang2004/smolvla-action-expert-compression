# Handoff

Last updated: Dec 15, 2026. Three things only: where things stand, what to do next, what is open.
Decisions live in `course-design.md` (history in `research-record.md` §5); rules in `CLAUDE.md`.

## Where things stand

- **Final closed-loop result, Dec 15 (Verified, `results/stage1_libero_spatial.json`,
  `results/LOG.md`, figures in `results/figures/`):**
  - Same 100 episodes, all five arms: r0 85, rtn4 85, gptq4 82, wsvd-w4 51, svd-w4 16. Against r0:
    wsvd-w4 -0.34 (-0.42, -0.26), svd-w4 -0.69 (-0.76, -0.62); both futile.
  - All 500 episodes: r0 382, rtn4 387, gptq4 378. Against r0: rtn4 +0.010 (-0.010, +0.030),
    gptq4 -0.008 (-0.030, +0.014). Both non-inferior at the 500-pair test; P1 (GPTQ non-inferior
    at 4 bits) holds.
  - Noise floor: the r0 repeat changed 6 of 100 outcomes (3 each way).
  - Per-episode files are archived by Owen outside the repository
    (`~/Documents/aec-runs/final` on the laptop, `$HOME/aec-runs-1215-1551.tgz` on HPC).
  - Next: build the deck (below), then the report (Dec 20, NeurIPS format, 4 to 7 pages).
- **Presentation Dec 16; report Dec 20. As of Dec 14 no evaluation episode has run:** the pilot and R0
  were not submitted between Dec 6 and Dec 14. Everything for R0, RTN-4, S-W4 and G4 is written; the
  HPC runs start the night of Dec 14 ("Next, in order"). Slides will carry whatever stage-1 episodes
  exist on Dec 15; the rest goes into the Dec 20 report.
- **Night of Dec 14: stage 1 is running on HPC** (Verified from Owen's pasted logs; nothing logged in
  `results/LOG.md` until the files are summarized). Five jobs on LIBERO-Spatial, stage-1 tasks,
  `--init-states 20` (100 paired episodes per arm), all at commit `fa6b2ad`: `r0`, `rtn4`, `svd-w4`,
  `gptq4`, `wsvd-w4`. The capture job wrote `/scratch/$USER/aec/calibration/moments.pt` (256 frames,
  128,000 rows per layer). The harness's first run failed on reading the task sentence before a
  reset; fixed in `fa6b2ad`. Next: `analysis/paired_summary.py` on the five files, a LOG entry, then
  resubmit each arm without `--init-states 20` to reach 50 per task.
- **Deck built Dec 16:** `slides/build_deck.js` writes `slides/aec_presentation.pptx` (24 slides; not
  committed, because it embeds Figure 1 of the SmolVLA paper, which is also kept out of the repo in
  `slides/assets/`). Numbers are read from `results/stage1_libero_spatial.json` and
  `analysis/outputs/`; equations are rendered from LaTeX. Rebuilding overwrites edits made in
  PowerPoint. Checked by exporting to PDF from PowerPoint and reading every slide; no automated
  test. Owen has not yet reviewed the evaluation slides or the SVD, whitened SVD and GPTQ slides.
- **The plan it was built from (Owen, Dec 15): build the deck after the final results are in.** A .pptx
  from `docs/presentation.md`: 15 slides, about 20 minutes, speaker notes on every slide drawn from
  `docs/study-notes.md`; the figures in `results/figures/`; two new diagrams (model overview for
  slide 4, bits against factors for slide 7); closed-loop numbers marked interim; built by a script
  so a rerun refreshes numbers and figures from `results/stage1_libero_spatial.json`. Report where
  the file is and how to regenerate it. Do not start before Owen says so.
  - Updates, Dec 16 (Owen): the talk is about 15 minutes plus 5 of questions, due 5:30pm Dec 16;
    results are final, so nothing is marked interim; slide 9b (pipeline flow chart) is in the plan;
    there is no script: all content, including the math intuition, is on the slides ("Slide text"
    in `docs/presentation.md`), with one slide per compression method (8a to 8d) and the pipeline
    diagram `results/figures/pipeline.png` on 9b. Slides 8b, 8c and 8d (GPTQ, SVD, whitened
    SVD) are high level only, with small matrix examples: Owen cannot explain their derivations,
    which stay in the plan as study reference. Each slide says the method is published work. Owen is reviewing slides 5 to 9b first and has
    not yet reviewed the trace identity on 8b; the evaluation slides (10 to 13) are revised after.
- **Jobs, Dec 14 to 15 (all completed, all at `fa6b2ad`):** first 100 episodes: r0 78294, rtn4
  78335, gptq4 78389, svd-w4 78296, wsvd-w4 78298; r0 repeat 78412; extensions to 50 initial
  states: r0 78561, rtn4 78562, gptq4 78563; stage 2 (tasks 0, 3, 5, 7, 9): r0 78642, rtn4 78643,
  gptq4 78644. No stage 2 for svd-w4 or wsvd-w4 (futile).
  - **Rule:** a stage-2 job must never run while another job of the same arm runs (one file per arm
    and suite). If an extension job is cancelled and resubmitted, cancel its stage-2 job and
    resubmit it with `--dependency=afterany:<new job id>`.
  - **Duplicate jobs:** r0 78576 and rtn4 78577 were submitted by mistake and cancelled after 58
    seconds. Checked Dec 15 on the archive (Verified): no line from either job, no
    (task, initial state) twice in any arm's file; `paired_summary.py` reports `duplicates` per arm and uses
    the first occurrence.
  - **Do not `git pull` in the HPC run repository until every evaluation job has started** (a job
    records the commit it finds when it starts). Analysis runs from a second clone,
    `/scratch/$USER/aec-analysis`, with `PYTHONPATH=src`.
  - **Reporting:** arms cover different episodes. Use the summary's `subsets` (`stage1_20`,
    `stage1_50`, `all_50`); slides are planned on the first two, 500 pairs is a bonus (expected
    midday Dec 15 or later, Estimate).
- **Keeping the run data:** per-episode files stay out of git. Owen archives
  `/scratch/$USER/aec/{eval,eval_repeat,pilot}` (jsonl, meta, summary), `calibration/moments.json`,
  the Slurm logs and the sha256 of `moments.pt` into `$HOME/aec-runs-<date>.tgz` on HPC and
  downloads a copy to the laptop outside the repository. NYU's scratch purge policy for Burst was
  not checked (Unverified).
- **Checked on the running results, Dec 14 (Verified from Owen's pasted file contents, task 1):**
  scenes differ by initial state (R0's first 10 episodes: 8 successes taking 100 to 115 steps, 2
  failures). **Episodes are not bit-reproducible:** R0 on initial state 0 took 105, 106 and 105
  steps in three runs (pilot warm-up, pilot measured, stage-1 job), and initial state 1 took 104 and
  105. The cause is not identified (candidates: `cudnn.benchmark`, TF32, simulator state carried
  between episodes). Pairing still fixes the initial state and the noise, and the paired bootstrap
  stays valid, but the write-up must not say paired episodes are identical, and a borderline
  episode can flip between runs. A second R0 run into another folder would measure that flip rate
  (the noise floor for discordant pairs); not run.
- **HPC facts learned Dec 14:** the course account is accepted only on the A100 partitions (L4 and
  V100 submissions are rejected). A100 nodes boot per job and often fail to (state CF, then PD with
  reason BeginTime); jobs retry on their own. A job shown as "user env retrieval failed requeued
  held" cannot be released by the user: `scancel` it and submit it again.
- **Owen's decisions, Dec 14:** P1 approved (core arms compress the MLPs only; one attention ablation
  after stage 1); RTN-4 runs closed loop beside G4 (`--arm rtn4`); calibration set and GPTQ started.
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
- **One session, the laptop one, writes everything** (`scripts/` and `slurm/` included, since Dec 5).
  Pull first; commit to `main` in small commits.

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

### 2. Throughput pilot, then R0 stage 1 (HPC; first run Dec 14, see "Where things stand")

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

### 3. Compressed arms and G4's calibration (HPC; first run Dec 14)

```bash
# Calibration moments for GPTQ (a few minutes on one A100; writes /scratch/$USER/aec/calibration/moments.pt)
sbatch --export=ALL,SIF=$SIF slurm/capture.sbatch
# Stage 1 of each arm: its own job and its own file, so they run side by side
sbatch --export=ALL,SIF=$SIF,EVAL_ARGS="--arm rtn4 --suite libero_spatial --tasks stage1" slurm/eval.sbatch
sbatch --export=ALL,SIF=$SIF,EVAL_ARGS="--arm svd-w4 --suite libero_spatial --tasks stage1" slurm/eval.sbatch
sbatch --export=ALL,SIF=$SIF,EVAL_ARGS="--arm gptq4 --moments /scratch/$USER/aec/calibration/moments.pt --suite libero_spatial --tasks stage1" slurm/eval.sbatch
sbatch --export=ALL,SIF=$SIF,EVAL_ARGS="--arm wsvd-w4 --moments /scratch/$USER/aec/calibration/moments.pt --suite libero_spatial --tasks stage1" slurm/eval.sbatch
```

- `svd-w4` is S-W4 (plain SVD, rank 99). `gptq4` is G4. `rtn4` is RTN at G4's bytes (Owen, Dec 14).
- Short on time: add `--init-states 20` for 100 episodes per arm over all 5 tasks, then resubmit
  without it; the job continues to 50 per task. Episodes run task by task, so a job stopped early
  without this leaves whole tasks missing.
- Written Dec 14: `src/aec/calibration.py` and the committed index
  `analysis/outputs/calibration_libero_spatial.json` (256 frames, 30 non-Spatial tasks, 8 or 9 each);
  `scripts/capture_activations.py` (X^T X of each MLP input, all denoising steps, per-decision
  noise); `src/aec/compress/gptq.py` (RTN's scales, codes format and bytes; only the rounding
  differs); `analysis/expert_output_error.py` (P2 part 2: RTN, GPTQ, plain and whitened SVD by output
  error). The capture ran on the laptop (MPS); `slurm/capture.sbatch` is untested.
- **Open-loop result, Dec 14 (Verified, in-sample; `analysis/outputs/expert_output_error.txt`,
  `results/LOG.md`):** relative output error at the 4-bit point, mean over 32 layers, gate+up / down:
  RTN 0.092 / 0.085, GPTQ 0.033 / 0.051, plain SVD rank 99 0.627 / 0.633, whitened SVD rank 99
  0.166 / 0.397. GPTQ and whitened SVD were fitted on the frames they are scored on, so their numbers
  are optimistic. Whitened SVD stays above RTN at every byte point.
- **GPTQ uses groups of 120 and 128**, the design's stated fallback (§3.1): the W4A16 kernel check that
  could have set another group size (§7.1, planned Dec 4–5) was not done.
- GPTQ here reads every layer's inputs from the uncompressed model (one capture pass), not from the
  already-quantized earlier layers as sequential GPTQ does.

### Still to write

1. Done Dec 14: the paired-bootstrap analysis (`src/aec/eval/paired.py`,
   `analysis/paired_summary.py`), tested on synthetic episodes only; not yet run on real files.
2. The attention ablation (approved Dec 14, after stage 1): arm scope as a list of matrices in
   `apply.py`; byte arithmetic for q, o and self k/v.
3. Written Dec 14: `analysis/plot_stage1.py` (tested on synthetic episodes), the r0 repeat flip
   count (`paired_summary.py --repeat`), and the slide skeleton `docs/presentation.md`. Still to do
   Dec 15: save the summary as `results/stage1_libero_spatial.json`, draw the figures, fill the slides. Stage 2 for every non-futile arm, for the Dec 20 report.
4. Not done and now future work unless time remains: W4A16 kernel check, Q5 microbenchmarks, weight
   spectra, the model card's training suites (A19).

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
| Resolved Dec 14: `lerobot/libero` pinned at revision `a1aaacb7` (`env/pins.md`) | — | Calibration |
| Fused W4A16 kernel that accepts 480 / 1280 / 960 shapes; GPTQ library for a non-LLM expert | Dec 4–5 | Group size; §7.1, §7.3 |
| A100 memory bandwidth from the datasheet (ledger B6) | Any session with web access | §3.2 predictions |
| Unopened related work (ledger C23, C25–C29), D12 in full, C8, D9, D11. LoopQ (C25) first | Before the report; cloud sessions can reach arxiv.org since Dec 2 | Related work; gated additions |
| Seconds per episode at n\_action\_steps = 1 (the config's value, one policy call per step). Maintainers moved the sibling checkpoint to 10 (D17) | Throughput pilot | Whether H = 1 fits the calendar; changing H is a design change |

## Proposed design changes (awaiting Owen)

**Open, no proposal written yet (Owen, Dec 3):** tighten the §6.2 extension rule: which interval decides
"straddles −5", priority when both G4 and S-W4 straddle, and whether a large G4 vs S-W4 gap should
trigger extension.

**P3: approved Dec 14 (held-out open-loop error).** A second set of 256 frames from the same 30
tasks and from other episodes (`analysis/outputs/calibration_heldout.json`); GPTQ and whitened SVD
fitted on the first set, every method scored on the second
(`analysis/expert_output_error.py --score ... --tag heldout`). Laptop only. **Done Dec 14
(Verified, `analysis/outputs/expert_output_error_heldout.txt`, `results/LOG.md`):** the in-sample
optimism is small. At 4 bits, held out against in-sample, gate+up / down: GPTQ 0.034 against 0.033 /
0.054 against 0.051; whitened SVD 0.178 against 0.166 / 0.408 against 0.397. The order of the
methods does not change at any byte point.

**P4: approved Dec 14 in its open-loop form only; the closed-loop arm is not approved.** On held-out
LIBERO-Spatial frames (`spatial_heldout.json`), compare GPTQ and whitened SVD fitted out-of-suite
(the set every arm uses) with the same methods fitted on other Spatial episodes (`spatial_fit.json`).
Measures the calibration mismatch directly. Laptop only; no compressor used in an episode reads
these sets. **Done Dec 14 (Verified, `expert_output_error_spatial_from_{outofsuite,spatial}.txt`,
`results/LOG.md`):** at 4 bits on Spatial frames, fitted out-of-suite against fitted on Spatial,
gate+up / down: GPTQ 0.039 against 0.031 / 0.057 against 0.050; whitened SVD 0.215 against 0.152 /
0.430 against 0.390. The mismatch is real and is larger for whitened SVD; out-of-suite GPTQ is
still well below RTN (0.092 / 0.085), so it does not explain GPTQ's missing closed-loop gain.
Hypothesis, not tested: whitened SVD's closed-loop result would improve with in-suite
calibration. Reasons the closed-loop arm was not recommended: RTN-4 already equals R0 on the interim
100 pairs, the difference to detect is a few points, and it would calibrate on demonstrations of the
evaluated tasks. A 3-bit closed-loop pair (rtn3, gptq3) would be the informative test of GPTQ's
rounding; it is a new byte point and has no proposal yet.

**P5 (idea recorded Dec 14 for the Dec 20 report; NOT approved, no work started): open-loop rank
allocation for whitened SVD.** Instead of rank 99 in every MLP block, allocate rank across the 32
layers from the whitened spectra (more rank where the dropped output energy is larger), at the same
total bytes over the expert, and report layer output error against uniform rank 99. Laptop only, no
episodes. **It changes byte matching from per block to whole expert, so it needs Owen's approval
before any work.** What exists: `whiten.py` already computes each layer's whitened spectrum
(`whitened_spectrum`) and factorizes at any rank per call; `analysis/expert_spectra.py` (Dec 14)
already saves the per-layer kept-energy curves. What is missing: the allocation rule (how energies
of different layers are compared is a design choice), whole-expert byte arithmetic in `storage.py`
(it takes one rank per block today), and a per-factorization rank in
`expert_output_error.block_errors` (it takes one rank for gate+up and down). Cost (Estimate): about
2 hours of code and tests, minutes of laptop compute, no GPU. Evidence that it could matter
(Verified, `analysis/outputs/expert_spectra.txt`): at rank 99 the kept output share ranges over
layers from 0.948 to 0.998 on gate+up and from 0.724 to 0.989 on down.

**Importance-aware (QSVD-style) SVD was not written.** The design allowed it to replace plain SVD
in the closed-loop arms only if it worked and passed its tests by Dec 8 (course-design.md section
3.1); that date passed with no implementation. Whitened SVD (P2) ran as its own arm instead. P5 is
a different, activation-based allocation, not QSVD's gradient-based one.

**P1: approved Dec 14 (was: which matrices are compressed, and group sizes for 960 and 320).**
The core arms (R0, G4, S-W4, and RTN-4) compress the expert MLPs only (gate, up, down), which is what
`storage.py` matches. Evidence (Dec 6; record §5 round 16):
- Expert bytes at 4 bits, from `storage.quant_bytes`: dense 199,947,200; MLP-only 112,436,160 (1.78×);
  all 7 matrices 50,033,600 (4.00×); all but cross K/V 61,400,000 (3.26×).
- Prior work (Secondary report: read by a research agent, not re-opened): HoloQ-VLA reports GPTQ W4A16
  on π0.5 falling from 81.8 to 16.0 when DiT attention is quantized; VLAQuantBench isolates π0.5 and
  X-VLA head groups; FoldQuantVLA reports whole-model W4A4 SmolVLA at 27.1% vs 71.1%. If both core
  arms collapsed because of attention, SVD vs quantization would have no answer.
- **Gap claim, corrected:** attention-vs-MLP sensitivity is already measured on π0.5. Still open, as
  far as the search found: expert-only compression of SmolVLA, and SVD against quantization at matched
  bytes inside an action expert.
- **One ablation after stage 1:** 4 bits on MLP + q + o + self K/V (groups of 120), cross K/V left
  dense (their 320-wide input has no group size, and they are F32), 250 episodes. Not yet written.
  Matched bytes stay per MLP block; the ablation is reported at its own byte total.

**Open, follows P2 (approved Dec 4):** whether whitened SVD may replace plain SVD in the closed-loop
S-W4 arm (like the Dec 8 rule for importance-aware SVD). Decide when part 2's numbers exist. The numbers
exist since Dec 14 (above): whitening cuts SVD's output error at rank 99 from 0.627 to 0.166 on
gate+up and from 0.633 to 0.397 on down. **Owen's decision, Dec 14:** plain SVD stays as S-W4; whitened SVD is
its own arm, `wsvd-w4` (written Dec 14 in `apply.py`, same rank 99 and 950,400 B per block, needs
`--moments` like `gptq4`; CPU tests only, no episode run).

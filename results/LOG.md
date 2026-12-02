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

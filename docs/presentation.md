# Presentation plan (Dec 16)

**Format (from the course's "Final Presentation and Final Report" slides):** about 20 minutes for a
single student, then 5 minutes of questions; a timer is used. Required parts: introduction,
background, methodology, evaluation, conclusion. Report: Dec 20, NeurIPS format, 4 to 7 pages.

**Rubric, and where each part is earned:**

| Criterion | Points | Slides |
| --- | --- | --- |
| Problem definition and motivation | 10 | 1 to 3 |
| Technical approach and understanding | 15 | 5 to 9 |
| Technical depth, independent thinking | 15 | 6, 8, 10, 13 |
| Experimental results and analysis | 10 | 10 to 13 |
| Organization and clarity | 25 | one idea per slide, a figure wherever there is a number |
| Q&A | 15 | `docs/study-notes.md` |
| Time management | 10 | 15 slides, the minutes below add to 20 |

**Sources of every number.** Bytes: `python -m aec.compress.storage` (Verified). Open loop:
`analysis/outputs/expert_output_error.txt` and `expert_spectra.txt` (Verified; in-sample for GPTQ and
whitened SVD). Closed
loop: `results/stage1_libero_spatial.json`, **final** (Verified: `analysis/paired_summary.py` run on
Dec 15 on Owen's archive of the HPC episode files, all at commit `fa6b2ad`; `results/LOG.md`).
Figures in `results/figures/`, one pair per episode set; they are shown inline on slides 10 to 13
(open the Markdown preview). The 250-episode pair (`success_stage1_50.png`, `paired_stage1_50.png`)
is a backup for questions and is not on a slide.

---

## Introduction (3 min)

### 1. Title
- Low rank or low bit? Compressing SmolVLA's action expert at matched bytes.

### 2. Why this matters (1 min)
- Robot policies run on the robot: memory is limited and every decision is a full model call.
- Vision-language-action models are compressed like language models, but they are judged
  differently: by whether the task gets done, with the model acting on its own outputs.

### 3. The question (1.5 min)
- At the same stored bytes, is it better to keep fewer bits per weight (quantization) or fewer
  directions per matrix (low rank)?
- Asked of the action expert, the part that produces the motion, and answered by closed-loop
  success.
- What is new: prior work quantizes whole VLAs or their backbones; no study found compares low rank
  with quantization at matched bytes inside a flow-matching action expert (Secondary report: papers
  read by a subagent, `docs/research-record.md` section 2).

## Background (4 min)

### 4. SmolVLA and flow matching (2 min)
- A vision-language backbone reads the cameras and the instruction; a 97M-parameter action expert
  turns random noise into a chunk of 50 actions in 10 denoising steps.
- This checkpoint executes one action per decision, so the expert runs 10 times per robot step.
- Diagram: backbone, then expert (32 layers), then action; a loop arrow from action back to cameras.

### 5. What is compressed (1 min)
- Each expert layer has an MLP with three matrices: gate and up (1280 x 480), down (480 x 1280).
- The 96 MLP matrices hold 61% of the expert's parameters. Attention and the backbone are untouched.

### 6. Two ways to lose information (1 min)
- Quantization keeps every direction of the matrix, each weight slightly wrong.
- Low rank keeps a few directions exactly and discards the rest.
- Which loss the policy tolerates is the experiment.

## Methodology (6 min)

### 7. Matched bytes (1.5 min)
- One MLP block is 3,686,400 B in bf16. At 4 bits with its scales: 951,680 B. SVD factors at rank
  99: 950,400 B. Rank 99 is the largest rank that does not exceed the quantized bytes.
- Low-rank factors are stored at 16 bits per number, which is why the rank is so low.

### 8. The four methods (2.5 min)
| | Uses the weights only | Uses the layer's real inputs |
| --- | --- | --- |
| Quantization, 4 bits | RTN: round to the nearest of 16 levels | GPTQ: round a column, correct the rest |
| Low rank, rank 99 | SVD: top 99 directions of W | Whitened SVD: top 99 directions of the output |
- The layer computes W x. The damage is (W - W_hat) x, so an error in a direction the inputs never
  use costs nothing. Both input-aware methods need only X^T X of the inputs.

### 9. Calibration and the fair comparison (2 min)
- Calibration: 256 frames from 30 LIBERO tasks outside the evaluation suite; 128,000 input vectors
  per layer (256 frames x 10 steps x 50 tokens).
- Closed loop: LIBERO-Spatial, 5 tasks drawn by seed, 20 initial states each. Every arm gets the
  same initial states and the same flow noise at every decision, so arms are compared episode by
  episode.
- Every arm runs the same inference code on reconstructed weights; only the weights differ.

## Evaluation (5.5 min)

**Scope, said once at the start of the results:** "These results compare four ways of compressing
only the action expert's MLP weights, at one storage budget, the 4-bit point, on LIBERO-Spatial with
one action executed per decision; they are about task success, not speed."

**Which episodes each number covers.** Never mix totals. Five-arm comparison: `stage1_20` (5 tasks
x 20 initial states, 100 episodes, every arm). Quantization against dense: `all_50` (10 tasks x 50,
500 episodes; r0, rtn4, gptq4), with `stage1_50` (250) as a check. The three sets agree for RTN and
GPTQ: the difference from dense is within about 3 points in each.

### 10. Open loop: error at each layer's output (1.5 min)
- Relative output error at the 4-bit point, mean of 32 layers, gate+up / down:
  GPTQ 0.033 / 0.051, RTN 0.092 / 0.085, whitened SVD 0.166 / 0.397, SVD 0.627 / 0.633.
- Figure: error against bytes for the four methods, all five byte points.

  ![Open-loop output error against bytes](../results/figures/open_loop.png)

- Low rank improves slowly with bytes; quantization improves fast. Below 4 bits they meet
  (RTN and whitened SVD cross near 3 bits on gate+up).
- Using the inputs helps both families; even the best low rank is behind the simplest quantization.
- **Held out (say this line):** "on held-out frames the numbers barely move and the order is
  unchanged." The headline numbers are in-sample for GPTQ and whitened SVD; on 256 held-out frames
  (other episodes, same tasks; `expert_output_error_heldout.txt`) GPTQ is 0.034 / 0.054 and
  whitened SVD 0.178 / 0.408.
- **Calibration mismatch (say this line):** "calibrating on other tasks costs GPTQ little: on frames
  of the evaluated suite it is still far ahead of RTN." On held-out Spatial frames, GPTQ fitted
  out-of-suite is 0.039 / 0.057 against 0.031 / 0.050 fitted on Spatial, and RTN is 0.092 / 0.085;
  whitened SVD is 0.215 / 0.430 against 0.152 / 0.390 (`expert_output_error_spatial_from_*.txt`).

### 11. Closed loop: all five arms on the same 100 episodes (1.5 min)
- Figures (5 tasks x 20 initial states): success per arm, then each arm minus dense.

  ![Success, five arms, 100 episodes](../results/figures/success_stage1_20.png)

  ![Paired difference against dense, 100 episodes](../results/figures/paired_stage1_20.png)

- Dense 85/100, RTN 85/100, GPTQ 82/100, whitened SVD 51/100, SVD 16/100.
- Arm minus dense (one-sided 95% bounds): whitened SVD -34 points (-42 to -26), SVD -69 (-76 to
  -62). SVD solved no episode that dense failed (0 against 69); whitened SVD solved 3 (against 37).
- Both low-rank arms were stopped here by the design's futility rule (upper bound below -5).
- **Say carefully:** the low-rank arms ran 5 tasks and 100 episodes, not 10 and 500. This slide is
  the only place all five arms are compared; do not set 51/100 beside a 500-episode number.

### 12. Closed loop: quantization against dense on 500 episodes (1.5 min)
- Figures (all 10 tasks x 50 initial states): success per arm, then each arm minus dense.

  ![Success, dense and quantized arms, 500 episodes](../results/figures/success_all_50.png)

  ![Paired difference against dense, 500 episodes](../results/figures/paired_all_50.png)

- Dense 382/500 (76.4%), RTN 387/500 (77.4%), GPTQ 378/500 (75.6%).
- Arm minus dense: RTN +1.0 points (-1.0 to +3.0), GPTQ -0.8 (-3.0 to +1.4). Both lower bounds are
  above the -5 margin: both are non-inferior at the design's 500-pair test. GPTQ at 4 bits was the
  pre-registered prediction (P1); RTN is reported as an estimate.
- **Say carefully:** non-inferior means "not worse by 5 points or more", not "equal", and it holds
  for this suite and this seed.
- The same holds on the 250 stage-1 episodes: RTN -0.8 (-4.0 to +2.4), GPTQ -1.6 (-4.4 to +1.6).
  Dense is 82.8% there; the other five tasks are harder (task 5: 24/50).
- Noise floor: two runs of the dense model, same episodes and noise, disagree on 6 of 100 episodes
  (3 each way). RTN disagrees with dense on 6 of those 100 and GPTQ on 9; over 500, 7.4% and 8.8%.
  Compressing to 4 bits changes outcomes about as much as rerunning the dense model.

### 13. What the results say (1 min)
- At matched bytes, 4-bit quantization keeps the policy's success and rank-99 low rank does not.
- The open-loop ranking of the two families carried over to closed loop. Inside quantization it did
  not: GPTQ's lower layer error bought no measurable success over RTN (Hypothesis: RTN's error is
  already below what the closed loop can feel; the noise floor supports this). Calibration mismatch
  does not explain it: on Spatial frames GPTQ's error is still under half of RTN's (slide 10).
- Whitening is worth 35 points for low rank (51 against 16 of 100), and is still 34 below dense.
- Why low rank loses:

  ![Energy a rank-r copy keeps, weights and outputs](../results/figures/spectra.png)

- The weights have a flat spectrum: rank
  99 keeps 35% of the weight energy on gate+up and 41% on down, and 90% would need rank 377 and 340.
  On real inputs rank 99 keeps 97% of the output energy on gate+up and 83% on down (in-sample), and
  the down matrix is where whitened SVD stays weak.

## Conclusion (1.5 min)

### 14. Limits
- One suite and one seed. The quantized arms ran all 10 tasks (500 episodes); the low-rank arms ran
  5 tasks (100 episodes) and were stopped as futile.
- MLPs only; attention is dense. GPTQ here is not sequential. Runs are not bit-reproducible.
- No speed result: every arm runs dense reconstructed weights, so the saving shown is storage.
- One execution horizon: every episode executed one action per decision (the checkpoint's setting);
  longer executed chunks were not tested.
- One byte point in closed loop: only the 4-bit point ran episodes; 2, 3, 6 and 8 bits and their
  matched ranks exist open loop only.

### 15. Takeaways and next
- The proposal asked two things: is the action expert low rank, and which compression keeps
  closed-loop success at matched bytes. Answers: the weights are not low rank, the outputs partly
  are, and at the 4-bit budget quantization keeps success while low rank does not.
- For this action expert at this byte budget: spend bytes on bits, not rank.
- Layer error ranks the families correctly and is cheap; it does not replace closed-loop episodes.
- Report: the attention ablation; a smaller budget (3 bits), where the two families may cross.

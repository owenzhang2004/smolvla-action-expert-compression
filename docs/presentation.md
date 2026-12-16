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
- Why the action expert (say this): "the action expert runs 10 times for every robot step, so it
  is the part where smaller weights should matter most; this project measures what compressing it
  costs in task success, and leaves speed for later." Evidence in the reference section.
- Evidence that the action expert is where the time goes, on a similar model (pi0.5, not SmolVLA):
  - it is 8.8% of the compute but 57.2% of the latency (ledger B1, Verified Oct 28);
  - its 10 denoising steps take about 241 of 274 ms end to end (ledger B2, Verified Nov 5).
  Neither was reopened on Dec 16, and neither was measured on SmolVLA.
- Be exact about speed. These figures are motivation for choosing the action expert, not results
  of this project. No latency was measured here, no arm is claimed to be faster, and smaller
  stored weights do not by themselves make a model faster. The result is stored bytes against
  task success.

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
- Diagram: Figure 1 of the SmolVLA paper (Shukor et al., 2025, arXiv 2506.01844), shown with that
  citation on the slide. Verified: opened on arxiv.org on Dec 16.

  ![SmolVLA architecture, Figure 1 of arXiv 2506.01844](https://arxiv.org/html/2506.01844v1/SmolVLA.png)

  - The image is linked, not committed: the paper is under arXiv's non-exclusive licence, so the
    authors keep the copyright. Showing it in a class talk with the citation is normal practice.
  - Its caption, in short: a compact pretrained vision-language model embeds the instruction, the
    camera images and the robot state; those tokens feed an action expert of alternating
    cross-attention and self-attention blocks, trained with flow matching to output a chunk of
    actions.
  - Three things the figure does not show for this checkpoint, to say aloud:
    1. The scissors (dropping the last backbone layers) do not apply here: this checkpoint keeps
       all 32 backbone layers, and the expert has 32 layers too (ledger A17).
    2. Every expert block also has an MLP after its attention. The figure draws only the attention;
       the MLPs are what this project compresses (slide 5).
    3. The dashed arrow on the right is the denoising loop: noisy actions go in, and after 10
       passes the chunk of actions comes out.

### 5. What is compressed (1 min)
- Each expert layer has an MLP with three matrices: gate and up (1280 x 480), down (480 x 1280).
- The 96 MLP matrices hold 61% of the expert's parameters. Attention and the backbone are untouched.
- Why the MLPs and not attention (one sentence aloud): "the MLPs are the largest group, all 32 have
  the same shapes so one byte budget fits every layer, and leaving attention alone keeps a second
  source of damage out of the comparison." Details in the reference section at the end.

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
- The derivation behind this (moments, the trace formula) is in the reference section at the end.
  It is backup only: not on a slide and not in the spoken script.

### 9. Calibration and the fair comparison (2 min)
- Calibration: 256 frames from 30 LIBERO tasks outside the evaluation suite; 128,000 input vectors
  per layer (256 frames x 10 steps x 50 tokens).
- An episode (say this): "one attempt at one task from one fixed starting scene: the robot acts
  until the simulator reports success or 280 steps pass." Reaching 280 steps counts as a failure.
  - The starting scenes are LIBERO's own fixed initial states for each task, not ones chosen here;
    the runs used states 0 to 19, then 0 to 49.
  - The 280-step limit is the one LeRobot's LIBERO integration sets for this suite (ledger D15,
    Verified from code Nov 10); `scripts/run_eval.py` reads it from the environment.
- Closed loop: LIBERO-Spatial, 5 tasks drawn by seed, 20 initial states each. Every arm gets the
  same initial states and the same flow noise at every decision, so arms are compared episode by
  episode.
- Every arm runs the same inference code on reconstructed weights; only the weights differ.

### 9b. The pipeline in one picture (30 s; can be shown while saying slide 9)

```
ONCE (one HPC job)
  256 frames from 30 tasks outside the evaluated suite
        |  scripts/capture_activations.py: record the input of every expert MLP
        v
  moments.pt: X^T X per layer (used by GPTQ and whitened SVD only)

PER ARM (one HPC job each: scripts/run_eval.py --arm <name>)
  pinned checkpoint (dense) --> load the policy
        |
        v  src/aec/compress/apply.py: compress_expert(policy, arm, moments)
  +---------------------------------------------------------------------+
  | for each of the 32 MLP blocks (gate, up, down):                     |
  |   r0       baseline: weights left as they are                       |
  |   rtn4     4 bits, weights only          \  951,680 B per block     |
  |   gptq4    4 bits, uses X^T X            /                          |
  |   svd-w4   rank 99, weights only         \  950,400 B per block     |
  |   wsvd-w4  rank 99, uses X^T X           /                          |
  |   check: stored bytes equal the byte formula, or the run stops      |
  |   rebuild a dense matrix and write it back into the model           |
  +---------------------------------------------------------------------+
        |  every arm now runs the same inference code; only the weights differ
        v
  for each (task, initial state):                      src/aec/eval/harness.py
     reset the simulator to that initial state
     repeat, up to 280 steps:
        cameras + instruction --> policy, with noise fixed by (seed, episode, step)
        action --> simulator --> new camera images     (this feedback is "closed loop")
     success = task completed before the step limit
     one line per episode appended to the arm's file

AFTER ALL JOBS (laptop)
  analysis/paired_summary.py: match episodes across arms by (task, initial state),
  arm minus r0, bootstrap bounds --> results/stage1_libero_spatial.json --> figures
```

- Five arms: r0 is the dense baseline, the other four are the methods of slide 8. Every result is
  an arm minus r0 on the same episodes.
- The compressed form is built, its bytes are checked, and it is expanded back to a dense matrix
  before the model runs. So the saving shown is stored bytes, not speed.

## Evaluation (5.5 min)

**Scope, said once at the start of the results:** "These results compare four ways of compressing
only the action expert's MLP weights, at one storage budget, the 4-bit point, on LIBERO-Spatial with
one action executed per decision; they are about task success, not speed."

**Which episodes each number covers.** Never mix totals. Five-arm comparison: `stage1_20` (5 tasks
x 20 initial states, 100 episodes, every arm). Quantization against dense: `all_50` (10 tasks x 50,
500 episodes; r0, rtn4, gptq4), with `stage1_50` (250) as a check. The three sets agree for RTN and
GPTQ: the difference from dense is within about 3 points in each.

**How to read a closed-loop result (four things on slides 11 and 12).**

1. Success count (dense 382/500): how often the task was completed.
2. Paired difference (GPTQ -0.8 points): the arm minus dense on the same episodes. More precise
   than comparing two percentages, because task difficulty cancels.
3. Bounds (-3.0 to +1.4): from resampling the episodes 10,000 times within each task. Lower bound
   above -5: non-inferior, meaning not worse by 5 points or more. Upper bound below -5: futile, so
   the arm was stopped.
4. Discordant episodes: those where the arm and dense disagree. Dense disagrees with its own rerun
   on 6 of 100, so an arm at about that level cannot be told apart from dense.

Worked example and the full procedure: reference section at the end.

### 10. Open loop: error at each layer's output (1.5 min)
- Say first, to define the two kinds of test: "Open loop: how wrong is each layer's output on
  recorded inputs. Closed loop: does the robot still finish the task when it acts on its own
  outputs."
- Why both: open loop is cheap (no simulator; all five byte points) but cannot see errors compound,
  because nothing the model does changes its next input. Closed loop is the real test and is
  expensive (GPU hours), so it ran at the 4-bit point only.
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
- How the bounds are made (say once): "each arm is compared with dense on the same episodes; the
  bounds come from resampling those episodes 10,000 times within each task." Worked example in the
  reference section.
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

---

## Reference: model facts and byte math (for slides 5 and 7 and for questions)

Verified: tensor names, shapes and types from the checkpoint's safetensors header
(`analysis/outputs/manifest_header.json`, 96 MLP tensors in 32 layers); every byte count from
`python -m aec.compress.storage`, rerun Dec 16.

**The action expert's MLPs.** `model.vlm_with_expert.lm_expert.layers`, 32 layers. Hidden size
E = 480, intermediate size F = 1280. Each layer's MLP has three matrices, all stored as BF16
(16-bit floats, 2 bytes per number):

| Tensor (layer 0 shown) | Shape [out, in] | Type | Weights |
| --- | --- | --- | --- |
| `...layers.0.mlp.gate_proj.weight` | [1280, 480] | BF16 | 614,400 |
| `...layers.0.mlp.up_proj.weight` | [1280, 480] | BF16 | 614,400 |
| `...layers.0.mlp.down_proj.weight` | [480, 1280] | BF16 | 614,400 |

- One block: 3 x 480 x 1280 = 1,843,200 weights; dense bytes = 1,843,200 x 2 = 3,686,400 B.
- The block computes down( act(gate x) * (up x) ): gate and up read the same 480-wide input, down
  reads the 1280-wide product.

**Implications of compressing a VLA, and why the action expert (working detail: delete when the slides are final).**

Prior-work rows below are from the ledger (`docs/research-record.md` section 1, IDs in brackets),
each with the label and date recorded there; none was reopened on Dec 16. All are on models other
than SmolVLA unless said. C25 (LoopQ) is a Secondary report: search summaries only, the paper was
not opened, so say "reportedly" for anything from it.

- Three reasons compression matters for a VLA:
  1. Memory: the robot's computer is small and the weights must fit beside everything else.
  2. Speed: the robot acts in real time; a slow model means slow or jerky control.
  3. How damage shows: a language model's error is a slightly worse word. A VLA's error is a
     slightly wrong motion, which changes what the camera sees next, so errors can compound over
     an episode. This is why the test is task success in closed loop, not layer error alone.
- Why the action expert:
  1. It is rerun. The backbone reads the cameras and instruction once per decision; the expert
     then runs 10 denoising steps. This checkpoint executes one action per decision, so that is 10
     expert passes per robot step (Verified: 78 steps, 78 policy calls, job 57867, ledger A4).
  2. On other flow-matching VLAs it is where the time goes. On pi0.5 the expert is 8.8% of the
     compute (FLOPs) but 57.2% of the latency at batch 1 [B1, Verified Oct 28]; its 10 denoising
     steps take about 241 of 274 ms end to end [B2, Verified Nov 5]. Not measured on SmolVLA here
     (Hypothesis that the same holds).
  3. It produces the motion directly, with no later stage to absorb an error.
  4. It is less studied. No study found compares low rank with quantization at matched bytes
     inside a flow-matching expert (ledger section 2). A large quantization benchmark (LoopQ) kept
     pi0.5's expert at 16 bits in every method it ran [C25].
- Why smaller stored weights are not automatically faster:
  1. In this project every arm expands back to dense weights before running, so all arms do the
     same arithmetic. The result is about stored bytes and task success. Speed was question 5 of
     the design and was deferred on Dec 2.
  2. A speedup needs a kernel that reads the packed 4-bit weights directly. Prior work that had
     one reports modest gains: 4-bit weights and activations made pi0.5's expert 1.28x faster on an
     A100 [B7, Verified Oct 29]. LoopQ found memory falls 2 to 3x while quantized pi0.5 ran
     1.10 to 1.40x slower than its 16-bit path [C25].
  3. Low rank replaces one matrix product with two. On a GPU each product has a fixed launch cost,
     so two small products can be slower than one large one. The project's two-term model predicts
     rank 99 on an A100 to be slower than both a fused 4-bit kernel and the dense block
     (Toy / Estimate, `analysis/svd_rank_budget.py`, rerun Dec 16; not measured).
- A prior result that matches this project's: in LoopQ, held-out action error on pi0.5 varied
  about 20-fold across RTN, AWQ and GPTQ while closed-loop success was the same [C25]. Here GPTQ's
  layer error is about a third of RTN's and their closed-loop success is the same.
- What can be claimed: the expert is rerun 10 times per step, which motivated choosing it; 4-bit
  quantization of its MLPs cuts their stored bytes 3.9x with success not worse by 5 points or more.
- What cannot be claimed: that any arm is faster, or uses less memory while running.

**Why the MLPs and not attention.**

| Group in the expert | Parameters | Share | Shapes |
| --- | --- | --- | --- |
| MLP (gate, up, down) | 58,982,400 | 61% | the same three in all 32 layers |
| Attention (q, k, v, o) | 37,683,200 | 39% | k and v differ by layer: [320, 480] in the 16 self-attention layers, [320, 320] in the 16 cross-attention layers |

(Verified: `summary` and tensor list in `analysis/outputs/manifest_header.json`; the expert has
96,696,800 parameters, the rest being norms and the small action and time layers.)

1. Size: the MLPs are where most of the bytes are.
2. One budget for every layer: identical shapes mean one byte calculation and one matched rank (99)
   apply to all 32 blocks. Attention would need separate budgets for self and cross layers.
3. One source of damage: the question is bits against rank. Prior work reports attention in action
   heads to be fragile under quantization (Secondary report, ledger C20: VLAQuantBench on pi0.5), so
   compressing it too could have made every arm fail for a reason unrelated to the question
   (Hypothesis: not tested here).
4. Why gate, up and down together: they are the whole MLP block, so the block is compressed as a
   unit. Gate and up read the same input, which is why low rank factors them as one stacked matrix.
5. What this costs: the result covers 61% of the expert. An ablation that also quantizes attention
   (arm A4, approved Dec 14) was not run and is left for the report.

**Code architecture: which file calls which (working detail: delete when the slides are final).**

Verified by reading `scripts/run_eval.py` and the imports of every file in `src/aec/` on Dec 16.

```
scripts/run_eval.py                 one HPC job = one arm; the only file that touches
 |                                  the GPU, LeRobot (the policy) and LIBERO (the simulator)
 |
 +-- compress/apply.py              compress_expert(policy, arm, moments)
 |    +-- compress/storage.py         matched_rank, expected bytes
 |    +-- compress/rtn.py             quantize_rtn
 |    +-- compress/gptq.py            quantize_gptq   (uses rtn.py's grid and packing)
 |    +-- compress/svd.py             factorize
 |    +-- compress/whiten.py          whitened_svd    (returns svd.py's factors)
 |
 +-- eval/harness.py                select_tasks, pending, rollout, append_record, summarize
 |    +-- eval/noise.py               decision_noise(seed, episode, step)
 |
 +-- manifest.py                    checks the loaded model against the checkpoint header

Before the jobs:  scripts/capture_activations.py --> moments.pt (input to gptq and wsvd arms)
After the jobs:   analysis/paired_summary.py --> eval/paired.py --> summary JSON --> figures
```

What `run_eval.py` does, in order:

1. Ask `harness.pending` which (task, initial state) pairs have no line yet in the arm's file. If
   none, print the summary and stop. This is what makes a job resumable.
2. Check the pins (LeRobot commit, checkpoint and backbone revisions), load the policy, and check
   it against the header manifest and that one action is executed per decision.
3. Build the arm: `compress_expert` once. This is the only use of the five compression files. The
   96 matrices are compressed, byte-checked and written back as dense weights.
4. For each task: build its LIBERO environment. For each pending initial state: reset to that
   state, then call `harness.rollout`, passing two functions defined here:
   `decide(observation, noise)`, which calls the policy, and `step(action)`, which calls the
   simulator. Append one line with the outcome.
5. Write the arm's summary.

Why it is split this way:

- The compression files know nothing about robots: matrices in, matrices out. Tested on a laptop.
- The harness and the noise know nothing about the model: they take two functions. Tested with
  fakes.
- Only `run_eval.py` needs the GPU and the simulator, so it is the only part that had to run on HPC.
- After step 3 the compression code is never called again. Every arm runs the same steps 4 and 5,
  which is what makes the comparison fair.

**How the paired difference and its bounds are computed (working detail: delete when the slides are final).**

Verified: method read from `src/aec/eval/paired.py` on Dec 16; every count and bound from
`results/stage1_libero_spatial.json`.

- The difference. Every episode gives a pair (dense result, arm result), scored as arm minus dense.
  Plain SVD on the 100 shared episodes:

  | Dense | Arm | Score | Episodes |
  | --- | --- | --- | --- |
  | success | success | 0 | 16 |
  | fail | fail | 0 | 15 |
  | success | fail | -1 | 69 |
  | fail | success | +1 | 0 |

  Difference = mean score = (0 - 69) / 100 = -0.69, the same as 16% - 85%. For GPTQ on 500:
  (20 - 24) / 500 = -0.008.
- Why pairing helps. Episodes where both succeed or both fail score 0, so the difficulty of a task
  or starting scene cancels. Only the episodes where the two disagree (the discordant ones) move
  the difference.
- The bootstrap. There is one set of episodes, so "running the experiment again" is imitated by
  reusing it:
  1. Take one task's scores and draw the same number from them at random with replacement (some
     episodes appear twice, some not at all).
  2. Do this for each task separately. This is "stratified by task": every resampled set keeps the
     same number of episodes per task, so a hard task cannot be over- or under-represented.
  3. Compute the difference on the resampled set.
  4. Repeat 10,000 times and sort the 10,000 differences.
  5. The value 5% from the bottom is the lower bound; the value 5% from the top is the upper bound.
  Each bound is one-sided at 95%. The bounds are conditional on the tasks that were run: tasks are
  not resampled.
- The verdicts. The margin of -5 points was fixed in the design before any run.

  | Verdict | Test | Meaning |
  | --- | --- | --- |
  | Non-inferior | lower bound above -5 | even in the pessimistic case the arm loses less than 5 points |
  | Futile | upper bound below -5 | even in the optimistic case the arm loses more than 5 points |
  | Neither | bounds on both sides of -5 | not enough episodes to decide |

  | Arm | Episodes | Difference | Lower | Upper | Verdict |
  | --- | --- | --- | --- | --- | --- |
  | RTN | 500 | +1.0 | -1.0 | +3.0 | non-inferior |
  | GPTQ | 500 | -0.8 | -3.0 | +1.4 | non-inferior |
  | Whitened SVD | 100 | -34 | -42 | -26 | futile |
  | Plain SVD | 100 | -69 | -76 | -62 | futile |

- Why more episodes mattered. At 100 episodes GPTQ was -3 with a lower bound of -8: neither. At
  250 the lower bound was -4.4 and at 500 it was -3.0. RTN's lower bound was -4 at 100, -4.0 at 250
  and -1.0 at 500. The design's test is the one at 500 pairs; the earlier ones are looks along the
  way, not separate tests. The low-rank arms needed no more episodes: futile at 100.

**How every arm gets the same noise (working detail: delete when the slides are final).**

Verified by reading `src/aec/eval/noise.py`, `src/aec/eval/harness.py` and `scripts/run_eval.py` on
Dec 16; the LeRobot behaviour is ledger D15 (Verified from code, Nov 10, not reopened today).

- Intuition. Flow matching starts every decision from random noise, so the same model on the same
  observation can produce a different action. If two arms drew different noise, a difference in
  success could be luck. So the noise is made part of the test, like the initial state: every arm
  gets the same noise at the same decision, and only the weights differ.
- How. The noise for a decision is a function of three numbers and nothing else:
  (seed, episode, step). `decision_seed` hashes them into a generator seed; `decision_noise` draws
  a standard-normal tensor from that seed; the harness passes it in through
  `policy.select_action(batch, noise=...)`.
  - episode = task x 1000 + initial state, so every (task, initial state) has its own number.
  - step = the environment step of that decision.
  - shape = (1, 50, 32): one environment, the 50-action chunk, 32 action dimensions.
- Why a key and not one running random generator. A running generator hands out noise in order.
  Once two arms' episodes end at different steps, the next episode starts at a different place in
  the stream and the arms no longer match. A job restarted after a crash would not match either.
  With a key, decision (seed, episode, step) gets the same noise in any job, in any order.
- Nothing is shared between jobs. Each job computes the noise on its own; they agree because the
  function is deterministic. It is drawn on the CPU, so it does not depend on the GPU.
- Why not LeRobot's own evaluation script. It seeds once and draws noise from the global generator
  with no noise argument, so arms stop matching once episode lengths differ. That is the reason the
  project has its own harness.
- What it does not give. Same noise and same initial state are not bit-identical episodes: two runs
  of the dense model disagreed on 6 of 100 (slide 12). The remaining difference comes from the
  simulator and GPU arithmetic (Hypothesis: the source was not isolated).
- If asked "how do you know the arms saw the same noise?": the noise is a pure function of
  (seed, episode, step), every job ran the same code at the same commit, and a unit test checks the
  function returns the same tensor for the same key.

**Moments and the trace formula (backup only).**

> Note for Owen and for the deck build: Owen cannot explain this derivation yet. Keep it off the
> main slides and out of the speaker notes; at most one backup slide after the conclusion. If asked,
> the safe answer is the plain sentence on slide 8: an error in a direction the inputs never use
> costs nothing, and X^T X records which directions the inputs use.

Verified by reading `scripts/capture_activations.py`, `src/aec/compress/gptq.py` and
`src/aec/compress/whiten.py` on Dec 16.

- What is captured. For one layer, stack every input vector the MLP saw on the calibration data as
  the rows of X: 128,000 rows (256 frames x 10 denoising steps x 50 action tokens), 480 wide for
  gate and up, 1280 wide for down. The layer's moments are X^T X: one 480 x 480 matrix (gate and up
  share their input) and one 1280 x 1280 matrix (down), per layer. Entry (i, j) is large when input
  dimensions i and j are active together. The file stores the sum X^T X and the row count.
- Why that is enough. With W_hat the compressed weights and D = W - W_hat, the squared output
  error summed over all calibration inputs is

      ||X D^T||^2 = trace(D (X^T X) D^T)

  so the inputs enter only through X^T X. The 128,000 vectors are never kept.
- RTN and plain SVD minimize the weight error ||D|| and treat every input direction as equally
  important. They need no data.
- GPTQ minimizes the trace above on the same grid and the same bytes as RTN. It rounds one input
  column at a time and, after each, shifts the columns not yet rounded to cancel the output error
  just made; the size of each shift comes from the inverse of X^T X (through a Cholesky factor).
- Whitened SVD writes X^T X / n = S S^T (Cholesky), takes the top 99 directions of W S (the output,
  not the weights), then folds the inverse of S back into the second factor. Same bytes as plain
  SVD. If the inputs were equally spread in every direction, S would be a multiple of the identity
  and this would be plain SVD.
- Both add a small constant to the diagonal of X^T X so the factorization exists (1% of the mean
  diagonal in GPTQ, one millionth in whitened SVD).

**Quantization at 4 bits.** Each row of a matrix is cut into groups of consecutive input columns.
A group stores one BF16 scale s; each weight stores a signed b-bit code q and is read back as s q:

    s = 2 max|w| / (2^b - 1),    q = clamp(round(w / s), -2^(b-1), 2^(b-1) - 1)

At b = 4 that is 16 levels, codes -8 to 7 (`src/aec/compress/rtn.py`). GPTQ uses the same grid and
the same bytes; it only chooses the codes differently.

    bytes = weights x b / 8  +  scales x 2

| | Group size | Scales | Bytes |
| --- | --- | --- | --- |
| Codes, all three matrices | | | 1,843,200 x 4 / 8 = 921,600 |
| gate and up scales (input 480) | 120 | 2 x 1280 rows x (480 / 120 = 4) = 10,240 | 20,480 |
| down scales (input 1280) | 128 | 480 rows x (1280 / 128 = 10) = 4,800 | 9,600 |
| **Block at 4 bits** | | 15,040 | **951,680** |

- Why 120 and 128: the group must divide the input width. 128 is the usual size and divides 1280;
  it does not divide 480, so gate and up use 120, the nearest size that does.
- Scales cost 30,080 B, about 3% of the block, so the real cost is 4.13 bits per weight
  (951,680 x 8 / 1,843,200), not 4.

**Low rank at the same bytes.** A rank-r copy of an m x n matrix is A B with A (m x r) and
B (r x n). It stores r (m + n) numbers, at 2 bytes each in BF16, in place of m n:

    bytes = 2 r (m + n)

Gate and up share their input, so they are factored together as one 2560 x 480 matrix; down is
factored on its own, at the same rank (`compress_block` in `src/aec/compress/apply.py`):

| Factored matrix | m x n | Bytes per rank: 2 (m + n) |
| --- | --- | --- |
| gate and up stacked | 2560 x 480 | 2 x 3,040 = 6,080 |
| down | 480 x 1280 | 2 x 1,760 = 3,520 |
| **Block** | | **9,600** |

- Matched rank = largest r with 9,600 r <= 951,680: r = floor(99.13) = 99, storing 950,400 B
  (1,280 B under the quantized block).
- Rank 99 of a possible 480 is 21% of full rank. Low-rank factors pay 16 bits per stored number,
  quantization pays 4, which is why the matched rank is so low.
- Both are 25.8% of the dense block (a 3.9x reduction).

All five byte points (the closed-loop runs used the 4-bit row only):

| Bits | Quantized bytes | Matched rank | Low-rank bytes |
| --- | --- | --- | --- |
| 2 | 490,880 | 51 | 489,600 |
| 3 | 721,280 | 75 | 720,000 |
| 4 | 951,680 | 99 | 950,400 |
| 6 | 1,412,480 | 147 | 1,411,200 |
| 8 | 1,873,280 | 195 | 1,872,000 |

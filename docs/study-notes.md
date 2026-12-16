# Study notes for the presentation

What Owen must be able to explain without the slides, and the questions most likely to be asked.
Numbers are from the same sources as `docs/presentation.md`. Closed-loop numbers are final
(`results/stage1_libero_spatial.json`, Dec 15).

## Scope, in one sentence

"These results compare four ways of compressing only the action expert's MLP weights, at one storage
budget, the 4-bit point, on LIBERO-Spatial with one action executed per decision; they are about
task success, not speed."

## Main findings, and the original question each one answers

1. **At matched bytes, quantization keeps the policy and low rank does not** (design Q1, at the
   4-bit point only). On the same 100 episodes: dense 85, RTN 85, GPTQ 82, whitened SVD 51, SVD 16.
   On all 500: dense 382, RTN 387, GPTQ 378; both quantized arms are non-inferior to dense at the
   5-point margin (lower bounds -1.0 and -3.0 points).
2. **The weights are not low rank, but the layer's outputs partly are** (the proposal's title
   question and its spectrum item; the design's exploratory question). Rank 99 keeps 35% and 41% of
   the weight energy (gate+up, down) and 97% and 83% of the output energy on real inputs. Covers the
   96 MLP matrices, not attention, and has no rescaling controls.
3. **Using the layer's inputs helps both families, but does not close the gap** (the proposal's
   method comparison, in part). Whitening is worth 35 points of success for low rank; GPTQ's
   lower layer error gives no measurable success over RTN, because RTN already matches dense. Of the
   proposal's four methods, quantization and plain SVD ran; importance-aware SVD and the
   low-rank-plus-quantized hybrid did not; whitened SVD was added.
4. **Layer error ranks the two families correctly and is robust.** The order of the four methods is
   the same in-sample, on held-out frames of the same tasks, and on frames of the evaluated suite.
   It did not predict the tie between GPTQ and RTN in closed loop.

Not answered at all: speed (Q5), recovery from disturbances (Q2, Q3), calibrating to deployed
behavior (Q4), the execution horizon, other byte points in closed loop, attention.

## The five things to explain in your own words

1. **What the expert's MLP does and why those 96 matrices.** Each of the 32 expert layers has an
   attention part (tokens exchange information) and an MLP (each token is transformed on its own):
   out = down( silu(gate x) * (up x) ). Gate and up widen 480 numbers to 1280; down brings them
   back. The MLPs are 61% of the expert's parameters, the largest single group, and have one clean
   byte budget per block.
2. **How 4 bits and rank 99 reach the same bytes.** A block has 2 x (1280 x 480) + 480 x 1280 =
   1,843,200 weights; at 16 bits that is 3,686,400 B. At 4 bits, plus one 16-bit scale per group of
   120 or 128 weights, it is 951,680 B. A rank-r factorization stores A (out x r) and B (r x in) at
   16 bits; gate and up share one factorization, down has its own. The largest r that fits under
   951,680 B is 99 (950,400 B).
3. **The four methods.**
   - RTN: within each group, scale the weights and round each to the nearest of 16 levels.
   - GPTQ: the same levels and bytes. Round one column of W, then shift the not-yet-rounded columns
     to cancel the error it caused on real inputs. Needs X^T X.
   - SVD: write W as a sum of directions ordered by size, keep the 99 largest. Best possible rank-99
     copy of the weights.
   - Whitened SVD: the same, applied to W times a square root of X^T X, so "largest" means largest
     effect on the output for real inputs. Best possible rank-99 copy of the layer's output.
4. **Why every arm gets the same initial states and noise.** Success varies a lot from episode to
   episode. If every arm faces the same episodes, that variation cancels and what remains is the
   effect of the weights. The noise matters because flow matching starts each decision from random
   noise; it is drawn from (seed, episode, step) and passed in, so no arm gets a luckier draw.
5. **What the results do not show.** Speed (not measured; every arm runs dense weights); attention
   (not compressed); other suites, other seeds; the low-rank arms beyond 5 tasks and 100 episodes
   (stopped as futile); the execution horizon (every episode executed one action per decision, so nothing
   is known about longer executed chunks, where errors have longer to act before the next
   observation); and other byte points (only the 4-bit point ran closed loop; 2, 3, 6 and 8 bits
   exist open loop only, so where each family starts to fail is not located).

## Concepts to have ready

- **Weights and activations.** Weights W are stored and fixed; they are what is compressed into
  W_hat. Activations x are the values flowing through for one input.
- **Why X^T X is enough.** The squared output error is ||(W - W_hat) X||^2 = trace(D X^T X D^T) with
  D = W - W_hat. The 128,000 input vectors enter only through that one matrix (480 x 480 for gate
  and up, 1280 x 1280 for down).
- **The open-loop metric.** ||(W - W_hat) X|| / ||W X||: 0 means identical, 1 means as bad as
  deleting the layer.
- **Open loop and closed loop.** Open loop scores one layer on recorded inputs; nothing is executed.
  Closed loop lets the compressed model drive the simulated robot for up to 280 steps and scores the
  task. Errors can build up or be corrected, so one does not predict the other.
- **Wilson interval.** A 95% interval for a success rate that behaves well near 0% and 100%.
- **Paired bootstrap.** Resample the episodes (within each task) many times and recompute arm minus
  dense each time; the spread of those values gives the bounds.
- **Non-inferiority.** "Not worse than dense by more than 5 points": shown when the lower bound of
  arm minus dense is above -5. Not shown is not the same as worse.

## Likely questions

- **Why is GPTQ not better than RTN in closed loop?** Its layer error is lower (0.033 against 0.092
  on gate+up), but RTN already matches dense (387 against 382 of 500), so there is nothing left to
  gain. Over 500 episodes GPTQ is -0.8 points from dense and RTN +1.0, each inside its bounds.
  Two runs of the dense model already differ on 6 of 100 episodes; RTN differs from dense on 6
  and GPTQ on 9 of the same 100, so 4-bit compression is at the noise floor.
- **Is the compressed model faster?** Not measured. Every arm multiplies full-size reconstructed
  matrices, so time per decision is the same across arms. Speed needs a kernel that runs 4-bit
  weights or thin factors directly; that was deferred on Dec 2.
- **Why does SVD fail so badly?** Rank 99 of 480 discards 381 directions, and the weights spread
  their energy evenly across directions: rank 99 keeps only 35% (gate+up) and 41% (down) of the
  weight energy, and keeping 90% would need rank 377 and 340. Rounding keeps all 480 directions.
- **Why does whitening help, and why is it not enough?** Real inputs use some directions far more
  than others, so the output has a few dominant directions even when the weights do not. At rank
  99 that keeps 97% of the output energy for gate and up (error 0.166) but only 83% for down
  (error 0.397), whose 1280-wide input is more evenly used.
- **Is the calibration data leaking into the test?** No. The 256 frames come from 30 tasks outside
  LIBERO-Spatial. The headline open-loop errors are in-sample (fitted and scored on the same
  frames); on held-out frames from other episodes they barely move (GPTQ 0.033 to 0.034, whitened
  SVD 0.166 to 0.178 on gate+up), so the optimism is small. Closed-loop results are not affected.
- **Does calibrating on other tasks hurt?** Measured open loop on held-out Spatial frames: a little
  for GPTQ (0.039 fitted out-of-suite, 0.031 fitted on Spatial, gate+up at 4 bits; RTN is 0.092) and
  more for whitened SVD (0.215 against 0.152). So it does not explain why GPTQ shows no gain over
  RTN in closed loop, and whitened SVD's closed-loop number may be somewhat pessimistic
  (Hypothesis; an in-suite calibrated arm was not run).
- **How do you know the arms saw the same noise? Why not the standard evaluation script?** The
  noise for each decision is a function of (seed, episode, step) only, computed by my harness and
  passed to the policy; a unit test checks it (`tests/test_noise.py`). LeRobot's script draws from
  one running generator, so two arms stop matching as soon as their episodes end at different
  steps. Details: reference section of `docs/presentation.md`.
- **Why only the MLPs?** They are the largest group and the comparison needs one byte budget. Prior
  work suggests attention in action heads is fragile under quantization (Secondary report), so
  including it could have made every arm fail for a reason unrelated to the question. One ablation
  with attention is planned.
- **Is the baseline right?** Dense is 85% on the first 100 episodes and 76.4% on all 500 (the other
  five tasks are harder; task 5 is 24/50). It is this checkpoint with one action executed per
  decision, measured here, not a published number. What matters is that every arm is compared with
  it on the same episodes.
- **Are the runs deterministic?** No. The same dense episode took 105, 106 and 105 steps in three
  runs. A second dense run on the same 100 episodes changed 6 outcomes (3 successes became
  failures, 3 the reverse), with the same 85% overall. That 6% is the noise floor.
- **Would the answer change at another budget?** Unknown in closed loop. Open loop, quantization
  degrades fast below 4 bits (RTN 0.206 at 3 bits, 0.675 at 2 on gate+up) while whitened SVD
  degrades slowly (0.203 at the 3-bit rank, 0.282 at the 2-bit rank), so the families could cross at
  very small budgets; that was not run.
- **Why one action per decision?** It is the checkpoint's own setting and the authors' best one. The
  proposal treated the horizon as an axis; it was cut for time.
- **What does non-inferior mean here, and is it proven?** The lower one-sided 95% bound of arm minus
  dense is above -5 points: -1.0 for RTN and -3.0 for GPTQ on 500 paired episodes, the size the
  design fixed in advance. It says neither is worse by 5 points or more; it does not say they are
  equal, and it holds for this suite and seed.
- **What would you do with more time?** The attention ablation, a 3-bit pair where RTN and GPTQ
  should separate, a higher-rank or mixed low-rank point, and a real 4-bit kernel for speed.

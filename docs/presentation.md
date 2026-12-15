# Presentation skeleton (Dec 16)

One slide per heading. Numbers marked `[stage 1]` are filled from `results/stage1_libero_spatial.json`
(the output of `analysis/paired_summary.py`) once every job has finished; nothing closed-loop is typed
here before that. Open-loop numbers are Verified from `analysis/outputs/expert_output_error.txt`
(in-sample for GPTQ and whitened SVD). Byte numbers are Verified from `python -m aec.compress.storage`.

## 1. Question
- At the same stored bytes, is it better to keep fewer bits per weight (quantization) or fewer
  directions per matrix (low rank)?
- Tested where it has not been: the action expert of SmolVLA, judged by closed-loop task success.

## 2. The model and what is compressed
- SmolVLA: a vision-language backbone plus a 97M-parameter action expert that turns noise into a
  50-action chunk in 10 flow-matching steps.
- The expert has 32 layers; each has an MLP (gate, up: 1280 x 480; down: 480 x 1280). The MLPs hold
  61% of the expert's parameters, and they are the only weights compressed here.
- Why closed loop: the policy acts on its own outputs, so a small error per step can grow.

## 3. Matched bytes
- One MLP block: 3,686,400 B in bf16. 4-bit quantization (with its scales): 951,680 B.
  SVD at rank 99: 950,400 B. The rank is chosen so SVD never stores more than quantization.
- Diagram: a matrix as 4-bit codes plus per-group scales, beside the same matrix as two thin factors.

## 4. The four methods
- RTN: round each weight to the nearest of 16 levels per group.
- GPTQ: the same 16 levels and bytes; rounds one column at a time and corrects the remaining
  columns, using the inputs the layer really sees.
- SVD: keep the 99 largest singular directions of the weights.
- Whitened SVD: the same rank and bytes; keeps the 99 directions that matter most for the layer's
  output on real inputs.
- GPTQ and whitened SVD use 256 calibration frames from 30 tasks outside the evaluation suite.

## 5. Open loop: error at each layer's output
- At the 4-bit point, mean over 32 layers, gate+up / down: GPTQ 0.033 / 0.051, RTN 0.092 / 0.085,
  whitened SVD 0.166 / 0.397, SVD 0.627 / 0.633.
- Figure or table from `expert_output_error.txt`. Message: quantization keeps the output; plain SVD
  loses most of it; using the inputs helps both families.

## 6. Closed-loop protocol
- LIBERO-Spatial, 5 tasks drawn by seed, the same initial states for every arm, the same flow noise
  at every decision, one action executed per decision.
- Honest limit: runs are not bit-reproducible; two runs of the dense model differ on `[stage 1]`
  of `[stage 1]` episodes.

## 7. Closed-loop result
- Figure `results/figures/success.png`: success per arm with 95% Wilson intervals. `[stage 1]`
- Figure `results/figures/paired.png`: each arm minus dense on the same episodes. `[stage 1]`
- One sentence per arm. `[stage 1]`

## 8. What it means
- Does open-loop error rank the methods the way closed-loop success does? `[stage 1]`
- At these bytes, which family survives, and by how much does input-aware fitting help each? `[stage 1]`

## 9. Limits and next
- One suite, 5 of 10 tasks, one seed; `[stage 1]` episodes per arm, too few to claim an arm is
  within 5 points of dense (the design's test needs about 500 pairs).
- MLPs only: attention is dense (one ablation planned). GPTQ here is not sequential.
- Speed was not measured: every arm runs dense reconstructed weights on the same path, so bytes are
  the stored size, not a speed-up.
- For the report: more episodes, the remaining 5 tasks, the attention ablation.

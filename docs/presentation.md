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

**Math is written in LaTeX** (`$...$` inline, `$$...$$` displayed), so the same source can be
rendered in the Markdown preview and typeset in the .pptx.

**No script (Owen, Dec 16).** Everything needed is on the slides, including the math intuition, so
slides are denser than usual. Text under "Slide text" goes on the slide as written. Lines marked
"say this" or "say carefully" in the evaluation slides are also slide text; those slides are still
to be revised after Owen's review.

---

## Introduction (3 min)

### 1. Title
- Low rank or low bit? Compressing SmolVLA's action expert at matched bytes.

### 2. Why this matters (1 min)
- Robot policies run on the robot: memory is limited and every decision is a full model call.
- Vision-language-action models are compressed like language models, but they are judged
  differently: by whether the task gets done, with the model acting on its own outputs.
- Why the action expert: it runs 10 times for every robot step, so it is the part where smaller
  weights should matter most. This project measures what compressing it costs in task success, and
  leaves speed for later.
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
  - Three things the figure does not show for this checkpoint (on the slide, beside the figure):
    1. The scissors (dropping the last backbone layers) do not apply here: this checkpoint keeps
       all 32 backbone layers, and the expert has 32 layers too (ledger A17).
    2. Every expert block also has an MLP after its attention. The figure draws only the attention;
       the MLPs are what this project compresses (slide 5).
    3. The dashed arrow on the right is the denoising loop: noisy actions go in, and after 10
       passes the chunk of actions comes out.

### 5. What is compressed, and why the MLPs (1 min)

Slide text:

- The action expert: `model.vlm_with_expert.lm_expert.layers`, 32 layers, hidden size $E = 480$,
  intermediate size $F = 1280$. Each layer is attention followed by an MLP.
- Each MLP has three matrices, stored as 16-bit floats (BF16, 2 bytes per number):

  | Matrix | Shape [out, in] | Weights |
  | --- | --- | --- |
  | gate | [1280, 480] | 614,400 |
  | up | [1280, 480] | 614,400 |
  | down | [480, 1280] | 614,400 |

  The block computes

  $$y = W_{\text{down}} \left( \operatorname{act}(W_{\text{gate}}\,x) \odot (W_{\text{up}}\,x) \right)$$

  so gate and up read the same 480-wide input, and down reads the 1280-wide product. One block =
  $3 \times 480 \times 1280 = 1{,}843{,}200$ weights $= 3{,}686{,}400$ B.
- Only these 96 matrices are compressed. Attention and the backbone are untouched.

  | Group in the expert | Parameters | Share | Shapes |
  | --- | --- | --- | --- |
  | MLP (gate, up, down) | 58,982,400 | 61% | the same three in all 32 layers |
  | Attention (q, k, v, o) | 37,683,200 | 39% | k and v differ: [320, 480] in the 16 self-attention layers, [320, 320] in the 16 cross-attention layers |

- Why the MLPs and not attention:
  1. Size: most of the expert's bytes are in the MLPs.
  2. One budget for every layer: identical shapes, so one byte calculation and one matched rank
     apply to all 32 blocks. Attention would need separate budgets for self and cross layers.
  3. One source of damage: the question is bits against rank. Prior work reports attention in
     action heads to be fragile under quantization (VLAQuantBench on pi0.5; Secondary report,
     ledger C20), so compressing it too could make every arm fail for an unrelated reason
     (Hypothesis: not tested here).
  4. Cost of this choice: the result covers 61% of the expert. An attention ablation is left for
     the report.

(Verified: shapes, types and counts from `analysis/outputs/manifest_header.json`.)

### 6. Two ways to lose information (1 min)
- Quantization keeps every direction of the matrix, each weight slightly wrong.
- Low rank keeps a few directions exactly and discards the rest.
- Which loss the policy tolerates is the experiment.

## Methodology (6 min)

### 7. Matched bytes: the math, and why 4 bits (1.5 min)

Slide text (every number from `python -m aec.compress.storage`):

- Dense block:

  $$3 \times 480 \times 1280 = 1{,}843{,}200 \text{ weights} \times 2\,\text{B} = \mathbf{3{,}686{,}400\,B}$$

- Quantized, $b$ bits: each row is cut into groups of input columns; a group stores one 2-byte
  scale, each weight a $b$-bit code.

  $$\text{bytes} = \frac{\text{weights} \times b}{8} + \text{scales} \times 2$$

  | At $b = 4$ | Count | Bytes |
  | --- | --- | --- |
  | Codes | $1{,}843{,}200 \times 4 / 8$ | 921,600 |
  | gate, up scales (groups of 120 over 480 inputs) | $2 \times 1280 \text{ rows} \times 4 = 10{,}240$ | 20,480 |
  | down scales (groups of 128 over 1280 inputs) | $480 \text{ rows} \times 10 = 4{,}800$ | 9,600 |
  | **Block** | | **951,680** |

  Group sizes: the group must divide the input width. 128 is the usual size and divides 1280; it
  does not divide 480, so gate and up use 120. With scales the cost is
  $951{,}680 \times 8 / 1{,}843{,}200 = 4.13$ bits per weight.
- Low rank, rank $r$: an $m \times n$ matrix becomes $A\,(m \times r)$ times $B\,(r \times n)$,
  which stores $r(m + n)$ numbers in place of $mn$.

  $$\text{bytes} = 2\,r\,(m + n)$$

  | Factored matrix | $m \times n$ | Bytes per rank, $2(m + n)$ |
  | --- | --- | --- |
  | gate and up stacked (same input) | $2560 \times 480$ | $2 \times 3{,}040 = 6{,}080$ |
  | down | $480 \times 1280$ | $2 \times 1{,}760 = 3{,}520$ |
  | **Block** | | **9,600** |

- Matching: the largest $r$ with $9{,}600\,r \le 951{,}680$:

  $$r = \left\lfloor \frac{951{,}680}{9{,}600} \right\rfloor = \lfloor 99.13 \rfloor = \mathbf{99}, \qquad 99 \times 9{,}600 = \mathbf{950{,}400\,B}$$

  Both forms are 26% of the dense block (3.9x smaller).
- Why the rank is so low: a factor entry costs 16 bits, a quantized weight costs 4. The same bytes
  buy 99 of 480 possible directions (21%).
- Why 4 bits:
  1. It is the point prior work reports: 4-bit quantization of action experts on other models
     (CHASE-VLA, ledger C1), so the quantized baseline is comparable.
  2. It is where the outcome is not obvious in advance. Layer output error of plain rounding
     (RTN, gate and up; `analysis/outputs/expert_output_error.txt`): 0.005 at 8 bits, 0.022 at 6,
     0.092 at 4, 0.206 at 3, 0.675 at 2. At 8 bits nothing is lost; at 2 bits the layer is broken.
  3. Closed-loop episodes are expensive (about 75 s for a success and 190 s for a failure on an
     A100), so one byte point could be run closed loop. The design fixed the 4-bit point as the
     one never to cut. The other four points (2, 3, 6, 8 bits; ranks 51, 75, 147, 195) are
     measured open loop only.

### 8. Four methods: one idea (1 min)

Slide text:

- A layer computes $y = Wx$. Compression replaces $W$ by $\hat{W}$. Write the weight error as

  $$D = W - \hat{W}$$

- What the network feels is the output error $Dx$ on the inputs $x$ it really gets, not the weight
  error $D$ on its own. An error in a direction the inputs never use costs nothing.

| | Minimizes the weight error $\lVert D \rVert$ (no data) | Minimizes the output error $\lVert Dx \rVert$ over real inputs (needs calibration data) |
| --- | --- | --- |
| Quantization, 4 bits | **RTN**: round each weight to the nearest of 16 levels | **GPTQ**: round one column, shift the remaining columns to cancel the output error |
| Low rank, rank 99 | **SVD**: keep the top 99 directions of $W$ | **Whitened SVD**: keep the top 99 directions of the output $Wx$ |

- The two objectives, with the calibration inputs stacked as the rows of $X$ (study reference; may
  be left off the slide):

  $$\text{weights only:}\ \min_{\hat{W}} \lVert W - \hat{W} \rVert_F^2 \qquad\qquad \text{with inputs:}\ \min_{\hat{W}} \lVert X (W - \hat{W})^\top \rVert_F^2$$

- Same bytes inside each row: GPTQ stores exactly what RTN stores; whitened SVD stores exactly what
  SVD stores. Only the choice of numbers differs.
- Layout: this slide is the two-by-two table; slides 8a to 8d are one method each, for reference
  while explaining. If time is short, show 8 and go to 8a to 8d only on questions.

**Deck rule (Owen, Dec 16): keep heavy math off the method slides. 8b, 8c and 8d are high level,
with small matrix examples where they are clearer; their derivations are study reference only.
RTN (8a) keeps its three formulas. Remove this note before presenting.**

### 8a. RTN: round to nearest (weights only)

Slide text:

- For each group of weights in a row (120 or 128 weights), with $b = 4$:

  $$s = \frac{2 \max\lvert w \rvert}{2^b - 1} = \frac{2 \max\lvert w \rvert}{15} \qquad \text{(scale, one per group)}$$

  $$q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right),\ -8,\ 7\right) \qquad \text{(code: 16 levels, 4 bits)}$$

  $$\hat{w} = s\,q \qquad \text{(read back)}$$

- Example: the largest weight in the group is 0.30, so $s = 0.60 / 15 = 0.04$. A weight
  $w = 0.13$ gives $0.13 / 0.04 = 3.25$, so $q = 3$ and $\hat{w} = 0.12$. Error 0.01.
- Every weight is at most half a step from its original, $\lvert w - \hat{w} \rvert \le s/2$: all
  weights are kept, each slightly wrong.
- One large weight in a group makes $s$ large for the whole group. Small groups limit that, and
  cost scales (3% of the bytes here).
- Uses no data: every weight is rounded on its own, which minimizes the weight error on this grid.
- Result at 4 bits, layer output error: 0.092 (gate and up), 0.085 (down).

Code: `src/aec/compress/rtn.py`, `quantize_rtn`.

### 8b. GPTQ: rounding that corrects itself (uses the inputs)

**Note for the deck (Owen, Dec 16): the slide is the short high-level version below. Owen cannot
explain the math of GPTQ, so the derivation, the trace identity and the column-update formula stay
off the slide. They are kept under "Longer explanation" for study only.**

Slide text (high level):

- An existing method, not mine: GPTQ (Frantar, Ashkboos, Hoefler and Alistarh, ICLR 2023).
- Same grid, same scales, same bytes as RTN. Only the choice of codes differs.
- Idea: RTN rounds every weight on its own. GPTQ rounds one input column at a time and, after each,
  adjusts the columns not yet rounded so the layer's output stays close to the original.
- What it needs: a table per layer of which inputs are active together, $H = X^\top X$, measured
  on the calibration frames.
- Example: two inputs that are always equal, so only $w_1 + w_2$ matters. Grid step 0.04.

  | | $w_1$ | $w_2$ | Sum | Output off by |
  | --- | --- | --- | --- | --- |
  | Original | 0.138 | 0.210 | 0.348 | |
  | RTN: round each on its own | 0.12 | 0.20 | 0.32 | 0.028 |
  | GPTQ: round $w_1$, give its lost 0.018 to $w_2$, then round | 0.12 | 0.24 | 0.36 | 0.012 |

- If the inputs are unrelated there is nothing to cancel, and GPTQ does what RTN does.
- Result at 4 bits, layer output error: 0.033 (gate and up), 0.051 (down), about a third of RTN's
  on gate and up.
- What I did and did not do:
  - I did not invent or derive this method, and I cannot derive its update rule.
  - The code here is a reimplementation of the published algorithm, checked by unit tests, for
    example: on unrelated inputs it must
    equal RTN, on related inputs its output error must be lower, and it must store RTN's bytes
    (`tests/test_gptq.py`).
  - It is simpler than the paper's full method: each layer is calibrated on the dense model's
    inputs (not sequential), and the grid is RTN's, taken from the original weights.

Longer explanation (study reference, not on the slide):

- Same grid, same scales, same bytes as RTN. Only the codes differ.
- Goal: make the output error small, not the weight error. Stack the calibration inputs as the rows
  of $X$ (128,000 rows per layer). Then

  $$\text{output error} = \lVert X D^\top \rVert_F^2 = \operatorname{tr}\!\left( D\,H\,D^\top \right), \qquad H = X^\top X$$

- Where that comes from. Take one output neuron, with $d$ its row of $D$. On input $x_n$ its error
  is $d\,x_n$. Squared and summed over all inputs:

  $$\sum_n (d\,x_n)^2 = d \left( \sum_n x_n x_n^\top \right) d^\top = d\,H\,d^\top$$

  Adding up the output neurons gives the trace. So the inputs matter only through $H$, a
  $480 \times 480$ or $1280 \times 1280$ matrix.
- What $H$ says: entry $H_{jk}$ is large when inputs $j$ and $k$ are active together.
- Procedure, one input column $j$ at a time:
  1. Round column $j$ as RTN would. This leaves a rounding error.
  2. Shift the columns not yet rounded so that their effect on the output cancels that error as
     far as possible. The size of each shift comes from $H^{-1}$.
  3. Go to column $j + 1$, which is rounded from its shifted value.

  $$e = \frac{w_j - \hat{w}_j}{U_{jj}}, \qquad w_k \leftarrow w_k - e\,U_{jk} \ \ (k > j), \qquad H^{-1} = U^\top U$$

- Example: two inputs that are always equal, $x_1 = x_2$. The output is $(w_1 + w_2)\,x_1$, so only
  the sum matters. If rounding $w_1$ loses 0.01, GPTQ adds 0.01 to $w_2$ before rounding it. RTN
  rounds both blindly and the errors can add.
- Details: 1% of the mean diagonal is added to $H$ so its inverse exists. Each layer is calibrated
  on the dense model's inputs (not sequential).
- Result at 4 bits, layer output error: 0.033 (gate and up), 0.051 (down): about a third of RTN's
  on gate and up.

Code: `src/aec/compress/gptq.py`, `quantize_gptq`. $U$ is the upper Cholesky factor of $H^{-1}$,
and $w_j$ is column $j$ of the weights.

Source: GPTQ (Frantar, Ashkboos, Hoefler and Alistarh, ICLR 2023, arXiv 2210.17323). (Verified:
title, authors, venue and abstract opened on arxiv.org on Dec 16; the update rule above is as
implemented in this project's code, checked against the paper only through the code's docstring.)

### 8c. SVD: keep the strongest directions of the weights (weights only)

**Note for the deck (Owen, Dec 16): the slide is the short version below, with matrices in place of
derivations. The sums and the error formula stay under "Longer explanation" for study only.**

Slide text (high level):

- An existing method, not mine: truncated SVD, the standard way to make a low-rank copy of a matrix.
- Idea: replace one large matrix by the product of two thin ones.

  $$\underbrace{W}_{2560 \times 480} \ \approx\ \underbrace{A}_{2560 \times 99}\ \underbrace{B}_{99 \times 480}$$

- Small example of a matrix that is exactly rank 1: every row is a multiple of $(1, 2, 3)$, so 9
  numbers are stored as 6.

  $$\begin{pmatrix} 2 & 4 & 6 \\ 1 & 2 & 3 \\ 3 & 6 & 9 \end{pmatrix} = \begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix} \begin{pmatrix} 1 & 2 & 3 \end{pmatrix}$$

- A real matrix is a sum of many such pieces, some strong and some weak. SVD sorts them by
  strength; rank 99 keeps the 99 strongest and drops the rest.
- The kept pieces are exact; the dropped ones are gone completely. Uses no data.
- It works when a few pieces carry most of the matrix. Here they do not: rank 99 keeps 35% of the
  weight "energy" (gate and up) and 41% (down). Keeping 90% would need rank 377 and 340.
- Gate and up share their input, so they are stacked and factored as one $2560 \times 480$ matrix.
- Result at rank 99, layer output error: 0.627 (gate and up), 0.633 (down).

Longer explanation (study reference, not on the slide):

- Any matrix is a sum of rank-one pieces, ordered by strength:

  $$W = \sum_i \sigma_i\,u_i v_i^\top = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top + \cdots, \qquad \sigma_1 \ge \sigma_2 \ge \cdots \ge 0$$

  Each piece reads the input along one direction $v_i$, and writes $\sigma_i$ times that along one
  output direction $u_i$.
- Keep the first $r = 99$ pieces and drop the rest:

  $$\hat{W} = \sum_{i=1}^{r} \sigma_i\,u_i v_i^\top = A B, \qquad A \in \mathbb{R}^{m \times r},\ B \in \mathbb{R}^{r \times n}$$

  This is the best rank-$r$ copy in weight error (Eckart-Young).
- What is lost is exactly the dropped strengths:

  $$\frac{\lVert W - \hat{W} \rVert_F^2}{\lVert W \rVert_F^2} = \frac{\sum_{i > r} \sigma_i^2}{\sum_i \sigma_i^2}$$

- The kept directions are exact; the dropped ones are gone completely.
- Works when a few $\sigma_i$ dominate. Here they do not: rank 99 keeps 35% of the weight energy
  (gate and up) and 41% (down); 90% would need rank 377 and 340
  (`analysis/outputs/expert_spectra.txt`).
- Gate and up share their input, so they are stacked and factored as one $2560 \times 480$ matrix.
- Result at rank 99, layer output error: 0.627 (gate and up), 0.633 (down).

Code: `src/aec/compress/svd.py`, `truncated_svd`.

### 8d. Whitened SVD: keep the strongest directions of the output (uses the inputs)

**Note for the deck (Owen, Dec 16): the slide is the short version below. The whitening algebra
(the factor $S$, the Cholesky step) stays under "Longer explanation" for study only.**

Slide text (high level):

- An existing method, not mine: the data-whitening step of SVD-LLM (Wang, Zheng, Wan and Zhang,
  ICLR 2025), made for compressing language models.
- Same two thin matrices and same bytes as SVD. Only which 99 pieces are kept differs.
- Idea: plain SVD keeps the pieces that are large in the weights. Whitened SVD keeps the pieces
  that are large in the output, on the inputs the layer really gets.
- Small example, keeping one piece of a $2 \times 2$ matrix. Suppose the second input is always
  about zero, so the layer only ever sees $x = (1, 0)$ and the true output is $(1, 1)$.

  $$W = \begin{pmatrix} 1 & 5 \\ 1 & -5 \end{pmatrix}$$

  | | Keeps | Output on $x = (1, 0)$ | |
  | --- | --- | --- | --- |
  | Plain SVD | the large second column: $\begin{pmatrix} 0 & 5 \\ 0 & -5 \end{pmatrix}$ | $(0, 0)$ | everything lost |
  | Whitened SVD | the column the input uses: $\begin{pmatrix} 1 & 0 \\ 1 & 0 \end{pmatrix}$ | $(1, 1)$ | exact |

- What it needs: the same table of input activity as GPTQ, $X^\top X$, from the calibration frames.
- If the inputs used every direction equally, it would give exactly plain SVD.
- Here: rank 99 keeps 97% of the output energy on gate and up, 83% on down (in-sample).
- Result at rank 99, layer output error: 0.166 (gate and up), 0.397 (down). About four times better
  than SVD on gate and up, still worse than plain rounding (0.092).

Longer explanation (study reference, not on the slide):

- Same factors, same bytes as SVD. The directions are chosen for the output $Wx$, not for $W$.
- Inputs are not spread evenly: some directions are used a lot, some hardly at all. Summarize them
  by the second moment of the $n$ inputs and factor it (Cholesky):

  $$C = \frac{X^\top X}{n} = S S^\top$$

  $S$ stretches the directions the inputs use and shrinks the ones they do not.
- Then the output error equals a weight error measured after stretching:

  $$\lVert X (W - \hat{W})^\top \rVert_F^2 = n\,\lVert (W - \hat{W})\,S \rVert_F^2$$

- So: take the SVD of $WS$, keep its top $r = 99$ pieces, and undo the stretch:

  $$W S \approx U_r \Sigma_r V_r^\top, \qquad \hat{W} = U_r \Sigma_r V_r^\top S^{-1} = A B$$

  $S^{-1}$ is folded into $B$, so the stored shapes are those of plain SVD.
- Check: if the inputs were equally spread in every direction, $S$ would be a multiple of the
  identity and this would be plain SVD.
- Here: rank 99 keeps 97% of the output energy on gate and up, 83% on down (in-sample).
- Result at rank 99, layer output error: 0.166 (gate and up), 0.397 (down). Four times better
  than SVD on gate and up, still worse than plain rounding (0.092).

Source: the "truncation-aware data whitening" of SVD-LLM (Wang, Zheng, Wan and Zhang, ICLR 2025,
arXiv 2403.07378), a method for compressing large language models. Only that whitening step is
used here; SVD-LLM's second step, updating the weights after truncation, is not. The optimality of
truncating $WS$ is the Eckart-Young theorem. (Verified: title, authors, venue and abstract opened on
arxiv.org on Dec 16; the paper's body was not read, so that its factorization is Cholesky is from
the ledger, row C19.)

Code: `src/aec/compress/whiten.py`, `whitened_svd`. A ridge of one millionth of the mean diagonal
keeps $S$ invertible.

### 9. Calibration, the benchmark, and the fair comparison (2 min)

Slide text:

- **LIBERO**: a simulated benchmark of tabletop manipulation with a robot arm (Liu et al., 2023).
  Four suites of 10 tasks each: Spatial, Object, Goal and Long. Each task has a language
  instruction, fixed starting scenes and an automatic success check.
- **LIBERO-Spatial**, the suite evaluated here: 10 tasks with the same objects in different places.
  Every instruction is "pick up the black bowl [somewhere] and place it on the plate".
- **Episode**: one attempt at one task from one fixed starting scene. The robot acts until the
  simulator reports success or 280 steps pass; reaching 280 steps is a failure.
  - Starting scenes are LIBERO's own fixed initial states, not chosen here.
  - The 280-step limit is the one LeRobot's LIBERO integration sets for this suite (ledger D15,
    Verified from code Nov 10); `scripts/run_eval.py` reads it from the environment.
- **Calibration** (needed by GPTQ and whitened SVD only):
  - A **frame** is one recorded moment of a human demonstration: the camera images, the robot
    state and the task instruction at one timestep. It is what the model would see at one decision.
    In the repository a frame is only a pointer, three integers (task, episode, timestep), for
    example (21, 915, 52); the images are loaded from the `lerobot/libero` dataset when needed.
  - The recorded action in the dataset is not used. The model runs one decision on the frame (10
    denoising steps, from fixed noise), and only the inputs to its MLPs are recorded.
  1. Take 256 frames of recorded demonstrations from the 30 tasks of the other three suites (Object, Goal, Long), 8 or 9
     frames per task, drawn by a fixed seed. No frame comes from an evaluated task.
  2. Run the dense model on each frame and record the input of every expert MLP.

     $$1 \text{ frame} = 10 \text{ denoising steps} \times 50 \text{ action tokens} = 500 \text{ input vectors per layer}$$

     $$256 \text{ frames} = 256 \times 500 = 128{,}000 \text{ input vectors per layer}$$

     - Why every layer gets 500 per frame: the 32 layers are stacked, and every token passes through
       all of them at every denoising step. The 500 are not shared out among the layers: each layer
       records its own 500, and they differ between layers, because the layers before it have
       changed the token's vector.
     - What one layer records, as a table $X$: one row per (frame, denoising step, token), one
       column per entry of the vector.

       | Input of | Shape of $X$ |
       | --- | --- |
       | gate and up (they read the same vector, so they share one $X$) | $128{,}000 \times 480$ |
       | down | $128{,}000 \times 1280$ |

  3. Keep only $X^\top X$ per layer (slide 8b). The same file is used by both methods and by every run.
- **Fair comparison**:
  - Every arm gets the same starting scenes and the same flow noise at every decision, so arms are
    compared episode by episode.
  - Every arm runs the same inference code on rebuilt dense weights; only the weights differ.
  - Episodes: 5 tasks drawn by seed x 20 starting scenes for all five arms (100 episodes); the
    quantized arms and dense then ran all 10 tasks x 50 scenes (500 episodes).

(Sources: LIBERO's description is from the benchmark paper, not reopened on Dec 16 (Secondary
report); the Spatial task list is in `src/aec/calibration.py`; the calibration draw is
`analysis/outputs/calibration_libero_spatial.json`.)

### 9b. The pipeline in one picture (next slide after 9; for tracing the flow)

On the slide: the diagram image only (`python analysis/plot_pipeline.py` redraws it).

![Pipeline: calibrate, build the arm, run episodes, analyse](../results/figures/pipeline.png)

- Five arms: r0 is the dense baseline, the other four are the methods of slide 8. Every result is
  an arm minus r0 on the same episodes.
- The compressed form is built, its bytes are checked, and it is expanded back to a dense matrix
  before the model runs. So the saving shown is stored bytes, not speed.

The same flow as text (kept for reference, not for the slide):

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
- How it is measured: for each layer, the relative output error on the recorded inputs $X$.

  $$\text{error} = \frac{\lVert (W - \hat{W})\,X \rVert}{\lVert W\,X \rVert} = \frac{\text{how far the compressed layer's output is from the original's}}{\text{size of the original output}}$$

  - Reading it: 0 is an identical output; 0.092 is an output off by about 9% of its size; 1 is an
    error as large as the output itself.
  - Steps: (1) take the 128,000 recorded inputs per layer from calibration; (2) compress the
    layer's weights with one method at one byte point and rebuild $\hat{W}$; (3) score with the
    formula; (4) repeat for all 32 layers and report the mean, separately for gate and up (which
    share an input) and for down.
  - No robot, no simulator, and each layer is scored on its own with the original model's inputs.
    So it cannot show how the errors of 32 layers combine, how they build up over 10 denoising
    steps, or whether the task still gets done.
  - Three versions, by which frames are scored:

    | Version | Scored on | Purpose |
    | --- | --- | --- |
    | Headline | the frames GPTQ and whitened SVD were fitted on | in-sample, slightly optimistic |
    | Held-out | 256 other frames from the same 30 tasks | shows the optimism is small |
    | Mismatch | held-out frames from LIBERO-Spatial | shows the cost of calibrating out-of-suite |

  (Script: `analysis/expert_output_error.py`; output: `analysis/outputs/expert_output_error.txt`.
  Both norms are computed from $X^\top X$ alone.)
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

- One block: $3 \times 480 \times 1280 = 1{,}843{,}200$ weights; dense bytes $= 1{,}843{,}200 \times 2 = 3{,}686{,}400$ B.
- The block computes $y = W_{\text{down}} \left( \operatorname{act}(W_{\text{gate}}\,x) \odot (W_{\text{up}}\,x) \right)$:
  gate and up read the same 480-wide input, down reads the 1280-wide product.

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

  $$\text{difference} = \text{mean score} = \frac{(\text{arm only}) - (\text{dense only})}{\text{episodes}} = \frac{0 - 69}{100} = -0.69$$

  the same as 16% - 85%. For GPTQ on 500: $(20 - 24) / 500 = -0.008$.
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
  - $\text{episode} = \text{task} \times 1000 + \text{initial state}$, so every (task, initial state) has its own
    number.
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

**Moments and the trace formula (now on slides 8b and 8d; Owen still to review the trace identity).**

> Changed Dec 16: there is no script, so this derivation is on slides 8b and 8d. Owen has not yet
> reviewed the trace identity; this section is the longer version to study from.

Verified by reading `scripts/capture_activations.py`, `src/aec/compress/gptq.py` and
`src/aec/compress/whiten.py` on Dec 16.

- What is captured. For one layer, stack every input vector the MLP saw on the calibration data as
  the rows of X: 128,000 rows (256 frames x 10 denoising steps x 50 action tokens), 480 wide for
  gate and up, 1280 wide for down. The layer's moments are $X^\top X$: one 480 x 480 matrix (gate and up
  share their input) and one 1280 x 1280 matrix (down), per layer. Entry (i, j) is large when input
  dimensions i and j are active together. The file stores the sum $X^\top X$ and the row count.
- Why that is enough. With $\hat{W}$ the compressed weights and $D = W - \hat{W}$, the squared output
  error summed over all calibration inputs is

  $$\lVert X D^\top \rVert_F^2 = \operatorname{tr}\!\left( D\,(X^\top X)\,D^\top \right)$$

  so the inputs enter only through $X^\top X$. The 128,000 vectors are never kept.
- RTN and plain SVD minimize the weight error $\lVert D \rVert$ and treat every input direction as equally
  important. They need no data.
- GPTQ minimizes the trace above on the same grid and the same bytes as RTN. It rounds one input
  column at a time and, after each, shifts the columns not yet rounded to cancel the output error
  just made; the size of each shift comes from the inverse of $X^\top X$ (through a Cholesky factor).
- Whitened SVD writes $X^\top X / n = S S^\top$ (Cholesky), takes the top 99 directions of $WS$ (the output,
  not the weights), then folds the inverse of S back into the second factor. Same bytes as plain
  SVD. If the inputs were equally spread in every direction, S would be a multiple of the identity
  and this would be plain SVD.
- Both add a small constant to the diagonal of $X^\top X$ so the factorization exists (1% of the mean
  diagonal in GPTQ, one millionth in whitened SVD).

**Quantization at 4 bits.** Each row of a matrix is cut into groups of consecutive input columns.
A group stores one BF16 scale $s$; each weight stores a signed $b$-bit code $q$ and is read back as
$\hat{w} = s\,q$:

$$s = \frac{2 \max\lvert w \rvert}{2^b - 1}, \qquad q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right),\ -2^{b-1},\ 2^{b-1} - 1\right)$$

At b = 4 that is 16 levels, codes -8 to 7 (`src/aec/compress/rtn.py`). GPTQ uses the same grid and
the same bytes; it only chooses the codes differently.

$$\text{bytes} = \frac{\text{weights} \times b}{8} + \text{scales} \times 2$$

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

$$\text{bytes} = 2\,r\,(m + n)$$

Gate and up share their input, so they are factored together as one 2560 x 480 matrix; down is
factored on its own, at the same rank (`compress_block` in `src/aec/compress/apply.py`):

| Factored matrix | m x n | Bytes per rank: 2 (m + n) |
| --- | --- | --- |
| gate and up stacked | 2560 x 480 | 2 x 3,040 = 6,080 |
| down | 480 x 1280 | 2 x 1,760 = 3,520 |
| **Block** | | **9,600** |

- Matched rank = largest $r$ with $9{,}600\,r \le 951{,}680$: $r = \lfloor 99.13 \rfloor = 99$, storing 950,400 B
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

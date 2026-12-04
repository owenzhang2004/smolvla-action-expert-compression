# Research record §3, extensions not adopted (archived Dec 4)

Moved verbatim from `docs/research-record.md` §3 on Dec 4, 2026 (round 14 of its correction log). None of it is part of the course deliverable. §3.2 and §3.4 stayed in the record because the design, code and tests cite them.

## 3. Extension scope (beyond Dec 20)

Everything the course deliverable does not commit to, with status and what each needs. Items here are not dropped; they are sequenced after the core.

| Extension | Status | Needs | Notes |
| --- | --- | --- | --- |
| π0.5 (expert 18 blocks, 10 steps, \~430M est.) and GR00T N1.6 (32-block DiT, 4 steps, \~1.4B est.) \[C2\] | Planned, spring | Parameter manifests; CHASE-VLA baselines exist for both | Both score 97–98% on LIBERO in FP16, so damage shows only under shift. π0/π0.5 use bidirectional action attention (from memory, unverified), so the H = 1 prefix-only shortcut does not transfer |
| GR00T N1.7 | Possible | Resolve the 16- vs 32-layer DiT discrepancy by counting | Newer backbone (Cosmos-Reason2-2B); TensorRT export pipeline eases Thor deployment |
| LIBERO-Plus (primary robustness measure) and LIBERO-PRO (object/semantic only) | Planned, spring | Episode budget | Moved out of the course core by the episode arithmetic \[E7\]; compare directly with PIVOT-Q |
| Jetson AGX Thor T4000 latency | Planned, spring | Board access (none found for rent; ask Zhang's lab or buy) | TensorRT, FlashRT and QCRL Thor numbers are baselines; the project's claim is compressed-expert latency, not Thor measurement itself |
| Step-scheduled rank | Gated on per-step importance scores | Per-step sensitivity sweep | Rank is a native runtime knob for factorized weights (contiguous column slice); bit-width needs bit-plane storage. Matched test: schedule with mean rank r̄ vs fixed r̄. Direction measured, not assumed: late steps have the stiffest Jacobian, early errors propagate longest |
| Direction-exchange experiment | Gated on a recovery effect | Recovery pilot | Restore candidate corrective singular components while removing the same number of others; controls: random exchange, singular-value-ordered exchange; evaluate on held-out cases |
| Transported-Jacobian coherence diagnostic | Optional | JVPs along teacher trajectory | Full version of the C index; finite-deletion scores first |
| Recovery-sensitive rank allocation as a method | Gated on recovery pilot | Perturbed-state calibration pool | Counts as a method only if it beats plain distillation on the same perturbed states at equal bytes |
| Prefix-only sampling as a latency baseline | Gated on A10 | Causal-mask verification | If exact, chunk\_size = 1 at H = 1 is free; its latency change also diagnoses whether the expert is weight-bound |
| Dynamic tasks (ReflexBench, DOM) | Future | Adapters for SmolVLA | Static LIBERO cannot show latency mattering \[D6\] |
| Non-NVIDIA edge (Qualcomm IQ10/IQ-9075, Intel B60, Ascend) | Future | Porting off CUDA | Cross-hardware VLA studies exist; a project in itself |
| Real-robot experiments | Future | Robot access | — |
| Custom fused kernels (SVDQuant-style) | Future | CUDA/CUTLASS or Triton on aarch64 | Needed before the residual hybrid can be a speed candidate |

### 3.1 Proposed reframing under evaluation (Nov 6, not adopted)

A brief dated Nov 6 proposes replacing the matched-bytes question with: given a latency budget, which of three efficiency levers (denoising steps K, execution horizon H, weight compression) buys the most closed-loop success, and do they interact? The Course design tab is unchanged; this section records the proposal and its evaluation so the decision can be made after the week-1 checks.

**Cost model behind the three levers (Estimate).** Per episode of T robot steps, time ≈ (T/H) · (t\_VLM + K · t\_step), with t\_step ≈ n\_launch · t\_ℓ + bytes\_moved / B. Steps K scale the expert term linearly and trade discretization error; H scales the number of calls and trades open-loop drift (A5: 80.3% at H = 1 → 51.8% at H = 50); compression scales only bytes\_moved, so its latency effect is bounded by the bandwidth share of t\_step. K and H are inference-time hyperparameters that leave the weights unchanged; compression is the only lever that changes the function computed. Fine-tuning for any lever (few-step distillation, chunk-noise training, QAT) is out of scope: it costs GPU-hours the evaluation needs and confounds lever with training. Calibration (GPTQ, importance-aware SVD on \~256 samples) is the only parameter fitting retained.

| Proposal element | Verdict | Reason |
| --- | --- | --- |
| Old answer is predictable | Partly | W4 near-lossless on other VLAs (B13, C1); SVD collapse was on a backbone, not an expert (C7). A prior, not a result |
| Storage is not a bottleneck | Valid | \~200 MB expert fits anywhere; bytes matter only as bytes moved per step |
| Compression is second-order to K and H | Likely valid, to be measured | H = 5 cuts calls 5×; K 10→4 cuts expert work 2.5×; W4 cuts only the bandwidth share |
| Mechanism: fewer steps → less compounding → ranking may flip | Rejected | δx ≈ Σ h·e\_k. Aligned errors (toy C ≈ 0.94) sum to ≈ e regardless of K; uncorrelated errors shrink as 1/√K with more steps. Replacement hypothesis: at K = 4 the FP16 discretization error grows and masks compressor differences |
| Novelty of steps × H | Overlaps D12 | Coupling Execution Horizon and Sampling Depth (2026) covers steps × H on π0, π0.5, GR00T. New axis here is compression and its interaction; read D12 in full first |
| A100 latency gain from compression | Unverified, decisive | Estimate: \~200 MB bf16 at \~1.5 TB/s ≈ 0.13 ms/step vs \~0.5 ms/step launch overhead. If W4 saves < 10% of t\_step, compression is a success-for-memory lever on A100 and latency claims become Thor projections |
| Power for interactions | Marginal | \~±3.9 pt CI per main effect at 500 paired episodes; interaction is a difference of differences, \~±5.5 pt. Report interactions as CI estimates, not tests |
| Deliverable 3 (prefix calibration at H = 5) | No arm in the matrix | Needs 1–2 prefix-calibrated arms, 500–1,000 episodes |
| Marlin kernel, fused low-rank path, GPTQ-W3 latency | Risky | Hidden size 720/480 is not a 128-multiple (Unverified against Marlin's shape rules); no 3-bit Marlin path; fused low-rank kernel is weeks of work. Use two cuBLAS matmuls under CUDA graphs; W3 = bytes-moved projection only |
| SVD at the W4 byte budget | Likely collapses | Rank ≈ 0.2E. Screen several ranks open-loop; promote survivors. Matched bytes is a leftover of the old framing on a latency frontier |
| Budget | Fits without slack | 133 + 30 + 20 + prefix arms 8–17 + calibration/screens/debug 20–30 ≈ 210–230 of 240 usable GPU-h |

**Cut-down version that fits (Estimate).** Steps {10, 4} × H {1, 5} × {FP16, GPTQ-W4, best SVD rank} = 12 arms + 1 prefix-calibrated arm at H = 5 ≈ 6,500 episodes ≈ 110 GPU-h at 60 s. Scope-cut order: LIBERO-Plus, W3, second SVD rank, K = 4. Never cut FP16, GPTQ-W4, the best SVD arm, the prefix arm, or the paired design. Fallback if week 1 slips past Nov 15: the current Q1 comparison at H = 1, a strict subset of this matrix.

**Decision gate.** Adopt only after week-1 check 7 (A100 latency breakdown with CUDA graphs) shows whether compression moves t\_step, and after D12 is read in full.

**Bridge scope (option, not adopted; superseded by §3.2, adopted Nov 7).** A smaller version of the current core that finishes on time whichever way the decision gate goes. The current core's H = 1, K = 10 rows are a strict subset of the proposed matrix, so the bridge can grow into it.

| Keep | Drop or defer | Add |
| --- | --- | --- |
| R0 FP16 reference | Budget B1 (INT8-equivalent): W8 is near-lossless and low information | Check 7: A100 latency breakdown under CUDA graphs, week 1, \~5 GPU-h |
| Q1 RTN and Q2 GPTQ-W4 at B2 | S3 prefix calibration at H = 1 (move to H = 5 if the reframing is adopted) | Lever test: FP16 at K = 10, 4, 2 on 3 tasks × 10 episodes, \~1 GPU-h |
| S1 plain SVD and S2 importance-aware SVD at B2, after an open-loop rank screen | Gated rows H1, S4, S5 and the recovery study | One H = 5 FP16 arm, 500 episodes, \~8 GPU-h |
| Paired design, storage accounting, spectra, manifest, causal-mask test |  |  |

Cost (Estimate, 60 s/episode): 5 arms × 1,000 episodes = 5,000 episodes ≈ 83 GPU-h, plus \~15 GPU-h of additions, leaving \~140 GPU-h of the 240 usable. If check 7 shows compression saves real time, the reserve funds the K = 4 and H = 5 rows and the prefix arm. If not, the Q1 answer is complete and the step and horizon numbers serve as context.

**Deployment-relevant metrics (tail latency adopted into Course design Q5 and §3.1 on Nov 9; action smoothness still an option).** Two additions computed from runs already in the plan, with no extra episodes. Deployed VLAs treat latency as a pass/fail budget set by the control rate (inference must finish within H/f, the time the current chunk takes to execute), so the worst case matters more than the mean; and compressed weights can add small action noise that shows up as jerky motion before it shows up as failure.

| Metric | Definition | Why it matters | Cost |
| --- | --- | --- | --- |
| Tail latency | p50 and p99 wall-clock per policy call (VLM prefix + K expert steps), CUDA graphs on, per compressor; report jitter as p99 − p50 | A late action is a missed control cycle; deployment budgets are set against the worst case (e.g. Helix's fast loop runs at 200 Hz, a 5 ms budget per cycle) | Timing hooks in the eval harness; no extra GPU-h beyond the latency profile |
| Action smoothness | Mean squared jerk of executed actions, ∑‖a\_{t+1} − 2a\_t + a\_{t−1}‖² / T per episode, paired against FP16 on the same seeds; also the per-step L2 difference from the FP16 action under matched noise | Jerk wears hardware and looks unsafe; it can separate compressors even where success rates tie | Logged actions from existing rollouts; post-hoc analysis only |

Both are Estimate-level rationale until measured; neither changes the success comparison. Sources: [PhAIL](https://arxiv.org/abs/2605.29710) (real-robot evaluation practice, time-to-success), [Helix](https://www.aiwiki.ai/wiki/helix_vla) (control rates).

### 3.3 Stage 2 extension: when does the clock matter? (Option, not adopted; post-Dec 20)

From a brief dated Nov 6. Premise (Verified): standard LIBERO pauses the simulator while the policy computes, so latency never affects success; VLASH measured SmolVLA at 79.0% vs 79.1% under a 3-step delay (D6). Claim to test (Hypothesis): under injected latency on dynamic tasks, the success-vs-latency frontier over K × H × compression reorders relative to the paused clock. A null result is reportable.

**Mechanism to pre-register (Estimate).** With delay d = ⌈latency / control period⌉ and asynchronous execution, the chunk computed from observation o\_t applies from step t + d; steps t..t+d−1 execute the previous chunk's later tokens. The effective open-loop horizon is therefore ≥ d + 1 regardless of the nominal H, which couples latency to horizon and is the route by which the frontier can reorder. Alignment: the new chunk's token d executes at step t + d, since tokens 0..d−1 were planned for steps already past; executing token 0 at t + d would add an artificial d-step staleness. This is the alignment VLASH and real-time chunking describe (Unverified against their code). The control rate is Unverified (D3) and must be read from the env config before d is computed.

**Key risk.** smolvla\_libero was trained on static tasks only; on moving-object tasks FP16 at d = 0 may be near zero, leaving no signal. Mitigation order: (a) tunable dynamics, a target that moves once mid-episode or drifts at speed v, sweeping v and keeping the largest at which FP16 at d = 0 retains ≥ \~70% of its static success; (b) fine-tune the expert on scripted demonstrations (VLM frozen; 2–3 weeks plus GPU-h, Unverified effort); (c) fall back to "direction 2" (cross-step error accumulation plus a per-step compensator), not yet specified.

**Implementation.** Delay wrapper in the LeRobot/LIBERO eval loop (LeRobot's Euler sampler already accepts real-time-chunking arguments, inference\_delay, prev\_chunk\_left\_over and execution\_horizon, in sample\_actions on main at commit d490e47; their semantics are Unverified and may cover part of this): observation o\_t, new chunk applies from t + d, previous chunk keeps executing; optional per-call d sampled from a measured distribution for jitter; must reproduce normal results exactly at d = 0; every policy runs at d = 0 and at its own d to separate "task is hard" from "policy is slow"; sensor noise is a separate knob. Hardware: all episodes on the A100; a Jetson Thor, if available, only times each configuration's forward pass on recorded inputs to supply d; otherwise d is projected from the two-term model calibrated on the A100 profiler and published Thor numbers (B8, B9, B13), reported at d and 1.5d. B9 is discrepant (94 vs 44 ms) so the projection must name its pipeline. Tasks: 2–4 moving-object LIBERO/MuJoCo variants with the speed knob; ReflexBench (D7) is the published alternative and a comparison point. Optional second model: π0.5 via openpi, +3–4 weeks.

**Effort (Estimate, solo, 15–20 h/week after Dec 20).** Delay wrapper 1–2 weeks; dynamic tasks and speed sweep 3–5; fine-tune only if needed 2–3; Thor timing 1–2; main runs 2–3; writing 3–4. Total 3–5 months. Milestones: late Jan wrapper validated, tasks built, sweep done; Feb–Mar fine-tune if needed and timings; Mar–Apr main runs; late Apr–May 2027 draft (June with π0.5). Go/no-go by mid-January, both required: spring compute secured; some dynamic setting gives FP16 a usable d = 0 success.

**Before Dec 20.** After the course harness works (not in week 1), build the delay wrapper beside it and run it on static LIBERO at a few d; little effect is the evidence for the premise. If time allows, prototype one moving-target variant and run FP16 at a few speeds. Stage 1 comes first.

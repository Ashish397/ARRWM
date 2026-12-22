# Paper 2: design advice for an ICML 2027 submission (and what helps the ICLR review)

2026-12-11. Advisory only: nothing here has been run or submitted.
Sources: the submitted tex, `iclr/TODO_paper2.md` (including the Dec 3-8 run logs), `docs/PAPER2_REVIEW_1012.md`, the Dec 11 DMD literature review, the GAN report, Action Forcing's abstract, and the facts in the brief.
Tags: **[E]** means evidence from those files; **[J]** means my judgement.

---

## 0. Where the evidence stands

| Result in the submission | Can it be reused? |
|---|---|
| Every DMD row (the complete model, all ablations, the external comparison's "ours") | **No.** These runs had the teacher leak and bidirectional mask, a misaligned critic, and bf16 weights of which ~72% never moved [E]. In the GAN-off flagship, CARN was exactly the identity [E, Dec 5]: the paper credits gains to CARN that could not have come from it. The ablation rows also came from different recipes [E]. |
| ODE KL vs MSE (3.5% vs 51.4% clean at 6 s) | **Yes, if two free checks pass.** (a) A weight-update audit of the ODE checkpoints against their initialisation, by \|w\| bucket. The ODE config uses `mixed_precision` with bf16 autocast, which suggests fp32 parameters, but this is unverified. At lr 2e-6, bf16 parameters would freeze almost every weight with \|w\| > 5e-4. (b) A config diff showing the two runs differ only in the loss. |
| Teacher-forced vs cache-aligned ODE | **No as a matched claim.** Three confounds [E, TODO]. Present it only as a comparison between recipes. |
| External models (5) and minWM ODE on the panel | **Yes.** Re-score under the single stated rule (local CPU work). |
| 20-step teacher (quarter panel) and undistilled 4-step | **Yes.** The teacher was unaffected by the bugs. |
| TN / CARN mechanism analyses (E1, E3, CARN-A…A4.1, G3) | **Motivation only, not paper evidence.** They come from the leaky, frozen-weight recipe. They still show where to look. TN looked essential: without it the model collapses to blur, and drift is about 40% larger after 18 s [E]. Five GAN-off CARN variants were worse than no CARN, and A4.1 was better on drift at s1000 but oversharpened and lost control [E]. |

**Consequence [J]:** the ICML paper needs a fresh main model and fresh ablations. Plan the hours around that.

---

## 1. Framing

**Decision: one principle, three instances.** Every stage of causal distillation should train the student on the kind of history it will condition on at inference, which is *generated* history, not real history. Generated history brings three measurable failure signatures. Each component removes one of them:

| Signature on generated history | Component | Mechanism metric (direct check, not a proxy score) |
|---|---|---|
| Generated-history targets are ambiguous, so MSE averages them and regional variance collapses (ODE stage) | Local Gaussian KL on cache-path replay of teacher rollouts | Student/teacher regional-variance ratio per chunk depth; band spectrum |
| Aggregate latent statistics creep (mean drift, contrast, texture/TV) under self-conditioning | TN (rolling, position-aligned real-statistics matching) | Mean-drift, contrast and TV ratios vs time to 60 s |
| A structured, model-specific per-step degradation (the 3-vs-1 real-chunk pair signature) | CARN/F | Per-step pair signature (fine-band energy, saturation, colour shift) and how it grows with depth |

**One-sentence claim (fill X and Y from R1–R3):** *"Training a four-step autoregressive world model on statistically anchored, self-degraded generated history delays the onset of failure from X s to Y s, while keeping the teacher's signed, label-free action control."*
The abstract leads with one survival number (time until a rollout first fails), not six axes.

**Distilling Action Forcing is the setting, not a numbered contribution [J].**
- State one measured property: "the distilled student keeps the continuous, signed control interface (reversal, scaling, composition)." Back it with one table (§4).
- Paper 1 is also going to ICML. Cite it anonymously as concurrent work, put it in the supplementary material, and make no claim depend on its acceptance.

**Title [J]:**
- "Cache-Aligned Distillation" is only justified if the matched teacher-forced ODE arm exists, and it does not.
- Suggested title: **"Distilling Few-Step World Models on Generated History"**. An acceptable alternative is "Drift-Aware Distillation of Autoregressive World Models".
- Rename TN. "Temporal Normalization" is taken (ST-Norm, KDD 2021) and reads like a layer; "rolling statistics matching" is descriptive. Express the energy term per element so the weights are O(1). The current (0.9, 0.1, 0.1, 6e-8) looks hand-tuned.

**What CARN is, stated exactly. This needs the researcher's decision.**
- The live recipe (`TN_AD_CARN`: `reverse_noiser_correction_source=f_forward`, `carn_fnoise_prob=0.5`, internalisation 0, evaluation with CARN off) has F *corrupt the committed context during training only*, using the student's own learned one-step drift. Generation is plain.
- If that is the method, call it what it is: **learned self-drift augmentation**. It is the learned, model-specific counterpart of Diffusion-Forcing/GameNGen context noise, with zero inference cost. That is a strength.
- The submitted text describes an inference-time corrector with α ramps and caps. That would be a different method with different ablations.
- Pick one, and make the paper describe exactly what was run.

---

## 2. Experiments that make each contribution undeniable

**Design rules [J]:**
- Every ablation is "complete model minus one thing": same init, code hash, data sampler, seed and steps, final checkpoint at the same step.
- Each arm passes an argcheck: a diff against the full model's resolved config shows only the intended keys.
- Each arm passes an activity check: a 1-node smoke shows the ablated part has zero gradient share and the kept parts are non-zero. The inert-CARN episode is why this check is needed.
- Branch verdicts at s400–600 reversed by s1000 [E, A4.1]. So every arm runs to s1000 and is judged at s1000.

**Shared stationary stage: no, except in one case.** The stationary stage is cheap: 40 generator updates × 95 s ≈ 4–5 node-h, about 12% of a run. Sharing is only legitimate when the ablated component is inactive in the full model's stationary stage.
- TN: active from step 0, and the no-TN failure appeared in stationary [E, E3].
- F: active from step 0 (seed through F).
- MSE init: a different initialisation.
- So none of these can share.
- Sharing is acceptable for rolling-only changes such as the depth schedule or EMA.
- If the researcher independently prefers "F only on generated chunks" (a cleaner story, since there is no drift on real context), then −CARN and Gaussian could branch at s200 and save ~9 node-h. Do not change the method just to save the hours.

**Run list.** Costs come from the brief: a full run ≈ 35 node-h, panel ≈ 6, cheap 60 s stats + action evaluation ≈ 1 per checkpoint. Run strictly in order, each 4-node run only with explicit go.

| # | Run | Question it answers | Node-h | Tier |
|---|---|---|---|---|
| A0 | ODE weight-update audit; KL/MSE config diff; re-score ODE and external rows; written pre-registration (§4) | Is the ODE stage reusable? | 0 | 0 |
| S | 1-node smokes of **every** arm config, using the smoke-bug-hunter checklist, argcheck and activity numbers | Do the arms differ as intended? | ~3 | 0 |
| G | GAN gate: 4-node stationary 0→200 without GAN vs R1's stationary stage; judge 0–18 s on per-direction following (incl. reverse) and blinded videos | GAN in or out (see §3) | ~5 | 0 |
| R1 | **Full model** from the KL ODE, 0→1000; checkpoints every 100; cheap evaluations at 200/400/600/800/1000; panel at 1000 | Main result; noise floor from adjacent checkpoints | ~45 | 1 |
| R2 | **−CARN** (F off), otherwise identical | Contribution 3 | ~42 | 1 |
| R3 | **−TN**, otherwise identical; auto-stop on pre-declared collapse (e.g. TV ratio < 0.6 for 2 evaluations); panel on the last checkpoint | Contribution 2 | 15–42 | 1 |
| R4 | **Gaussian context noise in place of F**: same probability and schedule, per-chunk relative magnitude matched to F's logged change | Learned self-drift vs generic noise augmentation, the obvious reviewer question. Run it only if R2 shows a CARN effect. If R2 shows none, spend these hours on CARN mechanism investigation instead. | ~42 | 2 |
| R5 | **MSE-ODE init → full recipe** | Does contribution 1 survive DMD? Earlier recipe: it washes out at 6 s, and KL starts give later failure onset at 12 s (style +17.7, geometry +19.8, CIs exclude 0) [E] | ~42 | 2 |
| R6 | **Self-Forcing-style baseline from the same teacher** (−TN −CARN; same init, critic and GAN); auto-stop on collapse | The lower anchor, and the "how much do our additions buy" row | 15–42 | 2 |
| T1 | Action-interface tests at 0–6 s, teacher (20-step) vs student: command-scale sweep (0.25/0.5/1.0) and paired F/B and L/R flips on the same context | Is the control interface preserved? | ~4 | 2 |
| T2 | Quarter-panel resample of R1 with new sampling noise | Evaluation-noise floor | ~1.5 | 2 |
| X | Optional: −GAN full arm; −critic arm; a second training seed of R1; matched teacher-forced ODE arm (new GT-context recording ~12–24 on a subset + ODE ~46 + panel) | Confound and generality checks | 42–80 each | 3 |
| C | **Contingency if A0 fails:** rerun the KL ODE (~46 + 6) before R1, and the MSE ODE (~46 + 6) before R5 | — | ~52 each | — |

**Totals:**
- Tier 0 + 1: ≈ 110–140 node-h.
- With Tier 2: ≈ 250–290 node-h.
- If hours run out, the minimum publishable set is **R1 + R2 + R3**. Add R4 before R5, and R5 before R6.

**Run the teacher-forced ODE arm only if R5 shows the ODE choice matters after DMD [J].** Otherwise contribution 1 is "distributional supervision on generated-history targets": the matched KL-vs-MSE result, plus the theory and the variance-collapse measurement. The comparison with minWM-ODE is honestly labelled as a comparison between recipes.

---

## 3. Settling the DMD choices for the main run

- **Stage lengths: keep 200 stationary + 800 rolling (40 + 160 = 200 generator updates) [E/J].**
  - At batch 16 and lr 2e-6, cumulative lr × updates ≈ 4e-4, against 2.4e-4 for Self Forcing. That is within range.
  - Causal Forcing warns against more than ~1K iterations at batch 64.
  - The paper model blurred and drifted after s1000 [E]. Do not extend.
- **Depth curriculum: speed it up and cap it at the claimed horizon [J, from E].**
  - Each arm's collapse point tracked its trained depth: 200→400 branches capped at 13 chunks collapsed at ~15 s [E].
  - The current +3 per 100 steps reaches ~31 chunks (≈ 30 s) only at the very end, so the model barely trains at the headline horizon.
  - Use **+3 per 50 steps from 10 to 34 (reached at ~s600), then hold to s1000**. That gives 400 steps at the 30-s horizon.
  - Expected cost is about +10–15% of rolling time [J]: random depth up to the maximum means the mean prefix grows only from ~10 to ~14 chunks.
  - Headline horizon is 30 s (trained). Present 60 s as "beyond the trained horizon".
- **EMA: track it, do not train on it.**
  - Keep a 0.99 EMA updated on generator steps from s200, on CPU or sharded.
  - Pre-register **raw s1000** as the reported model for every arm.
  - Before any panel evaluation, compare EMA vs raw on R1 using the cheap 60 s and action evaluation only, choose one, and apply that choice to all arms.
  - Reason [J]: EMA is literature-standard and reduces checkpoint noise, but with a depth curriculum it lags behind the current depth.
- **GAN: in, held constant, not claimed. Confirm it with gate G first.**
  - For it: the user's visual judgement, and DMD2/LingBot precedent.
  - Against it [E, old recipe]: it hurt reverse following (B pass 58% → 13% → 1% at GAN ×0/×1/×4) and inflated contrast in a dose-dependent way. Reviewers could also read TN/CARN as "fixing GAN damage".
  - Gate rule: keep the GAN if it does not lower per-direction following (reverse in particular) by more than ~10 points at 0–18 s, and blinded videos prefer it.
  - Re-measure GAN gradient share at batch 16. Probes at one batch size misjudged the safe weight at another by ~3× [E].
  - Report the weight and gradient share. List −GAN as an optional (Tier 3) row.
- **Checkpoints and evaluations:**
  - Lean checkpoints every 100 steps; full checkpoints every 200 (for resume).
  - Cheap evaluation (60 s stats + random-segment action following + videos) at 200/400/600/800/1000 for R1, and at 600/1000 for the ablations.
  - Panel at 1000 only.
  - The stationary s200 is judged on 0–18 s against other s200 checkpoints only.
- **Check the optimiser betas** in the "standard fp32 AdamW": the literature uses (0, 0.999) for both generator and fake score, with clip 10 [E].

---

## 4. Metrics, tables, figures, statistics

**Figure 1, readable in 3 seconds: survival curves.**
- Plot the fraction of the 288 rollouts still jointly clean against time, 0–30 s (60 s shaded as "beyond trained horizon").
- One line each for the full model, −TN, −CARN, Gaussian, MSE-init, and the Self-Forcing baseline, with context-cluster bootstrap bands and a vertical line at the trained horizon.
- Below it, a filmstrip of one context per arm at 0/10/20/30 s (screened for faces).
- Replace the stacked failure bands, whose sum exceeds 100% and cannot be read quickly, with this. Move the stacked bands to the appendix.

**Four tables, one question each:**
1. **Does the student keep the teacher's control?** Columns: teacher (20-step) | undistilled 4-step | KL-ODE | full model.
   - Rows: per-direction pass rate incl. B/BL/BR at 0–6 s; realised-motion ratio student/teacher; flip-test sign agreement; Spearman ρ of realised vs commanded magnitude; real-time factor and speed-up.
   - The teacher degrades within seconds in free rollout [E], so make this comparison at short horizon and say why.
2. **Does each component remove its signature, and does that matter downstream?** Complete-minus-one rows.
   - Columns: the pre-registered primary endpoint, action following, and that component's mechanism metric from §1.
3. **Does the ODE loss matter, at the ODE stage and after DMD?** KL vs MSE at the ODE stage and carried through DMD (R5), with the variance-ratio curve.
4. **Context: open interactive models.**
   - Report 5-axis clean (control, style, geometry, HF, conjuration) at 6/18/30 s and *quality at matched cumulative motion*. Report relocation separately with its camera-motion dependence.
   - Our model moves least [E]. Claim "competitive at matched motion", not "best".

**Statistics (single training seed per arm, disclosed):**
- Unit of analysis: the context (n = 32).
- Paired context-cluster bootstrap CIs for every difference against the full model, with 10k resamples.
- Exact sign test on per-context differences for the primary endpoint; Holm correction across the ablation rows.
- **Pre-register before any panel evaluation** (a timestamped file in the repo):
  - Primary endpoint: cumulative 5-axis clean through the 12–18 s window. The 30 s window is near floor (≤ 5% clean previously), so it has no power.
  - Secondary endpoints: median time-to-failure (Kaplan-Meier), per-axis rates at 6/18/30 s, 60 s statistics.
- Noise floors:
  - adjacent-checkpoint spread of R1 (s800 vs s1000);
  - the evaluation resample T2;
  - the old REP result (±0.02 on the statistics), cited as indicative only.
- **Add one standard metric and one human measure [J]:**
  - FVD on held-out FrodoBots continuations per time window, computed from the existing videos.
  - A blinded 2AFC human preference (full vs each ablation; ≥ 2–3 raters who are not the author; stratified clips with no faces).
  - Bespoke six-axis instruments alone are a reliable reviewer complaint.

---

## 5. Biggest risks to acceptance and how the design pre-empts each

1. **Integrity and timing (highest).**
   - The ICLR version's DMD claims are not supported by its runs.
   - For ICLR now: if any author-response or comment window is open, post a correction listing (i) the DMD bugs, (ii) that CARN was inert in the flagship, and (iii) that the teacher-forced ODE arm was not matched. Otherwise, or in addition, withdraw.
   - **Dual submission:** ICML forbids concurrent review. Check the ICLR 2027 decision date against the ICML deadline. If decisions are not out in time, withdraw from ICLR before submitting.
   - In the ICML paper, add a short appendix on weight-update audits and component-activity checks. It turns the bug history into a rigour signal.
2. **CARN shows no effect in the fixed recipe.** Historically it is the weakest component [E].
   - Pre-empt with R2 + R4 and a mechanism metric (the per-step signature shrinks), pre-registered.
   - Frame the claim narrowly as "learned self-drift beats generic noise augmentation", which is the comparison novelty rests on.
   - Make sure the principle and the abstract still stand on contributions 1 and 2 if the CARN margin is small.
3. **Action response not preserved, reverse especially** (0.75% of the data). Use the direction sampler, show per-direction results with the teacher as reference, and run the T1 scale and flip tests. If reverse stays weak, report it as a limitation tied to data scarcity.
4. **"The model is better only because it moves less."** Action following is inside the primary endpoint, and the external comparison is at matched motion.
5. **Single seed.** Use paired cluster statistics, pre-registration, explicit noise floors, and effect sizes stated relative to those floors. A second R1 seed is the first Tier-3 item if hours appear.
6. **Novelty overlap** (Self Forcing/++, Causal Forcing, minWM, Clean Forcing, LongForcing, Elastic Forcing, TetherCache, Diffusion Forcing/GameNGen noise, Rolling Forcing). Add a one-table positioning: what history each method trains on, what statistics it anchors to, whether its corruption is learned or fixed.
   - TN's distinct claim is the *rolling, position-aligned* reference vs a seed anchor.
   - If a reviewer pushes on it, the already-trained seed-anchor arm (E2) from the old recipe cannot be used. A fresh seed-anchor arm is Tier 3.
7. **One teacher and one training dataset.** Evaluate on four held-out datasets (already in place), scope the title to action-conditioned world models, and state the limitation.
8. **Overclaiming interactivity** (real-time factor 0.33 on a 5090). Report throughput and the speed-up over the teacher; drop "real-time" wording.

**Bottom line:** fix the facts first (A0, the smokes, the GAN gate), then run R1 → R2 → R3, then R4 → R5 → R6 as hours allow. Write the paper around one principle and one survival figure, with each component tied to a measured signature.

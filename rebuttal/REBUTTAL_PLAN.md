# Action Forcing (AAAI-27 #40129): rebuttal plan, by reviewer concern

What the reviewers said and what they need done, plus the status of each answer. Evidence detail,
history and our own housekeeping live in `INTERNAL_NOTES.md`. Reviews verbatim: `AAAI27_reviews.md`.
Drafts: `drafts_v1.md`. Rules: 1,500 characters per review, no links or files, new results allowed.

| Reviewer | Score / conf. | What they say would move them |
|---|---|---|
| bxvi | 6 / 5 (accept) | resolve W1 (instrument definitions, thresholds, human agreement) and W2 (an independent control measurement) |
| GnTf | 5 / 3 | independent grounding evidence, critic inputs clarified, controlled same-data comparisons with context-level uncertainty |
| ruK1 | 5 / 4 | independent checks of PCA vs physical motion; matched-condition comparisons; a real-control mapping |
| 6tm1 | 5 / 3 | "stronger evidence addressing these issues" (PCA generality, evaluation bias, fairness) |
| cUmd | 4 / 5 (reject) | independent validation of the action metric; reference-set sensitivity; novelty vs pose-based labels; missing baselines |

Status key: ✅ have the answer · 🔄 running · ⏳ needs running · ✍️ text only

---

## C1. Controllability readout is circular (all five)
- **bxvi W2 / Q2:** "One independent measurement, such as a second tracker or a classical egomotion estimator
  ... would show the advantage does not depend on training on the metric." Q2: does any part of the readout
  differ from the training pipeline; is there an independent estimator?
- **GnTf W1 / Q1:** "Grounding is measured with the instrument that defines the target ... add independent
  validation using odometry/pose, recorded commands on a suitable subset, or blinded human judgments."
- **ruK1 W1 / Q1:** "Visual odometry, another tracker, or blinded human judgments would provide a useful
  cross-check"; do direction, magnitude and rankings hold?
- **6tm1 W2 / Q2:** the metric "may inherently favor the proposed action space".
- **cUmd W1 / Q1:** validate the action judgments (WorldRoamBench / WBench / blinded humans) "on a small
  sample of existing rollouts"; "cover backward turns"; explain Yume backward-right (SIFT contraction 21/32
  vs PCA backward 1/32), "including failures of the alternative estimator"; Section 4.1's claim that camera
  estimators fail is not quantified.

**Needed:** an independent instrument on generated rollouts; agreement with PCA and unchanged rankings; humans on
contested cells; the Yume BR explanation; failure rates of camera estimators.

| Answer | Status |
|---|---|
| PCA-free SIFT readout on all 3,328 rollouts: ranking holds (Default 65.4% vs minWM 50.4%); 86% verdict agreement; yaw ρ 0.75–0.93 per model | ✅ |
| Yume BR explained: SIFT contraction leaks from turning (Yume contracts on 22/32 pure-right); the turn-robust flow checker confirms Yume does not reverse (43.8% backward correct) | ✅ |
| Optical-flow checker (turn-robust), full panel: Default obey 98.4%, backward 96.9%; minWM 98.4% / 95.8% and WorldPlay 95.3% / 92.7% match us; Yume, WorldCam, Astra fail to reverse (44%, 40%, 19%); verdict agreement with SIFT 87% (κ 0.50), with PCA 82% | ✅ |
| SIFT on generated frames only (context frames dropped), full panel: obey verdicts match the released SIFT on 96.6% of 3,328 rollouts (89–99% per model; WorldCam, with 65 context frames, lowest at 89%); Default 91.8% vs minWM 81.6%; context-frame dilution does not drive the ranking | ✅ |
| Camera-pose checker (Pi3X + VGGT; MegaSaM could not be built on Isambard aarch64) on all 3,840 clips: Default 98.8% direction-correct; verdict agreement with PCA 94% (κ 0.69), with SIFT 88.5%; ranking Kendall τ 0.52–0.55; estimator failure rates are model-dependent (0% on ours, up to 58% on Matrix-Game 2.0), quantifying the 'camera estimators struggle' claim; Yume BR backward 10/32 | ✅ |
| Each instrument's accuracy on real video against gyro and wheels (60 clips, 3,236 chunks of 0.6 s, same chunks for all): yaw direction on clear turns (> 20°/s, n=386): flow 89.9%, PCA 90.7%, SIFT 84.7%, recorded command 78.5%; throttle direction (\|wheel\| > 20 rpm): flow 97.8%, PCA 97.9%, SIFT 94.8%; reverse chunks (n=247): flow 84.6%, PCA 79.4%, SIFT 76.9% | ✅ |
| Blinded human direction study on contested cells + real gold clips | ⏳ (needs raters) |

## C2. Are the PCA axes physical throttle and yaw? (GnTf Q1, ruK1 W1/Q3, 6tm1 W1/Q1)
- **GnTf Q1:** "How are PC1/PC2 assigned to throttle/yaw and oriented in sign? ... report any existing
  quantitative validation ... against odometry, recorded commands, or human direction judgments."
- **ruK1 W1:** "does not show that the same command consistently corresponds to the rover's physical motion".
- **6tm1 W1 / Q1:** do the components "consistently correspond to the same physical actions" across scenes?

**Needed:** sensor validation on real video, by location; how the axes and signs were chosen.

| Answer | Status |
|---|---|
| 1,272 real rides (timing-corrected, INTERNAL_NOTES §14): throttle code vs wheel speed r = 0.72; reverse windows read as backward 85.7%; yaw code vs gyro r = 0.52 (recorded command 0.48); turn direction vs gyro on clear turns 84.7% (command 78.5%); spinning in place 92.6% (command 88.4%). By location and cross-talk: §4.3 (old grid, to re-run) | ✅ |
| Axis assignment by variance rank; sign convention (forward/right positive) stated | ✍️ |

## C3. Real-control mapping and downstream use (ruK1 W3 / Q3)
- "How are PCA actions mapped to real rover controls? Are navigation, planning, or closed-loop results
  available, and how do control and geometry behave beyond six seconds?" Lateral motion, pitch, other cameras
  and robots are untested.

| Answer | Status |
|---|---|
| Linear map (PC0, PC1) → wheel speed (R² 0.43); PC1 matches gyro direction on 84% of clear turns | ✅ |
| No closed-loop / navigation results: scope as short-horizon controllable generation | ✍️ |

## C4. Matched-condition comparisons and component attribution (ruK1 W2/Q2, GnTf W2, bxvi W4)
- **ruK1:** hold Wan2.1, FrodoBots data and compute fixed; compare recorded-action vs latent-action
  supervision; another backbone.
- **GnTf:** "no same-backbone, same-data tests of recorded commands, PCA conditioning without the critic, or a
  learned/dense motion representation".
- **bxvi W4:** single dataset, backbone, 5,000 steps, 6 s horizon; a second dataset or backbone would help.

| Answer | Status |
|---|---|
| No-Critic ablation = same data, same backbone, PCA conditioning without the critic: legitimacy 73% → 17% | ✅ (in supp.) |
| Recorded-action twin, latent-action baseline, second backbone/dataset: not run; scope claims | ✍️ |

## C5. Baseline fairness and scope of comparative claims (bxvi W3/Q3/Q4, 6tm1 W3/Q3, cUmd W3, ruK1 W2)
- **bxvi Q3:** "How were the compass commands calibrated for each baseline, and were any baselines evaluated in
  their own training domain?" **Q4:** are the abstract's "fail to reverse / struggle to stay still" statements
  capability claims or rover-specific?
- **cUmd W3:** "the abstract and discussion should be equally careful" as Sections 4.2 and 4.4.
- **6tm1 Q3:** fairness across interfaces and training data.

| Answer | Status |
|---|---|
| Released default magnitudes; WorldCam step and sign set by inspection; direction compared, not gain; no baseline in its own domain | ✍️ |
| Rover-distribution results, not capability claims; abstract reworded | ✍️ |

## C6. Missing baselines (cUmd W4 / Q4)
- "omit LingBot-World and Matrix-Game 3.0 ... LingBot-World explicitly covers backward navigation and stationary
  observation"; ABot-World-0 and LingBot-World v2 also relevant (July releases). Explain selection and
  constraints, or run a representative checkpoint.

| Answer | Status |
|---|---|
| LingBot-World on panel A: v2 1.3B causal-fast done (flow obey 96.9%, backward 96.9%, i.e. it reverses as well as we do). v1 (Wan2.2 A14B MoE) cancelled 25 Oct by decision: not evaluating a 14B model; answer with v2 1.3B as the representative checkpoint | ✅ |
| Matrix-Game 3.0 on panel A: done (flow obey 91.8%, backward 81.2%; drifts to game-like scenes under sustained turns) | ✅ |
| Legitimacy, final (flow control; submitted / fair scene / fair scene+HF): LingBot v2 25.4 / 25.4 / 22.1; Matrix-Game 3.0 13.8 / 13.8 / 14.2 (Default 71.2 / 65.0 / 56.7; minWM 58.8 / 58.8 / 56.2). Both leave the context's place (45% / 77% vs our 11%) | ✅ |
| Stationary (no-op, paper protocol, parity reproduced on Default/minWM): both hold the camera (movement 2.5 / 2.2; ours 2.3) but freeze the scene (0.0 movers; real 1.1, ours 1.4); LingBot v2 HF failure 47% under no-op. Answers cUmd's "stationary observation" point | ✅ |
| ABot-World-0: dropped (decision 25 Oct); not run | — |

## C7. Scene-change reference set (cUmd W2 / Q2)
- Relocation passes if the last frame matches a real frame *or* another model's frame; seven of our variants are in
  the reference set. "How do scene-change rates and the combined pass rate change when the additional variants
  are removed? Please use the same revised set for every model."

| Answer | Status |
|---|---|
| Recomputed (one seat for our family, every model, submitted control rule): Default 72.5 → 65.8, minWM 59.2 (unchanged); with the fair HF reference too, 57.5 vs 56.7. cUmd's concern is confirmed and must be reported honestly (INTERNAL_NOTES §10) | ✅ (framing decision pending: QUESTIONS Q3) |

## C8. Statistical uncertainty (GnTf W3 / Q3)
- "32 contexts with eight correlated commands ... no confidence intervals or seed variation"; asks for
  context-level bootstrap intervals and run-to-run variation.

| Answer | Status |
|---|---|
| Context-cluster bootstrap CIs (30 contexts, 20k reps) for every rule variant (PCA / SIFT / flow control × submitted / fair references): only SIFT control with submitted references is significant (+15.0 [2.1, 27.5]); with fair references every CI includes 0 (§10–11) | ✅ |
| Seed variation: one run per variant; say so | ✍️ drafted (GnTf) |

## C9. Critic inputs (GnTf W3 / Q2)
- "Equation 12 trains [the critic] with [the action], whereas Eq. 14 applies it without ... If the action enters
  prediction, the critic could copy the command ... State the exact signatures and provide an action/latent-
  shuffling diagnostic."

| Answer | Status |
|---|---|
| The critic receives y in both updates; Eq. 14 typo; target = teacher readout of the generated latent; No-Critic 73 → 17% | ✍️ |
| Shuffle diagnostic (282 held-out windows, 6 timesteps): 91–96% of the critic's throttle prediction variance comes from the latent, 2–6% from the command; with the command shuffled, the prediction still tracks the latent's motion (r 0.79–0.80 vs 0.87–0.89 matched); response slope to the command 0.06–0.13 (copying = 1). Details: `analysis/critic_shuffle/RESULTS.md` | ✅ |

## C10. Reverse oversampling (GnTf W2 / Q4)
- "'less than 1%' describes the raw corpus, not optimizer exposure ... Provide ... the effective post-sampling
  reverse fraction"; does a no-oversampling run exist?

| Answer | Status |
|---|---|
| 5.94% of optimiser samples after 6× oversampling; no run without oversampling | ✍️ |

## C11. "Recorded commands destabilise training" (cUmd Q3, GnTf W2, bxvi minor)
- cUmd: "identify the existing experiment behind the statement ... or revise that statement". GnTf: "says recorded
  commands destabilize training without showing a controlled result". bxvi: "asserted but not quantified".

| Answer | Status |
|---|---|
| Revise to a sourced statement (Hirose et al. 2025: too noisy to train on directly); support with sensor numbers (steering 0 in 60% of windows; PC1 tracks gyro better than the command) | ✍️ (decided) |

## C12. Novelty vs pose-based action labels (cUmd W3 / Q3)
- Yume converts MegaSaM trajectories to commands; GEM uses depth + visual SLAM. "Which advantages over pose-based
  action estimates are demonstrated by the current experiments, and which remain hypotheses?"

| Answer | Status |
|---|---|
| Ours: training-free, signed, composable, no depth/SLAM, recovers reverse (84% of real reverse windows); camera-pose comparison on rollouts doubles as evidence (C1) | ✍️ + C1 |

## C13. Evaluation instruments not assessable from the main PDF (bxvi W1 / Q1, GnTf W3 / Q3)
- bxvi: definitions, thresholds, feature-valid populations and human validation of the five quality signals; an
  agreement rate for the legitimacy score. GnTf: "Are Appendices D–I part of the submission package?"

| Answer | Status |
|---|---|
| Appendices D–I are in the supplementary; human agreement: geometry 0.78, style 0.72, relocation 0.70, conjuration F1 0.89, HF 0.85 | ✍️ |
| Legitimacy-level human agreement: does not exist | ✍️ / ⏳ (could come from the human study) |

## C14. Reported numbers (bxvi minor / Q5)
- "Is the legitimacy gap over the strongest baseline 13 or 14 points, and do Table 1 and Table 3 report the same
  Default checkpoint?" Batch64 geometry vs Default.

| Answer | Status |
|---|---|
| 72.5 − 59.2 = 13.3; same step-5000 checkpoint | ✍️ |
| Batch64 geometry (59/240 vs 38/240): single-seed difference, not interpreted | ✍️ drafted (bxvi) |

## C15. Reproducibility details (bxvi minor)
- Critic architecture, loss weights, λ_act, why eight components, squashing constants in the main text.

| Answer | Status |
|---|---|
| Constants given in the rebuttal: λ_act 0.3 (auxiliary dims 0.1), tanh(PC0/93.7), tanh(PC1/57.7), critic 4-block 3D CNN with 128 channels; the rest promised for camera-ready | ✍️ drafted (bxvi) |

## C16. Reverse response bends towards zero with smaller batch or less critic supervision (bxvi W4)
- "reversal and composition are established only for interpolation within support in one configuration";
  report the command range over which reverse stays reliable.

| Answer | Status |
|---|---|
| Reverse range read from the submitted Fig. 3 (raw per-chunk data is in the now-inaccessible u6ex area, so values are read off the plot, ≈): Default's reverse response is monotone to a commanded ≈ −0.47 (beyond the −0.3 training support), saturating at realised ≈ −0.23, and stays negative with SEM clear of 0 down to −0.72; Batch64 holds ≈ −0.21 to −0.26 throughout; the panel's −0.5 command lies inside the monotone range | ✅ |

---

## Runs in flight / queued
- Done 25 Oct: new-baseline legitimacy + stationary (C6); reverse range (C16). No Isambard jobs running.
- ⏳ Human labels on the 60 real clips (C1); blinded human study on generated rollouts needs raters (C1, C13).
- Done: critic shuffle (C9); PCA-free battery: SIFT, generated-only SIFT, flow, pose, real-clip validation (C1).
- LingBot v1 (14B) dropped by decision: not a fair comparison against a 1.3B backbone; v2 1.3B is the representative.

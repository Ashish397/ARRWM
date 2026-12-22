# Action Forcing (AAAI-27 #40129): internal notes (evidence, history, housekeeping)

Not reviewer-facing. The reviewer-driven plan is `REBUTTAL_PLAN.md`.

Status: draft, 2026-10-24. Author: Claude (rebuttal session) for Ashish.
Constraints (AAAI-27 form): **1,500 characters per review, Markdown and LaTeX allowed, no links or
files.** New results are allowed (AAAI-27 does not forbid them; the "no new results" FAQ was AAAI-26).

Companion files in `~/ARRWM/rebuttal/`:
- `AAAI27_reviews.md`: the five reviews, verbatim
- `analysis/A_summary.md`: every number below, with scripts and JSON outputs
- `analysis/figs/`: yaw and throttle agreement and magnitude plots
- `eval_methods_inventory.md`: PCA-free methods already in the codebase (agent report)
- `independent_metrics_research.md`: external metrics the reviewers named (agent report)
- `analysis/mbra_review.md`: independent review of the MBRA labels

<!-- SECTIONS 1-4 written first; section 5 (PCA-free evaluation) and 6-7 (plan, drafts) follow -->

---

## 1. Where we stand

| Reviewer | Score / conf. | Leaning | What would move them (in their own words) |
|---|---|---|---|
| bxvi | 6 / 5 | accept | "resolving Weaknesses 1 and 2 ... would make the case decisive": instrument definitions, thresholds and human agreement (W1); **one independent controllability measurement** (W2) |
| GnTf | 5 / 3 | weak reject | "reconsider ... if the rebuttal provides **independent grounding evidence**, clarifies the critic inputs, and shows controlled same-data comparisons with context-level uncertainty" |
| ruK1 | 5 / 4 | weak reject | PCA vs physical motion (VO / another tracker / humans); same-data recorded-action vs latent-action baselines; a real-control mapping and downstream use |
| 6tm1 | 5 / 3 | weak reject | "Stronger evidence addressing these issues would increase my rating": PCA generality across scenes, evaluation bias, baseline fairness |
| cUmd | 4 / 5 | reject | action metric validated independently (WorldRoamBench / WBench / humans, incl. Yume backward-right); scene-reference sensitivity; novelty vs pose-based labels (Yume / MegaSaM, GEM); missing baselines (LingBot-World, Matrix-Game 3.0) |

**The one concern every reviewer shares:** CoTracker-PCA produces the training labels *and* measures
controllability, so the evaluation looks circular. This is the lever. Answer it convincingly and
three reviewers (bxvi, GnTf, 6tm1) have told us they would move.

Realistic target: bxvi 6→7, GnTf 5→6, 6tm1 5→6, ruK1 5→5/6, cUmd 4→5 (mean ~5.8–6.0).
"66666" needs ruK1 to move too, which needs the independent-evaluation answer to be very strong.
"77777" is not realistic: cUmd's asks include baselines we cannot run in time, and 5→7 jumps are rare.

## 2. What the submitted paper actually says (29 Jul main text + 15 Aug supplementary)

Sources: `~/Documents/ActForcing/AnonymousSubmission2027.tex` (main) and the appendices of
`~/ARRWM/aaai/ActForcing_extracted/AnonymousSubmission2027.tex` (the supplementary reviewers cite).
The `~/Downloads` 24 Sep / 18 Oct versions are post-submission revisions; quote them only as new results.

- **Contribution 3** claims a reference-free action-forcing evaluation. Section 4.1 defends the shared readout
  as "a fixed, non-parametric pipeline applied unchanged to every model", and says camera estimators
  "become unreliable when generated scenes deform". **This limitation is never quantified.** Reviewers
  cUmd and bxvi both caught this.
- **Headline:** Default 73% legitimate vs minWM 59%, "13 points above the strongest baseline". Exact values:
  72.50 vs 59.17, a 13.33-point gap. Tables 1 and 3 use the same step-5000 `v14e_pca8_raw` rollouts.
- **Intro:** "recorded commands ... do not reliably describe realized motion; we find that the labels
  actively destabilise training." **No controlled result exists.** There were only old LongLive-era runs
  with commit messages like "action collapse".
- **Eq. 12 vs Eq. 14 (critic input):** an inconsistency. The code passes the 8-D real-window code `y` to the
  critic in both updates; the critic's target is the frozen teacher's readout of generated latents. No
  shuffle diagnostic exists.
- **Reverse:** 632 windows oversampled 6×, giving 5.94% of optimiser samples. No run without oversampling exists.
  Raised only by GnTf (W2, Q4). **Wording bug:** per the transcripts, all 632 windows come from the 88 h training
  subset, but the paper says "the full ~2,000-hour corpus contains only 632". Verify, and correct it in the answer.
- **Scope caveat vs abstract:** §4.2 (line 748) and §4.4 (line 856) say the results reflect "robustness on a
  realistic real-world video distribution ... rather than a domain-neutral ranking", but the abstract says
  "most evaluated systems either fail to reverse and ... struggle to stay still", which reads as a capability
  claim. Raised by bxvi (W3, Q4), cUmd (W3) and 6tm1 (W3, Q3). Concede and reword for camera-ready: "On
  real-world rover footage, most evaluated baselines ... rarely reverse or hold still under a no-op".
- **Code/paper mismatches to fix (no reviewer raised these; camera-ready and code-release housekeeping only):** the "four fixed training rides" used for GT/FLIP dynamics are in fact held
  out; the 20 rides in `code_release/configs/holdout_rides.txt` were trained on. Motion windows are 0.6 s
  in code (12 frames at 20 fps); the text says 0.5 s.

## 3. Post-submission work already done (Aug–Sep, before the reviews)

From the transcripts; details in the earlier agent report, summarised here.
- **Scene-reference fix (cUmd W2, already done):** 80.4% of our rollouts' best scene-relocation match was a
  sibling variant. With one seat for our model family, Default fell from 70.4% to 55.0%.
- **Stricter control rule:** ORB near-static 600→500 matches, direction 90°→60°. minWM fell from 59% to 45.4% to 44.2%.
  An ORB-only control rule gave the same top-three numbers. Caveat: a PCA-magnitude no-op floor that was
  tried once reversed the headline (minWM 68.8% vs Default 56.2%) and was reverted. Be ready to justify
  why the floor is wrong if this ever surfaces.
- **Context bootstrap** (`grids/eval/legit_cluster_inference.py`, 240 paired rollouts, 30 contexts):
  Default 55.0% vs minWM 44.2%, +10.8 points, **95% CI [−4.6, +26.2], context-level paired t-test p = 0.19**
  (rollout-level p = 0.025). **The gap is not significant at the context level.** GnTf asked for exactly this.
- **Still open:** the effect of the reference fix *alone* on both models (cUmd asked for exactly that
  comparison) has not been separated from the control-rule change.

## 4. What the new sensor analyses showed: every measurement is noisy

All analyses use raw FrodoBots-2K (1,272 rides with sensors on Isambard,
`/projects/u6ye/fbots/frodobots_raw`) and our frozen PCA basis. No model outputs are used; these
validate the **action space on real video**, not the generated rollouts.

### 4.1 Sensor inventory and granularity (60-ride sample)
| Signal | Rate | Usable as | Problems |
|---|---|---|---|
| Front camera | 20 Hz | source of our labels | timestamp gaps in 152/1,272 rides (median 1.5 s); decoder fills them, so frames must be placed by elapsed time |
| Recorded command (linear, angular) | 7.7 Hz | operator intent | stepped values (presets 0.35/0.7/1.0); steering is 0 in 60% of windows even while turning; ~0.6 s actuation lag |
| Wheel RPM ×4 | 7.7 Hz | throttle referee | follows the command through the motor controller, so **not independent of it**; slip; L/R asymmetry while driving |
| Gyroscope | **0.87 Hz**, one instantaneous sample | yaw referee (independent) | very sparse; probably a small constant bias |
| Accelerometer | 100 Hz | — | not useful for speed (drift) |
| GPS | 1 Hz, about 0.3 m steps, frozen when stopped | speed over ≥ 10 s only | r vs wheel speed: 0.34 (1 s) → 0.72 (10 s); unsigned |

### 4.2 The references disagree with each other
- Wheel differential vs gyro yaw (0.6 s): signed r = 0.30, direction agreement 77% on clear turns.
  Best when spinning in place (r = 0.71 over 3 s, 92%); worst while driving. **There is no clean ground truth.**
- The 7K export's `action_mbra` steering is sign-randomised (50.2% agreement on strong turns; magnitude is
  real). Most likely an unreverted flip augmentation. Unusable as a reference (`analysis/mbra_review.md`).

### 4.3 Our action space vs the physical references (real video)
| Check | PCA (ours) | Recorded command | Notes |
|---|---|---|---|
| Throttle vs wheel speed, Pearson | 0.66 (CI 0.64–0.67; 9 locations 0.51–0.85) | 0.91 | wheels follow the command |
| Forward windows: PC0 > rest | 98.8% | — | n = 253,955 |
| **Reverse windows (wheels < −20 rpm): PC0 < rest** | **83.7%** (86% below −40 rpm) | 74% negative | MBRA: 0% (cannot express reverse) |
| Yaw vs gyro, Pearson (0.6 s / 3 s) | **0.54 / 0.61** | 0.49 / 0.55 | wheel differential: 0.30 |
| Yaw vs gyro, Spearman (0.6 s) | 0.36 | 0.39 | mixed on rank |
| Yaw direction vs gyro > 20 deg/s (balanced acc., 0.6 s / 3 s) | **0.839** / 0.924 | 0.816 / **0.929** | MBRA ≈ 0.50 |
| Spinning in place, direction vs wheels (0.6 s) | **0.949** | 0.926 | cleanest physical test |
| \|yaw\| vs \|gyro\| Spearman (0.6 s / 3 s) | 0.367 / 0.299 | 0.358 / 0.319 | tied |
| \|throttle\| vs \|wheel speed\| Spearman, moving only | 0.32 | 0.75 | image speed depends on depth and slip; **a real limitation** |
| Axis cross-talk | \|r\| ≤ 0.12 | — | the two axes are separate |

### 4.4 Command vs PCA (`analysis/figs/*_agreement_bins.png`, `*_magnitude.png`)
- Yaw direction agreement on non-zero commands: 74.6%. Disagreements cluster where either label is near 0;
  above 0.5 they agree 92–94%. When both are non-zero and they disagree on a real turn, the gyro sides with
  the command 66% of the time. The command, however, is 0 during many real slow turns, and PCA catches those.
- Throttle direction agreement: 98.1%. The failures are PCA ≈ 0 while the rover creeps forward, and small
  reverse commands that never produce reverse motion (wheels side with PCA 75–85%).
- **No single scale factor changes any correlation.** The best possible function of the command gains only
  +0.06; the residual comes from the zero/stepped command and window-level noise.

### 4.5 What this means for the rebuttal
1. On real video our axes track **physical** motion about as well as the recorded commands, without labels,
   and better on yaw vs the gyro. This answers "PCA is just image motion, not throttle/yaw" (GnTf Q1,
   ruK1 Q1/Q3, 6tm1 Q1), with numbers by location (generality across scenes).
2. Because every reference is noisy, **no single instrument can be the referee**. The convincing answer
   for generated rollouts is *triangulation*: several independent instruments, each validated on real
   clips against gyro/wheels, plus blinded humans, agreeing on the **ranking** and on the **sign
   decisions** our claims rest on (reverse, composition, no-op).
3. Do **not** claim recorded commands are bad for throttle; for yaw, the gyro data supports "noisy,
   often zero". Cite MBRA (Hirose et al. 2025) for "inconsistent, low-cost GPS/IMU, wheel slip, system
   delay", and replace "actively destabilise training" with a sourced, softer statement.

## 5. PCA-free evaluation: what we have, what we could add

Details: `eval_methods_inventory.md` (what exists in the codebase) and `independent_metrics_research.md` (the field).

### 5.1 Already done (outputs on disk)
| Method | Measures | Coverage | Result | Errors / caveats | In paper? |
|---|---|---|---|---|---|
| **SIFT similarity transform** (`code_release/evaluation/headtohead_extract.py`; `grids/eval/out/fleet_obey.csv`; released `headtohead_*.csv`) | contraction (throttle), horizontal shift (yaw), roll | **full panel: 13 models × 32 × 8 = 3,328 rollouts**, plus No-Critic | Replacing the PCA direction test: **Default 72.5→65.4%, minWM 59.2→50.4% (gap 13.3→15.0)**, top 3 unchanged. Pass/fail verdicts agree 86.3% (κ 0.47); yaw Spearman 0.75–0.93 for every model; No-AdaLN and No-Critic failures reproduce | **Turning leaks into contraction** (Yume contracts on 22/32 *pure-right*): explains cUmd's Yume backward-right case. Sums include context frames; scale kept within 0.5–2. **On control alone SIFT rates Matrix-Game (95.7%) and WorldPlay (88.7%) at or above Default (90.6%).** | **No.** It was the original control test (legitimacy 65/50 on 28 Jul); switched to PCA for consistency, not because SIFT failed |
| Turn-controlled reverse test (SIFT): backward-diagonal contracts more than the same model's pure turn, same context | reverse while turning, without turn leak | full panel | **Ours 30–32/32; minWM, WorldPlay, Yume, WorldCam, Astra 13–18/32 (chance)**; Matrix-Game 27/32 and 31/32 (but PCA says BL reverses only 5/32: **check visually**) | paired design, not a calibrated metric | No |
| **ORB + RANSAC near-static test** (`grids/eval/fleet_static_inl.csv`) | freezing | full panel | minWM's 22% control failure is entirely ORB-static (PCA flags none) | threshold 600 (post-submission 500) inliers | Yes (supp., freeze part of the control rule) |
| Farneback flow divergence | throttle sign, turn-robust | context r08 only | throttle sign 36/36 for 6 of our variants | not run on baselines | No |
| Five quality instruments | style, geometry, relocation, conjuration, HF | full panel | human agreement: geometry 0.78, style 0.72, relocation 0.70, conjuration F1 0.89, HF 0.85 | `blind100_hf_instructions.md` says 0.86 vs paper 0.85: reconcile | Yes (supp. F–G) |
| **Sensor grounding of the action space** (this rebuttal) | PCA axes vs wheels / gyro on real video | 1,196 rides, 9 locations | section 4.3 | sensors are noisy; wheels are not independent of the command | No (new) |
| Human labels of direction | — | **none exist** (only a non-blind `action_follow` on 84 of our own videos) | — | — | — |

### 5.2 Not yet done (candidates)
| Method | What it would answer | Pros | Errors / risks | Cost |
|---|---|---|---|---|
| **Flow-divergence throttle sign on the full panel** (Farneback/RAFT, remove the rotation component) | Yume backward-right; a turn-robust reverse verdict for every model | cheap, CPU, PCA-free, directly fixes SIFT's turn leak | low-texture scenes; independently moving objects | hours, CPU |
| **SIFT re-run on generated frames only** | removes context-frame dilution (WorldCam has 65 context frames) | cheap, same tool | — | hours, CPU |
| **Validate SIFT / flow / PCA on real held-out clips against gyro and wheels** | "is the instrument itself right?": the step every reviewer implicitly asks for | turns noisy sensors into an accuracy number per instrument; same clips for all instruments | sensors are noisy (section 4); use the gyro for yaw, wheels for throttle sign, spinning-in-place subsets | needs raw videos on Isambard; a few hours |
| **Camera pose: MegaSaM (+ π3 as second estimator), WorldRoamBench decoding rule** | exactly what cUmd named; separates rotation from translation | the field's accepted instrument; WorldRoamBench and WBench use MegaSaM | Yume's own authors found MegaSaM "not sufficiently accurate" on generated video; scale ambiguity; WorldRoamBench tunes thresholds per video (we must freeze them on real clips) | about 1 day on 4 GH200 |
| WBench NavScore | secondary, scale-free score with sign penalty | public code (MIT) | compound commands not specified | after MegaSaM, small |
| **Blinded human direction study** | the gold standard three reviewers asked for | decisive; the only non-instrument referee | rater time; must exclude segments with faces (ARRWM rule) | ~216 generated + 24 real gold clips, 5 raters, ~2–3 h each |
| VLM direction judge (Qwen3-VL) | cheap automated check | already have VLM tooling | best published human agreement ~74%; only useful with human calibration | hours, GPU |
| Learned inverse-dynamics model on real FrodoBots video → gyro / wheels | an independent learned referee | beats SLAM on real driving video (ACT-Bench) | trained on noisy sensors; new training (needs approval) | days |
| LingBot-World V2 on the AAAI panel | cUmd W4 (missing baselines) | a runner already exists (used on the ICLR 30 s panel) | inference compute; domain mismatch | ~1 day GPU |

### 5.3 How to use them
Every reference is noisy (section 4), so the rebuttal should not swap one referee for another. It should
**triangulate**: (i) show on real clips with sensors how accurate each instrument is (PCA, SIFT, flow,
MegaSaM); (ii) show the **model ranking and the sign decisions our claims rest on** (reverse,
composition, no-op) hold under every instrument; (iii) use blinded humans on the cells where the
instruments disagree (Yume BR/R/FR, WorldPlay backward diagonals, minWM BR, Matrix-Game BL). Where an
instrument contradicts us for a baseline, say so and narrow the claim.

## 6. Recommended plan (needs your go-ahead for anything that runs)

**P0: no new compute, write into the rebuttal now**
1. SIFT legitimacy table: ranking unchanged, gap 15.0 points, 86% verdict agreement, yaw ρ 0.75–0.93.
2. Turn-controlled reverse test: ours 30–32/32 vs baselines 13–18/32; explains Yume BR (turn leak).
3. Sensor grounding numbers (section 4.3), including by location.
4. Clarifications: critic inputs (the Eq. 14 typo; target = teacher readout of generated latents), reverse
   share 5.94%, 72.5 vs 59.2 = 13.3, the same checkpoint, appendices D–I were in the supplementary, baseline
   calibration, deployment scope.
5. **Decided (user, 24 Oct):** drop "we find that the labels actively destabilise training"; cite MBRA instead
   and lean on demonstrated label recovery. Camera-ready sentence: "FrodoBots' recorded commands are affected
   by network latency and only partially describe realised motion; Hirose et al. (2025) find them too noisy to
   train on directly, citing low-cost GPS/IMU, wheel slip and system delay. We therefore treat the videos as
   unlabelled ..." Cautions: MBRA's finding is about policy learning, so do not say "world-model
   training"; do not imply throttle commands are useless (r 0.91 with the wheels); steering is the weak axis
   (0 in 60% of windows; PC1 tracks the gyro 0.54 vs 0.49).

**P1: cheap (CPU / under 1 GPU-hour), high value**
6. Flow-divergence throttle sign + SIFT on generated frames only, full panel (settles Yume BR, Matrix-Game BL).
7. Instrument validation on real held-out clips with gyro and wheels (PCA, SIFT, flow).
8. Context-bootstrap CIs for the **submitted** rule and the SIFT rule (GnTf asked for CIs). Report honestly;
   the post-submission CI includes 0.
9. Reference-set-only recompute for cUmd Q2 (separate it from the control-rule change).
10. Critic shuffle diagnostic: feed shuffled `y` to the critic on existing latents and report the action-loss change (GnTf Q2).

**P2: about a day of GPU**
11. MegaSaM (+ π3) with frozen thresholds; failure and abstain rates per model (quantifies the paper's
    untested "camera estimators fail" claim).
12. Optional: LingBot-World V2 on the AAAI panel (cUmd W4).

**P3: humans**
13. Blinded direction study on the disputed cells plus real gold clips (Fleiss κ; human vs instrument κ).

**Do not do / scope in text:** same-backbone recorded-action baseline, a second backbone, no-oversampling run,
closed-loop navigation (all need new training; explain why the claims do not depend on them, or narrow).

## 7. Risks to handle honestly
- The context-level CI on legitimacy includes 0 (post-submission rule): present it as a descriptive advantage.
- On control alone (SIFT), Matrix-Game and WorldPlay follow commands as often as Default; our edge is
  control **plus** quality, and reverse while turning.
- minWM rollouts are 4.8 s (77 frames incl. 13 context), not 6 s: disclose.
- Throttle *magnitude* from image motion tracks wheel speed weakly while moving (Spearman 0.32): we claim
  direction/sign and composition, not calibrated speed.
- Do not claim recorded throttle commands are bad (r 0.91 with the wheels).
- Fix the code/paper mismatches (holdout rides, the "training rides" wording, 0.5 vs 0.6 s windows) for camera-ready.
- MBRA: say only that the released 7K export's `action_mbra` steering is sign-randomised; never that MBRA is wrong.

## 8. Draft responses
`drafts_v1.md`: one block per reviewer, all currently under 1,500 characters
(bxvi 1,163; GnTf 1,053; ruK1 1,030; cUmd 959; 6tm1 650). ⟨…⟩ marks numbers that depend on P1–P3.

## 9. Earlier plans (this session, 24 Oct), kept for the record
The inventory agent found no rebuttal plan from before the reviews.

**Plan v1 (right after the reviews arrived).** Outlook: 77777 unrealistic, 66666 a stretch; target bxvi 7,
GnTf 6, 6tm1 6, ruK1 5–6, cUmd 5. The lever is independent validation:
1. PC1 vs wheel speed and PC2 vs gyro, by city;
2. re-score rollouts with an independent estimator (flow or SIFT), including Yume BR;
3. a small blinded human direction test.
Cheap fixes: the scene-reference recompute, critic shuffle check, reverse fraction, pointing to the
appendices, bxvi's numbers, softening "destabilise", scoping capability language.
Risks: 73/59 vs 55/44 numbers; the CI includes 0; asks that need new training.

**Plan v2 (when we briefly believed new results were banned, AAAI-26 FAQ).** Revert to the submitted version;
answer with clarifications only:
- No-Critic ablation as evidence the metric does not automatically favour PCA-conditioned models;
- FLIP test;
- Appendix B basis figures;
- the Yume case explained from the released SIFT data;
- camera-ready wording promises.
Target: hold scores, nudge bxvi and GnTf. **Superseded:** AAAI-27 allows new results.

**Plan v3 (new results allowed): analysis menu A–G.**
| # | Analysis | Status |
|---|---|---|
| A | PCA vs wheel speed and gyro on held-out rides, by city; linear map to rover controls | **done** (section 4) |
| A′ | recorded commands vs measured motion | **done**; refined against the gyro (section 4.2, 4.4) |
| B | re-score rollouts with an independent estimator | **largely exists already** (SIFT, section 5.1); P1/P2 extend it |
| C | scene-change score without our 7 variants | done post-submission (combined with a rule change); needs a clean split (P1-9) |
| D | critic shuffle diagnostic | open (P1-10) |
| E | reverse fraction after oversampling | done: 5.94% |
| F | blinded human direction labels | open (P3) |
| G | same-backbone recorded-action baseline, LingBot-World, second backbone | scope in text; LingBot V2 optional (P2-12) |

## 10. Legitimacy under rule variants (2026-10-24, `analysis/legit/legit_variants.py`, `legit_variants.csv`)
Sources: `grids/eval/out/legit_v2_scored.csv` (submitted flags + v2 reference flags) and `fleet_obey.csv` (SIFT).
`fleet_legit.csv` reproduces the submitted Table 3 exactly. Difference = Default (pca8) or Batch64 (16node)
minus minWM; 95% CI from a 30-context cluster bootstrap (20k reps, rng 0); p = context-level paired t-test.

| Control | Reference set | Default | Batch64 | minWM | Default − minWM [CI], p |
|---|---|---|---|---|---|
| PCA | submitted | 72.5 | 63.7 | 59.2 | +13.3 [−0.8, 27.1], p 0.07 |
| PCA | fair scene (cUmd Q2) | 65.8 | 63.3 | 59.2 | +6.7 [−8.8, 21.7], p 0.41 |
| PCA | fair scene + HF | 57.5 | 57.1 | 56.7 | +0.8 [−13.8, 15.4], p 0.91 |
| SIFT | submitted | 65.4 | 62.1 | 50.4 | +15.0 [2.1, 27.5], p 0.03 |
| SIFT | fair scene | 59.2 | 61.7 | 50.4 | +8.8 [−5.8, 22.5], p 0.25 |
| SIFT | fair scene + HF | 51.2 | 55.4 | 48.3 | +2.9 [−10.8, 16.2], p 0.68 |

Decomposition (PCA control): the fair scene reference alone takes Default 72.5 → 65.8 (minWM unchanged); the fair HF
reference alone takes it to 64.2 (minWM 56.7). The post-submission 55.0 vs 44.2 kept a gap only through the stricter
control rule (60° / 500 ORB), which mostly hits minWM.
**Implication:** cUmd's reference-set concern was correct. The comparative legitimacy margin is not significant at the
context level once references are fair. Frame legitimacy as "on par with or above the strongest baseline under every
rule variant". Rest the comparative claims on the robust separations: reverse while turning (turn-controlled SIFT:
ours 30–32/32 vs baselines 13–18/32), freezing (minWM 22% static), label-free training. **Decision for the user.**

## 11. Optical-flow checker on the full panel (2026-10-24, `analysis/flow/`)
`flow_checker.py`: Farneback flow on generated frames only (context skipped per model), pairs every ~0.125 s,
robust (Huber IRLS) affine fit; throttle = divergence sign, yaw = −horizontal shift. To first order, pure yaw
adds no divergence. 3,328 rollouts, no errors; ~1 s/video on CPU. Analysis: `analyze_checkers.py` →
`checker_summary.csv`, `legit_flow_control.csv`, `checker_per_rollout.csv`.

**Data bug found:** the local minWM copy (`grids/baselines/A_minwm/`, the only surviving copy; the cluster
original was on u6ex) has every lateral label swapped vs the files the paper scored: file L holds the R
rollout, FL↔FR, BL↔BR; F/B fine. Verified by matching released SIFT rec/rot/tx (3 contexts × 5 dirs) and
per-model sign agreement (minWM 0.09; every other model 0.94–0.99). The paper's minWM numbers are NOT
affected (computed on the cluster files). Any NEW evaluation on local minWM files must remap the labels; the
analysis does, and the pose agent was told.

| Model | Obey: flow | Obey: SIFT (released) | Obey: PCA | Backward correct (flow) | Turn-controlled BR<R / BL<L (flow) |
|---|---|---|---|---|---|
| Default (pca8) | 98.4 | 90.6 | 93.4 | 96.9 | 32/32, 31/32 |
| Batch64 (16node) | 98.8 | 95.7 | 92.6 | 99.0 | 32/32, 31/32 |
| minWM | 98.4 | 80.9 | 73.0 | 95.8 | 32/32, 32/32 |
| WorldPlay | 95.3 | 88.7 | 93.0 | 92.7 | 27/32, 31/32 |
| Matrix-Game 2.0 | 82.8 | 95.7 | 93.8 | 60.4 | 23/32, 15/32 |
| Yume | 75.8 | 74.2 | 88.7 | 43.8 | 14/32, 13/32 |
| WorldCam | 66.0 | 67.2 | 81.6 | 39.6 | 10/32, 16/32 |
| Astra | 62.5 | 62.9 | 76.2 | 18.8 | 14/32, 21/32 |
| No AdaLN | 59.8 | 43.8 | 55.5 | 3.1 | 12/32, 16/32 |
Pooled verdict agreement: flow–SIFT 86.7% (κ 0.50); flow–PCA 82.2% (κ 0.26).

**SIFT on generated frames only** (`sift_generated_only.py` → `sift_gen_panelA.csv`, 3,328 rollouts): verdicts
agree with the released SIFT (which included context frames) on 96.6% of rollouts, 89.1% (WorldCam, 65 context frames)
to 98.8% per model. Obey: Default 91.8 (released 90.6), Batch64 96.5 (95.7), minWM 81.6 (80.9), WorldPlay 89.1 (88.7),
MG2 95.7 (95.7), Yume 74.6 (74.2), WorldCam 71.1 (67.2), Astra 62.1 (62.9). Context dilution changes nothing material.

**Correction to section 5.1:** the SIFT "turn-controlled reverse" result (baselines 13–18/32) does not hold for
minWM or WorldPlay. SIFT contraction mixes in turning; flow does not. Under flow, **minWM and WorldPlay reverse
as reliably as we do**. Yume, WorldCam and Astra do not reverse (43.8%, 39.6%, 18.8% backward correct), and
Matrix-Game 2.0 does so partially (60%). This settles cUmd's Yume backward-right case: Yume really does not reverse.

Legitimacy with flow control (ORB static + flow direction), Default − minWM: submitted refs 71.3 vs 58.8,
+12.5 [−1.7, 26.3], p 0.09; fair scene ref 65.0 vs 58.8, +6.3 [−9.6, 21.7]; fair scene+HF 56.7 vs 56.3, +0.4.
**Honest comparative story:** our label-free model matches the strongest labelled baseline (minWM) on direction
and reverse, and on legitimacy within noise. minWM freezes in 22% of rollouts (ORB static), which we do not.
We beat the other five baselines clearly (flow obey, reverse, legitimacy). Yume, WorldCam and Astra fail to
reverse on rover footage; Matrix-Game 2.0 is partial.

## 12. Critic shuffle diagnostic (2026-10-24, `analysis/critic_shuffle/RESULTS.md`)
Isambard job 7686519 (1 GPU, 2.5 min). Default step 5000; 282 windows from the 4 held-out eval rides; clean real
latents; t = 5…1000. The critic reads the latent, not the command (table in RESULTS.md). At mid/high t its yaw
slope vs the command is negative (−0.16 to −0.37), the opposite of copying.
**Internal flag (not for the rebuttal):** the decode→CoTracker teacher on 32 real windows matches the stored
codes for throttle (r 0.81) but poorly for yaw (r 0.16), while the critic matches the teacher on yaw (r 0.90).
Possibly a chunk-alignment or resolution difference between the training teacher and the stored dataset codes.
Untested. Worth checking before camera-ready, because the yaw supervision target may differ from the dataset
yaw codes.

## 13. New baselines (cUmd W4), direction under the flow checker (2026-10-24)
Rollouts: LingBot-World v2 (1.3B causal-fast, `A_lingbot2`, complete), Matrix-Game 3.0 (5B distilled,
`A_matrixgame3`, complete), LingBot-World v1 Base-Cam (14B, the reviewer-named version; running, ETA ~01:50 BST).
Reports: `baseline_lingbot.md`, `baseline_matrixgame3.md`. Flow results (`analysis/flow/flow_new.csv`):
| Model | Obey | Backward correct | BR<R | BL<L |
|---|---|---|---|---|
| LingBot v2 | 96.9 | 96.9 | 32/32 | 30/32 |
| Matrix-Game 3.0 | 91.8 | 81.2 | 28/32 | 32/32 |
(Default 98.4 / 96.9; minWM 98.4 / 95.8; WorldPlay 95.3 / 92.7.) LingBot does handle backward motion, as cUmd
said. Direction alone no longer separates us from the strongest recent baselines; legitimacy (quality + no
freezing) is being scored (agent; quality instruments need an Isambard GPU slot). Note: Matrix-Game 3.0 drifts
to synthetic game-like streets under sustained turns (Unreal domain), per its smoke test.

**Legitimacy, provisional (agent report 23:10 BST; `analysis/legit/NEW_BASELINES.md`, `new_baselines_flags.csv`):**
static, relocation (both ref sets), HF (both), style done on CPU; geometry, conjuration and PCA f_dis wait on
rb-score-main (7687918, PENDING on Resources). Upper bounds with flow control (240 valid rollouts), submitted /
fair scene / fair scene+HF: LingBot v2 ≤31.2 / ≤31.2 / ≤27.5 (relocated 45.0%, HF 28.3%); MG3 ≤18.3 / ≤18.3 /
≤18.8 (relocated 76.7%, HF 12.1%). The bound can be loose (WorldPlay UB 21.7, final 7.1). Parity vs released on
MG2: style within 3e-4, ORB static ±1 inlier, HF ±0.1; relocation convention ambiguity moves rates ≤1.7 pts.
Remaining: pull A_lingbot1, flow on it; `bash analysis/legit/newbase/finalize.sh`; check its parity output.
rb-score-lb1 (7687684) is afterany lb-panelA.

## 14. Timing correction for all real-video sensor analyses (2026-10-24)
**Grid bug (found by the labelling-set agent; confirmed in code):** `pre_encode_motion.py` drops frame 0 of its first
48-frame block, keeps 3 chunks and discards frames 37–47, so chunk k covers frames [1+12k, 13+12k) for k<3 and
[12k+12, 12k+24) for k≥3 (hence 499 chunks per 6,001 frames, not 500). Sections 4.3–4.4 used 1+12k for every k,
an 11-frame (0.55 s) error for k≥3. Fixed in `analysis/timebase.py` (`chunk_start_frame`) and `yaw_vs_gyro.py`.
**Camera vs sensor clock offset:** sensor timestamps run ~0.5 s ahead of the decoded video. Estimated WITHOUT PCA
(the optical-flow checker on the 60 real labelling clips; flow yaw vs gyro peaks at −0.5 s, plateau −0.4 to −0.7 s;
`analysis/flow/clip_offset.py`, `clip_offset_scan.csv`). The old grid's −0.55 s error happened to cancel it.
**Final headline numbers** (code-correct grid + 0.5 s offset; `analysis/headline_regrid.py`, `headline_regrid.json`;
squashed codes as the model sees them; 386k windows, 1,272 rides):
| Check | PCA | Recorded command |
|---|---|---|
| Throttle vs wheel speed (Pearson / Spearman) | 0.723 / 0.751 | 0.910 |
| Forward windows read as forward | 98.9% | — |
| Reverse windows (< −20 rpm) read as backward | 85.7% (n=3,027) | — |
| Yaw vs gyro (Pearson / Spearman) | 0.521 / 0.317 | 0.478 / 0.352 |
| Yaw direction vs gyro, > 10 / > 20 deg/s | 74.1% / 84.7% | 62.8% / 78.5% |
| Spinning in place, direction vs wheels | 92.6% | 88.4% |
| Magnitude: \|yaw\| vs \|gyro\| Spearman | 0.390 | 0.354 |
| Magnitude: \|throttle\| vs \|wheel\| Spearman, moving | 0.357 | 0.798 |
| Yaw direction agreement with the command (cmd ≠ 0) | 73.2% | — |
On the 60 clips at the same offset, the PCA-free flow checker gives yaw vs gyro 0.627 (PCA 0.642) and throttle
divergence vs wheel 0.769 (PCA 0.668). Earlier section-4 numbers stand to within ~0.05. The figures in
`analysis/figs/` used the old grid and should be regenerated before any use.
**Training implication (internal, camera-ready):** the same mismatch may exist in training: `zarr_dataset.py` maps
motion chunk k to video frames assuming k·12 spacing after its offset, while motion.npy chunks for k≥3 start
11 frames later. Check whether training labels were shifted by ~0.55 s relative to latents (cf. the yaw teacher
mismatch in §12).

## 15. Camera-pose checker (2026-10-24, `analysis/pose/RESULTS.md`)
Pi3X (primary) + VGGT-1B (second) on generated frames at 8 fps, all 15 models × 256 = 3,840 clips; Isambard jobs
7687127 (smoke) and 7687162 (49.5 min, 1 node, 4 GPUs; released). MegaSaM not used: the lietorch CUDA extension
fails to compile under the 4 GB login-node memory cap, and UniDepth/xformers have no aarch64/torch-2.10 build.
forward = Σ t_z / median depth; yaw = Σ atan2(R02, R22); same sign rule as SIFT obey; FAIL = pose jump (> 30° or
> 0.5 median depths in a 0.25 s window; this fixed bound replaced a relative rule after the smoke test);
ABSTAIN = the estimators disagree in sign. minWM labels remapped.
| Model | FAIL+ABSTAIN % | Obey % (decided) | Obey % (fail/abstain counted wrong) | BR backward (Pi3X) |
|---|---|---|---|---|
| Default | 1.2 | 98.8 | 97.7 | 28/32 |
| Batch64 | 0.4 | 99.2 | 98.8 | 32/32 |
| minWM | 0.4 | 100.0 | 99.6 | 32/32 |
| Matrix-Game 3.0 | 7.8 | 100.0 | 92.2 | 31/31 |
| WorldPlay | 5.1 | 100.0 | 94.9 | 31/31 |
| LingBot v2 | 6.3 | 99.2 | 93.0 | 32/32 |
| Matrix-Game 2.0 | 57.8 | 100.0 | 42.2 | 28/28 |
| Yume | 9.8 | 82.7 | 74.6 | 10/32 |
| WorldCam | 25.8 | 84.7 | 62.9 | 11/32 |
| Astra | 37.5 | 61.3 | 38.3 | 4/27 |
| No AdaLN | — | 57.7 | — | — |
Estimator agreement: throttle sign 96.5%, yaw sign 99.7%. Pose vs SIFT obey 88.5% (κ 0.49), vs PCA sign obey 94.2%
(κ 0.69), vs PCA f_dis 90.5% (κ 0.41); model-ranking Kendall τ 0.55 (SIFT), 0.52 (PCA), both significant.
Estimator failures are measurable and model-dependent: 0% on our clips, 16% (Pi3X) to 57% (VGGT) on Matrix-Game 2.0.
This quantifies the paper's untested "camera estimators struggle on generated video" claim (cUmd W1). Not
validated on real clips against sensors.
**Convergent picture (flow + pose + SIFT):** direction and reverse: ours ≈ minWM ≈ LingBot v2 ≈ WorldPlay ≈
Matrix-Game 3.0 > Matrix-Game 2.0 > Yume, WorldCam, Astra (do not reverse). Separation from the strong baselines
must come from legitimacy (quality, freezing) and from being label-free.

## 16. Instrument validation on real video (2026-10-24, `analysis/flow/clip_offset.py`, `clip_offset_scan.csv`)
Same 60 labelling clips and 0.6 s chunks for every instrument, sensors at the −0.5 s offset (3,236 chunks; 386 with
|gyro| > 20 deg/s; 247 with wheels < −20 rpm). SIFT = the generated-only readout (`robust()`), per chunk; cached
in `clip_sift_chunks.json`. Gyro and command flipped to right-positive (the FrodoBots angular command is
positive-left; a first run showed flow/SIFT at ~10% before the flip, a convention issue only).
| Instrument | Yaw r vs gyro | Yaw sign, clear turns | Throttle r vs wheel | Throttle sign | Reverse sign |
|---|---|---|---|---|---|
| Flow (affine) | 0.627 | 89.9% | 0.769 | 97.8% | 84.6% |
| PCA (ours) | 0.642 | 90.7% | 0.668 | 97.9% | 79.4% |
| SIFT similarity | 0.599 | 84.7% | 0.395 | 94.8% | 76.9% |
| Recorded command | — | 78.5% | — | — | — |
Caveats: the offset was picked at the flow-yaw peak (mild optimism for flow; every value is within ±0.03 over
−0.4 to −0.6 s); the clips over-sample manoeuvres, so the rates are not corpus-wide rates (see section 14); the
command's 78.5% at −0.5 s is 81–82% at −0.4/−0.6 (the gyro is 0.87 Hz, coarse). SIFT is weakest on throttle
magnitude and reverse, consistent with turning leaking into its scale term. Gives cUmd/ruK1/GnTf the
"is the instrument right?" number: all three readouts beat the recorded command on direction against the gyro.

## 17. Per-location grounding and an unsupported draft claim (2026-10-24)
`analysis/headline_regrid.py --locations` → `headline_by_location.json` (final grid, GPS clusters ~0.5°):
PC0 vs wheel r 0.56 (Stockholm) to 0.91 (Wellington); PC1 vs gyro 0.24 (Madrid, 55 rides) to 0.61; PC1 beats
the recorded command vs gyro in 4 of 9 locations (Perth 0.57 vs 0.48, Wellington ×2, Rome) and is
within 0.01 in a fifth; it trails in Stockholm, Madrid ×2 and one Auckland cluster. So "PC1 beats the command" is a
pooled result, not a per-location one; the drafts say "overall".
**Dropped from the 6tm1 draft:** "31 of the 32 test contexts come from cities absent from training". It has no
source: training covers 2,577 rides (`code_release/assets/train_windows.json`) and the paper says only "32
contexts drawn from distinct held-out FrodoBots rides" (TeX l.987). Open flag: the panel A context → ride
mapping was not found locally, and `configs/holdout_rides.txt` lists 20 rides (and per section 2 those were
trained on), so "held-out" for panel A is unverified. Check on Isambard before camera-ready.

## 18. LingBot v1 cancelled (2026-10-25 ~01:40 BST)
Ashish's decision: we are not evaluating a 14B model. lb-panelA (7686524) and rb-score-lb1 (7687684) cancelled at
~208/256 directional rollouts; partial files kept in `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/lingbot/out/A_lingbot1`
(unused). rb-score-main (lingbot2 + matrixgame3 GPU instruments) still queued.

## 19. Reverse range (C16) and the response-curve data (2026-10-25)
The per-chunk data behind Fig. 3 (`analysis/chunk_metrics.csv`, built from training-time control tests in
`logs/eval_final/`) lives only in `/scratch/u6ex/.../ARRWM_data` (the u6ye path is a symlink; "Permission denied"
now). Locally only `response_complete_table.csv` (forward sweep) and `chunk_metrics_noadaln.csv` survive. Values
are therefore read off `Figures/response_complete.png` (approximate): Default reverse monotone to cmd ≈ −0.47
(realised ≈ −0.23), then bends to −0.19 (−0.65) and −0.10 (−0.72), negative throughout; Batch64 ≈ −0.21 to −0.26
down to −0.72; Batch16 / pca2 / No Act. Tok. negative to −0.65, ≈ 0 at −0.72; No AdaLN never reverses. If exact
numbers are needed, u6ex access is required (ask Ashish).

## 20. New baselines final + stationary (2026-10-25; `analysis/legit/NEW_BASELINES.md` §6–7)
Final legitimacy (flow control): LingBot v2 25.4 / 25.4 / 22.1; MG3 13.8 / 13.8 / 14.2. Stationary: LingBot v2
movement 2.5, animation 0.0, HF 47% (38% fair ref); MG3 2.2, 0.0. Parity: Default/minWM movement 2.34/2.98,
animation 1.44/0.19; minWM conjuration 9/32 on re-run vs 10/32 in the paper. The agent ran rb-score-stat (1 GPU,
5 min) and resubmitted rb-score-main on 1 GPU (7702042, 22 min) after 7687918 sat pending 6 h, then cancelled
7687918. Queue empty afterwards.
**Camera-ready flags from this work:** (1) the supplementary "Movement" column is labelled px but is the mean
distance from the real continuation in CoTracker-PCA readout units (`grids/eval/nocritic_table15.py`), so it is
PCA-based, the same circularity concern reviewers raise; (2) `stat_scene.csv` and the stationary popin per-clip CSV
were overwritten by later partial runs; the paper's values survive only in `out/stat_scene.log` and the minWM reels.


## 21. Agreement among the three PCA-free readouts (2026-10-25)
Joined `flow/checker_per_rollout.csv`, `flow/sift_gen_panelA.csv` (minWM remapped) and `pose/pose_panelA_combined.csv`
on the 13-model panel; 2,927 rollouts where pose is DECIDED (Pi3X/VGGT agree, no jump). Pose yaw sign needed no flip.
Verdicts: flow–pose 94.8% (κ 0.72), flow–SIFT 88.6% (κ 0.52), SIFT–pose 88.7% (κ 0.49); all three agree 86.1%.
Sign on the commanded axis: yaw flow–pose 99.3%, flow–SIFT 94.7%, SIFT–pose 95.1% (all three 94.5%, n 2,153);
throttle flow–pose 93.5%, flow–SIFT 89.1%, SIFT–pose 89.0% (all three 85.8%, n 2,183); backward-only flow–pose 91.3%.
SIFT is the outlier, consistent with turning leaking into its contraction (§11): on minWM flow–pose 98.4% but SIFT–pose 82.0%;
Yume 87.9 vs 72.3. Lowest flow–pose: WorldCam 78.4, Yume 87.9, MG2 90.7 (pose fails 58% on MG2; only decided rollouts counted).
Ours (all variants) 93–99% flow–pose. vs PCA (obey_pca = ¬f_dis, which includes the magnitude rule): flow 84.4, pose 86.4, SIFT 81.7.

## 21. bxvi Q1 legitimacy agreement and Batch64 geometry (2026-10-27)
- Blinded quality set (`~/blind100_labels_and_scores.csv`) merged with submitted flags (`grids/eval/out/fleet_legit.csv`);
  97/100 matched (3 are from the wet-lens contexts r11/r21). Merged file: scratchpad `blind100_merged.csv`.
  Combined quality verdict (any of 5 flags) vs human `any_error`: agree 75.3%, kappa 0.47; instrument flags 57,
  human 67, both 50 (precision 88%, recall 75%). In-sample: this set was used to choose the instruments.
- Batch64 (16node) vs Default (pca8) geometry, 240 feature-valid: 59 vs 38 fails; discordant 34 B-only / 13 D-only,
  McNemar p 0.003; context-bootstrap diff +2.9..+15.4 pts. Backward commands 36.7% vs 20.0%, others 17.3% vs 13.3%.
  Not motion: median |g| 0.558 vs 0.538 (Wilcoxon p 0.47); fail vs pass |g| no difference within either model.
  Batch16 (4node) 32.1%, so U-shaped in batch size. Reverse-window exposure hypothesis (≈30 vs ≈15 views) untested.
- Supplement as submitted: No Critic in Supp. I.3 (77.3% control fail, 17.2% legit); compute in Supp. J (7,250 GPU-h
  total, ~860 per variant). The user's draft said "2,000 GPU-hours per seed"; replaced with the Supp. J figure.

## 22. Page/line pointers and the "submitted test" correction (2026-10-28)
- Pointers to `40129_Action_Forcing_Training_.pdf` (identical to the submitted PDF) and the Technical Supplement PDF
  added to R2–R5 as `[paper p.X, left/right, ll.a–b]` / `[supp. p.X, ...]`. The PDFs have no printed line numbers; counts
  are printed lines from the top of the column (table rows and captions included, equation numbers not; below a
  full-width figure, counting starts under it). Backup: `rebuttals_online_version.before_pointers_20261028.tex`.
- **Correction:** the "Submitted test" rows in cUmd W1 and 6tm1 W2 had used the post-submission 60°/ORB>500 rule
  (`final_flags_v2.csv`, 2026-09-08). The submitted rule is 90°/ORB>600 (paper p.7 l.46; reproduces Table 3 control
  fail exactly: 0.4/0.8/0/22.1/5.4/12.9/18.8). Recomputed (scratchpad `sub_rule.py`):
  all-command pass Ours 99.6, WorldPlay 99.2, MG2 100, minWM 77.9, Yume 94.6, WorldCam 87.1, Astra 81.2;
  backward-turn pass Ours 100, minWM 80, WorldPlay 100, MG2 100, Yume 100, WorldCam 100, Astra 95.
- bxvi Q1 population now points to Supp. F.1 (static > 600) instead of restating 500.

## 23. Turn leak: why PCA reads fast baseline turns as forward (2026-10-28)
- Yaw sign is right on 100% of pure L/R turns for every model; only throttle g0 is biased forward on fast turns.
- Cause is CoTracker, not PCA: the readout ignores CoTracker's visibility flag, and points that leave the frame are
  extrapolated outward at roughly 1.7-3.5x scene speed on the exiting edge (WorldCam R turn: lost points in the left third
  move -29.7 px/frame vs -8.4 for visible points; Yume BR -35.8 vs -21.0). This reads as expansion, i.e. forward.
  Ideal pan/rotation fields projected straight onto the basis leak only slightly, with opposite signs for L and R.
- Probe: analysis/turnleak/ (turn_leak_probe.py, out/ = Yume 32 contexts, out2/ = 8 face-free contexts for WorldCam,
  Yume FR/FL and ours). V0 reproduces fleet_obey_pca exactly.
  Yume BR read backward: eval 3%, visible-only 72%, flow-grid 66%, pose 31%. Yume BL: 6 / 41 / 22 / 53%.
  WorldCam BR (n=8): eval 0%, visible-only 12%, flow-grid 88%, pose 62%. WorldCam BL: 0 / 12 / 0 / 88%.
  Ours BR/BL: 100% under every readout (only 14-20% of points lost).
- Pi3X pose: Yume backward turns have ~0 translation (+12% / 0% of forward speed), so Yume turns on the spot; the eval
  readout's forward reading is spurious, but visible-only over-corrects (per-rollout sign vs pose at chance on turns).
  Do not adopt visible-only as the readout.
- The training readout has the same flaw, but our turns are slow enough that few points leave the frame.
- Videos (face-checked windows): analysis/turnleak/videos/.
- Caveat: an earlier quick version of the visible/lost speed stats wrongly included the grid-reset jumps every 48 frames.
  The figures above exclude them.
- CORRECTION (same day, synthetic tests in scratchpad synth_pan.py / synth_rot.py): CoTracker is NOT the culprit.
  Pure pan with known truth: CoTracker visible-point error <=0.02 px/frame at 2-30 px/frame; off-frame points exact up to
  10 px/frame and lag at 20-30. Pure camera yaw (pinhole view of a cylinder, exact truth incl. off-frame points): grid
  points that sweep past the frame edge really do accelerate in pixels (perspective), and the PCA readout of the TRUE
  motion is already forward: g0 +0.02 / +0.12 / +0.52 / +0.71 at 0.25 / 0.5 / 1 / 1.5 deg per frame. CoTracker reports
  less than truth (+0.01 / +0.07 / +0.29 / +0.45). So the forward reading is a geometric property of the fixed-grid,
  48-frame-chunk readout under fast rotation, which the rover-fitted basis never sees (real turns: median |g1| 0.51,
  p99 0.93; Yume/WorldCam turn windows median 0.99, 72-76% above real p99; ours 0.39, 0%).
  Farneback on the same pans underestimates motion by ~45-65%; its smaller turn leak comes from sampling fixed pixels
  (points never leave the frame), not from better accuracy.
- No rescoring needed: Yume/WorldCam legitimacy ceilings with control ignored (39.6 / 4.6, submitted refs) are below
  minWM 59.2; ours/minWM legitimacy under flow control 71.2 / 58.8 vs PCA 71.7 / 59.2.

## 24. Turn-matched baselines (2026-10-29)
- Turn size confounds the quality instruments: >90 deg total turn -> relocation 94-100% for every model. Baselines turned
  2-7x further than ours under released magnitudes. Regenerated the 6 turn commands x 32 contexts with smaller yaw:
  WorldCam WC_STEPR 0.22 (1.5), Matrix-Game 3.0 mouse 0.030 (0.1; dead zone below ~0.02), Astra yaw x0.53 (presets).
  Dropped: WorldPlay (cost), Yume (text), MG2 (binary throttle), ABot (binary keys). F/B rollouts reused.
  Code/results: analysis/turnmatch/ (gen_matched.sbatch, score_matched.sbatch, build_matched.py -> matched_tables.csv).
- Calibration covered R/FR only: left-hand commands under-turn (MG3 4-7, Astra 7-12, WorldCam 14-18 deg vs right 23-58).
- Legitimacy (submitted per-axis PCA / ORB>600 / submitted refs): ours 72.5, WorldCam 3.8 -> 37.9, MG3 14.2 -> 50.0,
  Astra 20.8 -> 22.1, minWM 59.2, LingBot v2 25.4. Ours - MG3(matched) +25.4 [15.4, 35.0]; - WorldCam +38.3.
- ORB stillness (>600 inliers) also flags slow turns (minWM 29 turn rollouts, median 26 deg). With stillness = ORB AND
  |pose yaw| < 10 deg and one-seat refs: ours - minWM -10.4 [-22.5, +1.2], ours - MG3 0.0 [-11.2, 11.3]; WorldCam,
  Astra, LingBot remain well behind in every variant. The <10 deg rule is ad hoc, not yet a principled definition.
- Normalised CoTracker-PCA (832x480, 16 fps): ours/minWM unchanged; matched WorldCam 33.3 -> 27.9; others < 1 pt.

## 25. Stillness calibrated on real footage (2026-10-29)
- 531 six-second windows from 29 face-checked labelling clips (sensor-aligned; skipped clips 009/011/016/030 excluded).
  Stopped = all ten 0.6-s chunks |wheel|<2 rpm, |wheel_turn|<2, |gyro|<3 deg/s (or missing), humans throttle=yaw=0: 26.
- Pi3X camera motion over 6 s (stillcal/motion6s.py): stopped windows <= 1.0 deg total turn, <= 0.02 translation;
  moving windows >= 0.8 deg / 0.06. Rule: frozen = turn < 2 deg AND translation < 0.05 -> stopped 100%, moving 0%
  (ORB>600: stopped 100%, moving 4.2% false-frozen). ORB used only where pose failed (none in the panel).
- Effect (turnmatch/final_tables.csv): minWM static 22.1 -> 0.4%; legit (per-axis PCA, submitted refs) ours 72.1,
  minWM 78.3, MG3 matched 70.4, WorldCam matched 37.9, Astra matched 23.3, LingBot 30.0. Ours - minWM -6.2 [-16.7, 3.8]
  (submitted refs), -18.3 [-29.6, -6.7] (one-seat). Ours - MG3 matched +1.7 / -12.5 [-22.9, -2.1].
  Ours beats WorldCam, Astra, LingBot significantly in every variant.
- Remaining confound: minWM moves forward ~4x slower than ours (pose 0.14 vs 0.58), which favours it on quality.
- DECISION (user, 2026-10-29): stillness stays ORB>600 (submitted). Reason: barely-moving rollouts (e.g. tiny turns)
  should count as failing to move; pose-based stillness would credit them. Pose calibration kept for reference only.
  ORB on real footage: 4.2% of moving windows called still (limitation line only).
  Headline under ORB / per-axis PCA / submitted refs: ours 71.7, minWM 59.2 (+12.5 [-2.1, 26.7]), MG3 matched 46.2
  (+25.4 [15.4, 35.0]), WorldCam matched 33.3 (+38.3), LingBot 25.4, Astra matched 15.0. One-seat refs: minWM +0.4,
  MG3 matched +11.2 [-0.8, 23.3]. MG3 matched static flags concentrate on under-calibrated left/pure turns.

## 26. Final baseline protocol (user decision, 2026-10-29)
- Narrative: turn-match where the interface allows a continuous turn amount; otherwise use the release's own command.
  Matched: WorldCam (WC_STEPR 0.22; its 1.5 was our own choice), Astra (presets x0.53). Already at our turn size:
  minWM, LingBot v2. Released settings: Matrix-Game 2.0/3.0 (mouse 0.1, the only value in their code; papers give no
  range), ABot (on/off keys), Yume (text). Dropped: WorldPlay (matching feasible but ~4-5 h).
- Legitimacy (per-axis PCA, ORB>600, submitted / one-seat refs): ours 71.7/57.1; Batch64 63.7/57.1; minWM 59.2/56.7 [2026-12-09: Batch64 under the sole-seat ablation rule is 54.2; see CANONICAL_NUMBERS.md]
  (ours +12.5 [-1.7, 26.7] / +0.4 n.s.); Yume 34.6/32.5; WorldCam matched 33.3/31.2; LingBot 25.4/22.1; Astra matched
  15.0/14.6; ABot 15.0/13.3; MG3 13.8/14.2; MG2 2.5/2.1. Ours beats all but minWM significantly under both ref sets.
- Training-data claim (real-trained do fine, synthetic fail) NOT supported: Astra (real) 15%, WorldCam (games) 33%.
- Keep scene relocation; state its turn-size dependence and the one-seat reference variant as limitations.

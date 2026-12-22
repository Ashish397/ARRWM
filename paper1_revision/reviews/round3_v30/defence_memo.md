# Defence memo 5: Action Forcing (ICML), v30

The authors' advocate, 2026-12-10. The .tex was not edited.

**The author's direction for this round:** "the point of this paper is not flow vs pose but it is the critic, that is the key key key. If they ask us why not pose we should be able to ask them why do you care?" No new experiments are coming. The whole memo is built around this.

**Sources and citation keys**
- **L###**: line numbers in `ActionForcing/ActionForcing.tex` (v30).
- **CN §**: a section of `rebuttal/CANONICAL_NUMBERS.md`.
  - "CN dose" is "Two-point dose-response for Default under pose and people".
  - "CN still" is "Near-static rule against people".
  - "CN human" is "Human direction study on generated rollouts".
  - "CN real" is "Forward-plus-turn motion in real FrodoBots footage".
  - "CN facts" is "Facts for reviewer questions".
- **HS**: the human-study outputs in `paper1_revision/human_direction/study/labels/results/` (`pass_by_command.csv`, `rollout_verdicts.csv`, `pass_rates.csv`).
- **PT**: `paper1_revision/human_direction/dose_two_point/pose_two_point.csv` and `dose_two_point.py`.
- **A, B, C**: the fresh v30 reviews in `reviews/fresh_v30_20261210/`.
  - A: 4 (S3 / P2 / Sig2 / O3).
  - B: 3 (S3 / P2 / Sig2 / O2).
  - C: 4 (S3 / P2 / Sig3 / O3).
  - All confidence 4.
- **R1-R3**: the first ICML reviews, `reviews/icml_v15_20261209/`.
- **G1-G7**: ICML 2026 Reviewer Instructions, quoted verbatim in defence memo 4 (`reviews/round2_v29/defence_memo.md`, fetched 2026-12-10).
  - G1 "Authors should be rewarded rather than punished for being up front about the limitations of their work".
  - G2 "Please reserve your questions for cases where the response would likely change your evaluation of the paper".
  - G4 "5: Accept: Technically solid paper, with high impact on at least one sub-area of AI ... with good-to-excellent evaluation, resources, reproducibility".
  - G5 "Soundness is distinct from impact."
  - G6 "Even if the improvements are modest or domain-specific, could they unlock new directions or provide practical utility?"
  - G7: no rule asks authors to run new experiments in the response.
- **(computed)**: derived by me. **UNSUPPORTED**: no number or file supports it. **FACT?**: the authors must confirm.

## Computed and checked facts used below

None of these is in the paper yet unless noted.

- **K1. GENUINE ERROR in v30 and in CN.** No Critic's human diagonal passes are **1/32, not 0/32**.
  - `HS/rollout_verdicts.csv`: `ours_nocritic,r23_FR,FR,1,1,True` is the one diagonal pass. `HS/pass_by_command.csv`: No Critic FR 1 of 3.
  - Check: 5 single-axis plus 1 diagonal is 6 of 64, which is 9.4%, the published pass rate. With 0/32 the parts would sum to 5/64 = 7.8% (computed), and a careful reviewer can do that sum from Table 2.
  - Affects Table `tab:control_evidence` (L700), Table `tab:human_direction` (L1246) and CN human, "By command type".
- **K2. Turn under camera pose against command size** (CN dose; PT; people from HS):

  | Command | Turn component | Pi3X turn, median deg over 6 s | Ratio to own-side pure turn (computed) | People pass |
  |---|---|---|---|---|
  | R | 0.5 | 55.8 | 1 | 6/6 |
  | L | 0.5 | 52.8 | 1 | 12/12 |
  | BR | 0.354 | 48.4 | 0.87 | 6/7 |
  | FR | 0.354 | 28.3 | 0.51 | 3/8 |
  | BL | 0.354 | 18.1 | 0.34 | 0/12 |
  | FL | 0.354 | 17.7 | 0.34 | 1/9 |

  - Pooled: right diagonals 0.69 and left diagonals 0.34 of the pure turn, against a commanded ratio of 0.71 (CN dose).
  - Left diagonals reach 0.48 of the proportional prediction (computed: 0.34 / 0.71).
  - Pure turns are passed 18/18 by people (HS: L 12/12, R 6/6). Pose n is 30 per command; people judged random subsets.
  - **Ordered by pose turn size, people's pass rate falls with it:** 100, 100, 86, 38, then 0 and 11% (computed). The two smallest turns differ by 0.4 deg.
- **K3. Throttle under pose is a pooled statement only.**
  - Pooled diagonal/pure ratios are 0.87 forward and 0.86 backward (CN dose).
  - Per command, backward-left's median (0.82) exceeds pure backward's (0.64) (PT). **Never write "every diagonal moves less" for throttle.**
  - Pi3X translation is scale-free, so only within-scene ratios are meaningful (PT docstring; CN dose "scale-free").
- **K4. Reweighting the human pass rates to a 50/50 single-axis/diagonal mix changes nothing** (computed from CN human counts):
  - Default 63.9 (pooled 63.4);
  - minWM 64.0;
  - Yume-1.5 66.0.
  - This answers C W6.
- **K5. Wilson interval for Default's 35/35 single-axis passes: [90.1, 100]** (computed). No Critic's single-axis passes: 5/32, 15.6% (computed).
- **K6. Pi3X shows the identical κ = 0.00 against people on Default's 71 study rollouts**, because it also passes all 71 (CN human; Table `tab:human_direction`). The "Goodhart signature" C reads into the PCA κ is therefore a property of any sign test on Default, including the one the critic never sees.
- **K7. The left/right asymmetry is not in the yaw axis or the origin.**
  - Pure turns are symmetric under pose: 52.8 vs 55.8 deg (CN dose).
  - The null command's yaw offset is 0.0013 (Eq. 5, L351), 0.4% of the diagonal's 0.354 (computed). That rules out B's m̄ hypothesis.
  - Forward-left is affected as much as backward-left (17.7 vs 18.1 deg), so scarce reverse data is not the cause.
  - The cause is not known: UNSUPPORTED to name one.
- **K8. The readout ranks left diagonals below right ones too.**
  - Readout left/pure is 0.48 and right/pure is 0.76 (computed from CN human readout medians).
  - Squashing (a_k = tanh(p_k/σ_k), L339-344) compresses large values more than small ones. In squashed units, ratios of small to large turns are therefore inflated. That is why "about the commanded size" held in readout units but not under pose.
  - The readout was not fooled about which diagonals turn least; it compresses the gap.
- **K9. Magnitude validity on real footage, read correctly** (Table `tab:readout_real`, L1066-1083):
  - yaw magnitude, PCA vs pose: r = 0.72; PCA vs flow: r = 0.85.
  - The throttle r = 0.08 against pose compares a scale-free translation across clips (K3), which is not a meaningful magnitude comparison.
  - Throttle magnitude against telemetry is r = 0.39, above telemetry vs human (0.27).
- **K10. The critic adds no inference cost** (L470-471). Action classifier-free guidance needs a conditional and an unconditional prediction at each step, so it doubles the denoiser evaluations; this is standard CFG, no number needed. Default samples with guidance scale 0 (App. F.1, L1604).

---

## 0. Diagnosis: why text changes have not moved the score

Two rounds of rebuttal-driven edits have made v30 read like a rebuttal.
- B says the abstract and intro "read like rebuttal phrasing rather than a description of the contribution".
- All three give Presentation 2.

The paper now does three things that cost it a 5.

**1. It has no thesis a reviewer can hold.** The abstract runs through ten claims: label-free, PCA, critic, people, parity, single-axis, reverse, composition, magnitude, diagonals, cities, baselines. So each reviewer picks the claim they doubt.
- A and B land on "the representation is not compared with pose or latent actions".
- B's whole case for a 3 is reason 2: "the paper cannot show that its PCA-of-tracks representation, rather than the critic, matters."
- That reason is only a weakness because the paper presents the representation as a co-equal contribution. B's W2 says it outright: "**The critic is what makes control work** ... not the representation." That is our thesis, handed back to us as a criticism.
- **Fix:** make the paper about the critic. The action space becomes the vehicle that makes the critic possible without labels, and the readout becomes one instrument among several the critic could use. "Why not pose?" then answers itself: it is a choice of instrument, and the paper's claim does not depend on it.

**2. It juxtaposes 98.8% (readout) with 63.4% (people) in one abstract sentence.**
- Every reviewer's W1 is that juxtaposition: "readout 100%, people 63.4%, κ = 0.00, Goodhart" (C).
- The pooled 63.4% mixes single-axis commands, which people confirm 35/35, with diagonals, which they confirm 10/36.
- The paper then defends the diagonals with a claim, "about the commanded size", that is false under pose. **That is the mandatory correction.**
- **Fix:**
  - lead the critic effect with readouts the critic never saw, pose 97.9 vs 16.2;
  - give people's verdict stratified: 35/35 vs 5/32 single-axis, 0/321 against the command;
  - put the honest composition result in one small table where pose and people agree (K2).

**3. It invites three attacks with its own sentences.**
- "follows commands chosen regardless of the context's motion" (L147-148): all three attack the low-egomotion benchmark.
- "Neither model is trained with the action dropped" (L605-606): all three cite it as a gap.
- "people provide the magnitude test" (L550) is untrue, because people's strength answers do not separate sizes (CN dose). All three say magnitude rests only on the trained readout.
- Each sentence needs a true replacement that turns it into a strength.

**What a 5 needs (G4):** "high impact on at least one sub-area" and "good-to-excellent evaluation".
- Every reviewer already calls the critic ablation the paper's strongest and most transferable result:
  - A S2: "a methodological lesson worth publishing";
  - B S1: "the paper's most solid and most transferable finding";
  - C S3: "clean".
- Every reviewer praises the evaluation:
  - A: "unusually careful and self-critical";
  - C: "better than typical for the area".
- A paper whose single thesis is the thing all three reviewers find most convincing, evaluated in a way all three praise, is the shape of a 5.

---

## 1. Item by item

**Classes**
- **ERR**: a genuine factual error in our text. Concede it, with exact wording.
- **MIS**: a misreading. Rebut, citing the paper.
- **NEW**: answered by the human study or other new evidence. Show where.
- **OUT**: out of scope or not feasible in a rebuttal. Rebut, citing G2, G5, G6 or G7.
- **WORD**: a fair wording point. Concede the wording, not the substance.

### Genuine errors in v30 (concede and fix)

**ERR-1 (mandatory). "About the commanded size" holds in readout units only. Under pose, the left diagonals under-turn.**

Exact replacements:
- **Abstract, L82-84.**
  - Replace: "The diagonal turns people rarely mark come at about the commanded size, a gentle curve they seldom mark in real rover footage either."
  - With: "Under camera pose, every diagonal turns less than the pure turn on its side, so turning grows with the commanded turn; right diagonals turn in proportion to the command, and left diagonals turn about a third as much as a pure left turn, which are the diagonals people miss."
  - Sources: CN dose (4 of 4; right 0.69 vs commanded 0.71; left 0.34; people 1 of 21 left, 9 of 15 right).
- **Sec. 4.1 heading, L558.**
  - Replace: "People see every single-axis command; diagonals turn by about the commanded amount."
  - With: "People and camera pose agree on what the model renders."
- **Sec. 4.1, L579-583.**
  - Replace: "Those turns are delivered at about the commanded size: the two diagonals people mark least turn by $0.310$ and $0.354$ in readout units for a commanded $0.354$ ($1$ of $21$ passed), while the two that turn by $0.507$ and $0.523$ are passed in $9$ of $15$ rollouts (computed; per-diagonal values: Appendix~\ref{app:readout_validation})."
  - With: "Camera pose shows why. Every diagonal turns less than the pure turn on its side (Table~\ref{tab:dose}); right diagonals turn $0.69$ as far as a pure right turn, against a commanded ratio of $0.71$, and are passed in $9$ of $15$ rollouts; left diagonals turn $0.34$ as far as a pure left turn and are passed in $1$ of $21$."
  - Sources: CN dose; K2.
- **App. B, L1251-1260 ("The diagonal turn is present but small").** Keep the flow sentence. Replace the readout sentences from "The readout's median turn is" to the end of the paragraph with:
  - "Under Pi3X, the median turn over six seconds is $52.8^\circ$ (left) and $55.8^\circ$ (right) for a command of $0.5$, and $17.7^\circ$ (forward-left), $18.1^\circ$ (backward-left), $28.3^\circ$ (forward-right) and $48.4^\circ$ (backward-right) for $0.354$."
  - "The readout's medians ($0.354$, $0.310$, $0.523$, $0.507$; pure turns $0.674$--$0.685$) rank the left diagonals below the right ones as pose does, but squashing (Section~\ref{sec:pca}) compresses large values, so in readout units the left diagonals sit near the commanded $0.354$ while under pose they turn about a third as far as a pure left turn."
  - "Pure turns are symmetric under pose, the null command's yaw offset is $0.0013$ (Eq.~\ref{eq:null_action}), and forward-left is affected as much as backward-left, so the asymmetry is in how the model combines yaw with travel to the left, not in the yaw axis or the origin."
  - Sources: CN dose, CN human readout medians, K7, K8. The last sentence is a description, not a causal claim.
- **App. B, L1284-1286.**
  - CUT: "Backward-left, where people pass none of $12$, combines a rare motion in the data (backward with turning, $1.7\%$) with Default's smallest diagonal turn ($0.310$)."
  - Under pose, forward-left (17.7°) turns less than backward-left (18.1°). Forward-left uses the most common motion in the data, so rare data does not explain backward-left (CN dose; CN real).

**ERR-2. No Critic's human diagonal passes are 1/32, not 0/32 (K1).**
- Table `tab:control_evidence`, L700: "5/32 & 0/32" becomes "5/32 & 1/32".
- Table `tab:human_direction`, L1246: the same change.
- CN human, "By command type": "No Critic 0/32" becomes "1/32". Flag this to the coordinator; the CN file is canonical.
- Source: `HS/rollout_verdicts.csv` (r23_FR passes); `HS/pass_rates.csv` (9.4% = 6/64).

**ERR-3. "people provide the magnitude test" (L550) overstates what people measured.**
- People's strength answers do not separate command sizes (CN dose: "sharp" turns 3.9% pure vs 5.9% diagonal).
- Replace: "The criterion scores the sign of each commanded axis; people provide the magnitude test (below)."
- With: "The criterion scores the sign of each commanded axis; camera pose measures how far each command turns, and people test whether the motion is visible (Section~\ref{sec:controllability})."
- Sources: CN dose; CN human.

**ERR-4 (consistency). L2167 repeats L2166:** "In this run, FLIP agreement is positive in all eight directions." CUT the repeat.

### Reviewer A (4)

**A-W1. "Partly circular headline metrics; the human data back a much weaker composition claim than the abstract ... The abstract and Sec. 1 say throttle and steering 'combine' and that diagonal turns 'come at about the commanded size' ... The headline 98.8% should be read as a sign test in the training metric's own units."**
- **Class:** ERR (the diagonal size, ERR-1) + MIS (circularity).
- **The headline is not in the training metric's units only.** Pose, which the critic never sees, gives 97.9% vs 16.2%, and flow gives 98.3% vs 16.7% (Table `tab:control_evidence`).
- **The readout-people gap is visibility, and pose explains it.**
  - Pi3X passes all 71 study rollouts, with the same κ = 0.00 against people as the PCA readout (K6).
  - Pose turn size predicts which diagonals people see (K2).
- **Composition is real but not uniform:**
  - right diagonals turn in proportion (0.69 vs 0.71);
  - left diagonals turn a third as far (0.34);
  - people see exactly that split (9/15 vs 1/21).
- **Reply:** "You are right that 'about the commanded size' holds only in readout units, and we have corrected it. Under camera pose, which the critic never sees, every diagonal turns less than the pure turn on its side; right diagonals turn in proportion to the command (0.69 of a pure turn against a commanded 0.71), and left diagonals about a third as far, which are exactly the diagonals people miss (1 of 21 vs 9 of 15). The headline does not rest on the training readout: under pose, removing the critic takes control from 97.9% to 16.2%, and people pass 35 of 35 single-axis rollouts with the critic and 5 of 32 without."

**A-W1 (b) / A-Q3. "Can you explain why left diagonals turn less (0.31–0.35) than right ones (0.51–0.52)?" and "human-judged diagonals with a larger yaw component (e.g., (0.35, 0.6))".**
- **Class:** NEW (pose explanation) + OUT (new generations).
- **What we can say from existing data (K7):**
  - pure turns are symmetric (52.8 vs 55.8 deg);
  - the origin's yaw offset is 0.0013;
  - forward-left under-turns as much as backward-left.
  - So the asymmetry arises when the model combines travel with a left turn, not in its yaw axis. We report it as measured and do not invent a cause.
- **Larger diagonals** need new rollouts and a new human study. Off the table (G7).
- **Reply:** "The asymmetry is not in the yaw axis: pure left and right turns are symmetric under pose (52.8° and 55.8°), the null command's yaw offset is 0.0013, and forward-left under-turns as much as backward-left, so it is neither the origin nor scarce reverse data. It arises when the model combines travel with a left turn, and we now report it in those terms rather than in readout units."

**A-W2 / A-Q1. "The critic's necessity is shown for one narrow training regime, and the cause is not isolated ... action dropout with classifier-free guidance ... longer training ... full fine-tuning ... 'The critic is the switch' (abstract) is shown for this configuration only."**
- **Class:** OUT (new training runs) + MIS (cause).
- **The cause is isolated.** Under teacher forcing, the command is computed from the same footage the context continues, so continuing the context lowers the flow loss. A's own words name this: "the classic copycat problem of teacher-forced conditioning".
  - No Critic shows exactly that signature. Flipped-command agreement stays negative from about step 1,000 to 5,000 on the four common source motions, while observed-command agreement stays positive (Fig. `fig:following_nocritic`).
  - From rest, it stands still: 165 of 240 rollouts are near-static.
  - The critic puts a loss directly on the eight motion numbers of what was rendered. That breaks the shortcut.
- **CFG is a sampling-time complement, not a rival (K10).**
  - It needs a model trained with the action dropped, so it cannot be applied to these checkpoints.
  - It doubles the denoiser evaluations at inference; the critic adds nothing at inference.
  - The two are compatible.
- **Longer training:** the copying signature is stable for 4,000 steps; it is not trending toward control.
- **Reply:** "Our claim is the one the ablation tests: with the data, representation, budget and teacher fixed, one coefficient decides between control and copying (98.8% vs 14.2% by readout, 97.9% vs 16.2% by pose, 35/35 vs 5/32 single-axis rollouts for people). The mechanism is the one you name. Without the critic, flipped-command agreement stays negative for 4,000 steps while observed-command agreement stays positive, and from rest the model mostly stands still. Classifier-free action guidance needs a model trained with the action dropped and doubles sampling cost; the critic acts in training, costs nothing at inference and can be combined with guidance, so we see them as complements rather than alternatives."

**A-W3. "There is no same-data alternative, so the contribution of each component cannot be placed ... a FrodoBots-trained variant conditioned on video-estimated pose, which is equally label-free, was feasible. So was a recorded-command variant ... naming PC1/PC2 ... relies on inspecting the displacement fields ... The difference is one of degree."**
- **Class:** OUT, argued on the merits. The author asks: why does it matter?
- **The paper's contribution is the critic.** Its necessity is placed exactly, by an equal-compute ablation that changes one coefficient.
- **Pose or latent-action conditioning would answer a different question:** which instrument should define the command. Nothing in our claim depends on that answer.
  - The same critic applies to any readout that returns a value in command units on every generated sample (Sec. 2, L246-250).
  - That is a statement of generality, not a gap.
- **Recorded commands are outside the setting**, and they are not an upper reference here. On real footage, people agree with our yaw coordinate more than with the gyroscope: AUC 0.980 vs 0.901 (Table `tab:readout_real`).
- **Naming.** The generator and critic use the coordinates as PCA returns them. The names "throttle" and "yaw" are for the reader and for the benchmark's compass, and they require no label or training. A latent-action code needs a trained encoder and decoder before any naming at all.
- **Reply:** "We would gently ask what the answer would change. The paper's claim is that supervising the motion a generator renders, through a latent critic, is what turns label-free conditioning into control. That is tested directly at equal compute, with the representation held fixed. The critic is a portable recipe: a reader with a pose-conditioned model uses the pose label as the target and a pose estimator as the readout, and the construction is unchanged. The revision spells this out in a short 'using the critic with your own action space' paragraph. We use tracked pixels because they need no labels, calibration or training and read every sample from the first step; we demonstrate the critic there and state the pose case as applicable, not measured."

**A-W4 / A-Q2. "The main benchmark does not test the setting the counterfactual claim is about ... only low-egomotion contexts ... A held-out benchmark from moving contexts is missing."**
- **Class:** WORD (the intro sentence overstates) + MIS (from rest is the harder test for a copier) + OUT (new rollouts).
- **From rest is where copying shows.**
  - A model that continues its context stands still from rest: No Critic is near-static in 165 of 240 rollouts.
  - From a moving context, a copier would pass every command that happens to agree with the context's motion.
  - From rest, any motion is the command's.
- **Against motion:** the FLIP probe on held-out moving windows (App. F.3, L1998-1999) shows Default following flipped commands and No Critic continuing the context. A's own S2 praises this.
- **Fix the intro sentence (L146-148):**
  - Replace: "the model follows commands chosen regardless of the context's motion, which it never sees in training."
  - With: "the model follows commands its context does not imply: from standstill in all eight directions on the benchmark, and against the context's own motion on held-out windows during training (Appendix~\ref{app:extended_control_following})."
  - Sources: Table `tab:control_external`; Figs. `fig:following_8pca` and `fig:following_nocritic`; App. F.3.
- **Reply:** "We start from rest on purpose: a model that continues its context does nothing there, and No Critic stands still in 165 of 240 rollouts, whereas from a moving context a copier passes every command that agrees with the context. Redirection against motion is tested on held-out moving windows by the FLIP probe, where Default follows flipped commands and No Critic continues the context. We have reworded the introduction to say exactly this."

**A-W5 / A-Q4. "'Scalable' magnitude rests on a readout whose throttle magnitude is weakly validated ... r = 0.08 ... is there evidence that throttle magnitude corresponds to physical speed in generated rollouts? For example, a pose-measured dose–response curve for Default."**
- **Class:** NEW.
- **Pose dose-response from the existing benchmark (CN dose):**
  - every diagonal (turn 0.354) turns less than the pure turn on its side (0.5), 4 of 4;
  - pooled forward and backward translation on diagonals is 0.87 and 0.86 of the pure commands;
  - at the null command the model holds still on all 32 contexts (Sec. 4.3).
- **r = 0.08 compares scale-free pose translation across clips** (K3, K9). Yaw magnitude agrees with pose at r = 0.72.
- **Reply:** "Yes, from the existing step-5,000 rollouts: under Pi3X, every diagonal command (turn 0.354) turns less than the pure turn (0.5) on its side, diagonal travel is 0.86-0.87 of pure travel, and the null command holds still on all 32 contexts. We claim monotone growth at these levels, not linearity. On real footage, pose translation is scale-free per sequence, so the throttle r = 0.08 is not a magnitude comparison; for yaw, where pose has no scale ambiguity, the readout's magnitude agrees with pose at r = 0.72."

**A-W6. "Weak quality instruments make the joint-pass comparison fragile ... Default still fails geometry in 15.8% ... comparable to, not better than, the best references."**
- **Class:** MIS. The paper claims comparability, which is what A concludes.
- **Reply:** "Agreed, and that is what we claim: a model trained without any labels has a joint pass rate the protocol cannot separate from the two best released models, and leads the other six whichever instrument is dropped (Table `tab:drop_one_check`)."

**A-W7. "Scale and generality ... The general title ... is broader than what is shown."**
- **Class:** OUT + WORD.
- The new title names the critic and egomotion (§3 Title).
- G6: a domain-specific result can "unlock new directions".

**A-W8. "Turn-matching increments ... tuned on four contexts that are also evaluation contexts ... Forward speed not matched ... HY-World ... frame rates."**
- **Class:** MIS / done.
- Increments were chosen by a fixed 25-50° yaw band, not by any score (L1732-1734). They affect only the baselines.
- Frame-rate rescoring changes control failure by at most 0.8 points for six of seven models (L1623).
- HY-World serves only as a reference; dropping relocation or HF changes no conclusion against us (Table `tab:drop_one_check`).

**A-W9. "Presentation. The paper is very dense ... Fig. 2 is too small ... applying L_act at every noise level ... A short main-text paragraph stating what each readout can and cannot certify."**
- **Class:** WORD. Accept.
- **Changes:**
  - a shorter, critic-led abstract;
  - Fig. 2 moves to the appendix, replaced by the pose/people table (K2);
  - Table 1 transposed so the headers are not rotated;
  - one sentence on noise level in Sec. 3.3;
  - the readout roles stated in Sec. 4.1 (ERR-3 wording).

**A-Q5. "How reliable is the teacher at high noise?"**
- **Class:** OUT (an ablation) + MIS.
- The critic is conditioned on the noise level (L407-409; CN facts).
- Regressing to the teacher, it learns what is readable at each level. Where the one-step estimate carries no motion, the critic's prediction cannot depend on the latent, and its gradient to the generator is correspondingly weak. This is design reasoning, labelled as such.
- **Reply:** "The critic is conditioned on the noise level and trained by regression to the teacher at every level, so where a blurry one-step estimate carries no readable motion it learns exactly that, and supervises the generator where motion is readable. Restricting the levels is a cost optimisation we leave open; it does not bear on the claim."

**A, Limitations suggestions.**
- **"State ... that the headline control rate is measured with the training target's own readout."** Answered by evidence, not a limitation: Table `tab:control_evidence` puts PCA, flow, pose and people side by side.
- **"Note ... naming the PCA axes ... requires inspecting the component fields."** Answered under A-W3.
- **"Note that the held-out benchmark covers only low-egomotion starting states."** Answered by the reworded intro and the Setup sentence (§3 Sec. 4).

### Reviewer B (3)

**B-W1. "The main control metric is the quantity the generator is trained to match ... the composition claim ... holds only at a magnitude humans mostly cannot see ... A test with larger diagonals ... flow measures the same image motion as point tracking."**
- **Class:** ERR-1 + NEW (K2).
- Pi3X is geometric, not image motion. It agrees with the readout (97.9% overall; 71/71 study rollouts). It also measures how far each diagonal turns, and people's verdicts follow those sizes.
- Larger diagonals are OUT (new rollouts).
- **Reply:** as A-W1, plus: "Pi3X estimates camera pose geometrically, not image motion; its turn sizes predict which diagonals people see: pure turns at 53-56° are passed 18 of 18, backward-right at 48° 6 of 7, and left diagonals at 18° 1 of 21."

**B-W2 / B-Q1. "Without same-data comparisons, it is unclear which component carries the result ... The critic is what makes control work, not the representation ... Pi3X returns valid poses for all rollouts of all eight of the authors' variants ... Could you train the same generator conditioned on Pi3X-derived forward translation and yaw?"**
- **Class:** OUT + an internal inconsistency that is our thesis.
- **B has identified our contribution exactly:** "The critic is what makes control work." The revised paper says so in its title, abstract and first contribution.
- The representation's job is to make the critic possible from unlabelled video: the command is in the measurement's units.
- **Pose conditioning would change the instrument, not the method.** The critic is readout-agnostic (Sec. 2). If pose "performs comparably", as B posits, that shows the critic's generality; it does not "reduce" the contribution. The contribution is the critic.
- **On B's pose fact:** our variants are converged models. The critic reads one-step estimates at every noise level from step 0, which no converged-model statistic measures. We no longer rest anything on pose failing, so this is moot.
- **Reply:** "We agree with your reading, and the revision says it plainly: the critic is the contribution, and the ablation that shows it holds the representation fixed. The action space matters because it makes that critic possible without labels: the command is defined in the units of a measurement we can apply to every generated sample. The critic itself is portable. With Pi3X as the readout and pose as the command, it is the same construction, and the revision gives this as a drop-in recipe. If pose did as well, that would show the critic's reach, which is our claim, not a rival to it. Which instrument is best is a question our conclusions do not depend on."

**B-W3 / B-Q2. "'The critic is the switch' is shown for one short LoRA budget and no guidance ... Does No Critic stay near 14% when trained longer ... or with action dropout plus CFG?"** OUT + MIS; answered under A-W2.

**B-W4 / B-Q3. "Magnitude and scalability claims rest mostly on the trained-against readout ... A dose-response curve measured with Pi3X ... human pass rates for diagonals with 0.5 on each axis."**
- **Class:** NEW (pose, K2/K3) + OUT (0.5 diagonals).
- **Reply:** as A-W5.

**B-W5. "The scope is narrow ... LAMs ... handle actions that are not camera motion ... The conceptual novelty of the critic is moderate. It is close to ControlNet++-style consistency feedback and to reward fine-tuning."**
- **Class:** OUT (scope) + MIS (novelty).
- **What is new in the critic.** ControlNet++ and reward fine-tuning backpropagate a reward through the decoder and the reward model (Sec. 2, L252-260). Our critic instead:
  - (i) learns online on the generator's own changing samples;
  - (ii) reads a multi-frame video property, motion over a 12-frame chunk, from the latent;
  - (iii) supervises toward a target measured from the training chunk itself, so no label is needed;
  - (iv) never backpropagates through decoding or tracking.
- **Non-egomotion actions** are outside the stated scope; the title names egomotion.
- **Reply:** "ControlNet++ and reward fine-tuning backpropagate a per-image reward through the decoder; our critic learns, online and in latent space, to read a multi-frame motion measurement of the generator's own samples, and supervises it toward the motion measured in the training chunk itself, so no label and no decoder gradient are needed. Actions that do not move the camera are outside the stated scope, which the title now names."

**B-W6. "The evaluation contexts are chosen to be nearly static, which makes action forcing easier."** MIS; answered under A-W4. No Critic fails 85.8% of these "easier" rollouts, 165 of 240 by standing still.

**B-W7 / B-Q4. "Unexplained left/right asymmetry ... Possible sources include the non-zero PCA origin m̄."**
- **Class:** NEW (K7).
- **Reply:** "The origin cannot cause it: the null command's yaw offset is 0.0013, 0.4% of the diagonal's turn component, and pure left and right turns are symmetric under pose. Forward-left is affected as much as backward-left. We report the asymmetry as a property of how the model combines leftward yaw with travel."

**B-W8 / B-Q5. "The critic is conditioned on the target code y ... This opens an obvious shortcut ... The 2-6% ... is not negligible in a loss the generator directly minimises."**
- **Class:** MIS.
- y is data, constant with respect to the generator. Whatever part of the critic's output depends on y, the generator cannot move.
- Its only lever is the latent (Eq. 9; L452-454). So a critic that leaned on y would supply a weaker gradient, not a shortcut.
- Pose and people confirm the rendered motion.
- **Reply:** "The generator cannot use y: it is the real chunk's code, fixed with respect to the generator's parameters, so the share of the critic's prediction that depends on y is a constant in the generator's loss. The generator can lower the loss only by changing what it renders. A critic that leaned on y would give a weaker gradient, not a shortcut, and pose and people confirm the rendered motion."

**B-W9. "Cross-model quality comparisons carry little information ... the joint-pass 'tie' ... takes a large share of the 8 pages."**
- **Class:** WORD. Shrink it (§3 Sec. 4.3-4.5).
- Its role is narrower: the critic's control does not come at a quality cost relative to released systems.

**B-W10. "Single seed per variant ... pca4, pca2, Batch16 and No Act Tok differ by 10-35 joint points."**
- **Class:** MIS. The paper calls these differences "indicative" (Table 4 caption) and draws no ordering claim from them.
- The critic effect is paired on context and noise, so the draw cannot produce it (L500-502).

**B-W11. Presentation: "Several read like rebuttal phrasing ... Diagonal result shown selectively ... Unreadable Table 1 ... Key results in the appendix."**
- **Class:** WORD. Accept all.
- The new abstract states the diagonal result plainly (ERR-1).
- Table 1 is transposed, and the pose/people table enters the main text.

**B, Limitations.**
- (1) and (3): answered by evidence (§3).
- (2) "critic's necessity ... single LoRA budget without action CFG": the claim already carries "at equal training compute"; CFG is a complement (A-W2). Do not add.
- (4) "what kinds of actions the PCA-of-tracks recipe cannot represent": one clause in Sec. 5, "actions that leave the camera still, such as manipulation". That is a scope statement, not a concession.

### Reviewer C (4)

**C-W1. "The headline numbers are in the metric the model was trained against ... It disagrees with people most on the model optimised against it. That is the expected signature of Goodhart pressure ... Flow and pose therefore confirm the sign of the yaw component, not its visibility."**
- **Class:** MIS + NEW.
- **The "signature" is not specific to the trained readout.** Pi3X, which the critic never sees, has the same κ = 0.00 with people on the same 71 rollouts (K6). The κ is zero because both sign tests pass every rollout, not because the readout was gamed.
- **Goodhart would show as rendered motion that independent instruments reject.** Pose passes 97.9%. It also measures turn sizes, and people's verdicts follow them (K2).
- **The readout ranks the left diagonals below the right ones too** (K8). It was not fooled about which turn least; squashing compresses the gap.
- **Reply:** "Camera pose, which the critic never sees, shows the same κ = 0.00 with people on these 71 rollouts, because it too passes all of them; the pattern belongs to any sign test on this model, not to the trained readout. A gamed readout would credit motion that independent instruments reject. Pose instead confirms the motion and measures its size, and people's verdicts follow those sizes: turns of 53-56° are passed 18 of 18, 48° 6 of 7, 28° 3 of 8, and 18° 1 of 21."

**C-W2 / C-Q1. "'Diagonals turn by about the commanded amount' uses the wrong reference ... sub-additive, left–right asymmetric composition ... report Default's diagonal yaw response as a fraction of its own pure-turn response, separately for left and right, under the readout, Farneback flow and Pi3X."**
- **Class:** ERR-1 (concede) + NEW.
- C is right about the reference. Against the model's own pure turn (CN dose; K2; K8):
  - pose gives right 0.69 and left 0.34 of the pure turn, against a commanded 0.71;
  - flow gives a third to a half (App. B);
  - the readout gives right 0.76 and left 0.48 (computed).
- C said a restatement "would not change my score by itself".
- **Reply:** "You are right, and we now use the model's own pure turn as the reference. Under Pi3X, right diagonals turn 0.69 of a pure right turn against a commanded 0.71, and left diagonals 0.34 of a pure left turn; flow and the readout agree that the left diagonals turn least. The abstract and Sec. 4.1 now state composition this way: proportional on the right, about a third on the left, and the left diagonals are the ones people miss."

**C-W3 / C-Q2. "Magnitude and 'scalable' claims have no independent validation ... A Pi3X dose–response curve for the step-5,000 Default model ... would close this gap. Pi3X is already run on every rollout, so this needs no new generations."**
- **Class:** NEW. Delivered from exactly the data C names (CN dose; K2, K3).
- **Reply:** "Done, from the step-5,000 benchmark rollouts. Under Pi3X, every diagonal (turn 0.354) turns less than the pure turn (0.5) on its side, 4 of 4, and diagonal travel is 0.86-0.87 of pure travel; at the null command the model holds still on all 32 contexts. The benchmark has two non-zero command sizes per axis, so this is a two-level monotone check, which is what we now claim; we make no linearity claim."

**C-W4 / C-Q3. "The joint-pass parity with minWM depends on two instrument choices that both penalise minWM, and the composite has no external validation ... drop significance language against named baselines."**
- **Class:** MIS + WORD.
- **Both halves of the composite are checked against people.**
  - Control: the human study, plus the near-stasis rule at AUC 0.967.
  - Quality: at least one flag agrees with people's "any visible error" on 74% of 97 rollouts, κ = 0.40 (Sec. 4.2).
- **Near-stasis.** The paper already says the rule is stricter than people on minWM (CN still). That favours minWM in the comparison, not us.
- **Conjuration.** Dropping it leaves Default and minWM inseparable (−10.4 [−24.6, +4.2]).
- **The real tension C found** is between "reference points, not a ranking" and "significantly below". Fix it by stating what the intervals resolve (§3 Sec. 4.5).
- **Reply:** "Each half of the joint rate is checked against people: control by the blinded study and the near-stasis rule (AUC 0.967), and the quality flags against people's 'any visible error' judgements (κ = 0.40). Where an instrument choice matters, it goes against us: the near-stasis rule is stricter than people on minWM, and without conjuration Default and minWM remain inseparable. We now describe the intervals as what the protocol can resolve on these contexts (about ±15 points), not as a ranking of methods."

**C-W5. "Several features of the benchmark design limit what the cross-model numbers mean ... Contexts ... mostly tests commanding motion from rest ... 30 contexts ... ±15 points."**
- **Class:** MIS (from rest; A-W4) + agreed (resolution).
- The critic effect, +57.9 [+43.0, +71.5] for people and 98.8 vs 14.2 for the readout, is far outside the ±15-point resolution.

**C-W6. "The abstract says people pass the model 'as often as' minWM and Yume-1.5 ... no equivalence test ... command mix differs ... A command-stratified or reweighted comparison is needed ... Recruitment, compensation and consent."**
- **Class:** WORD (the abstract wording) + NEW (K4) + authors' decision (consent).
- **Reweighted to a 50/50 mix:** Default 63.9, minWM 64.0, Yume-1.5 66.0 (K4). Nothing changes.
- **Abstract:** the parity sentence moves out of the abstract (§3), so the equivalence wording disappears. In Sec. 4.1, use "not distinguishable at this sample size".
- **Independence.** The critic difference already uses a context bootstrap. Between independent annotator sets, κ = 0.84.
- **Consent and compensation.** The fixed decisions limit the paper to "non-expert, not authors". If the authors have an ethics statement, one rebuttal line (FACT?); nothing in the paper.
- **Reply:** "Reweighted to an equal single-axis/diagonal mix, the pass rates are 63.9%, 64.0% and 66.0%, unchanged. We now say 'not distinguishable at this sample size'. The critic difference uses a context bootstrap, and independent annotator sets agree at κ = 0.84."

**C-W7 / C-Q5. "Neither Default nor No Critic has a classifier-free-guidance branch ... Did you train ... an equal-compute variant with action dropout and classifier-free guidance?"** OUT; answered under A-W2 (complement, sampling cost, no branch on these checkpoints).

**C-W8. Presentation: "many denominators ... Sec. 4.1's paragraph on human results would read better as a short table of per-command human pass rates for each model."**
- **Class:** WORD. Accept.
- The pose/people table (K2) is that table for Default.
- Per-command rates for all four models stay in App. B (HS `pass_by_command.csv`).

**C-Q4. "What fraction of Default's readout passes ... survive a minimum-magnitude threshold?"**
- **Class:** OUT (a magnitude-floor control rate is off the table) + answered differently.
- Pose measures magnitude per command (K2), and people provide the visibility floor.
- **Reply:** "Rather than choose a threshold, we report the magnitude itself: Pi3X turn per command, next to people's verdicts (new Table). The 98.8% is a sign rate and is labelled as one; pose shows how far each command turns."

**C, Limitations.**
- "magnitude and composition are validated only by the trained-against readout": no longer true (pose).
- "benchmark contexts are near-static starts": stated as design in Setup (§3).
- Consent: see C-W6.

### Still open from the first reviews (R1-R3)

- **Off-axis leakage (R2 Q4, R3 Q9).** No canonical number. Do not add one. The uncommanded roll wedge (App. G.6) is the existing view.
- **Command switches mid-rollout (R1 Q7).** No canonical number. Generation is autoregressive with per-chunk actions (L471-473). OUT.
- **Paired fidelity (R1 Q6, R2 Q3).** Argued in Sec. 4.2: under observed commands, fidelity rewards copying. That is now the paper's central mechanism, which makes the argument stronger.
- **Motion-matched quality (R1 Q3).** Quality-by-motion bins are "NOT for use" (CN readout checks). Do not reopen. Cut the Sec. 5 sentence that alludes to them (§5 M23).
- **HF table provenance (memo 4 X6).** Still open. The authors must state what "original analysis" used (FACT?).

---

## 2. The decisive argument for acceptance

**1. The paper has one result, and all three reviewers already believe it.**
- Train the same generator on the same unlabelled video, with the same action coordinates, teacher, critic and compute (862 vs 857 GPU-h). Change one coefficient. The model either controls or copies.
- The evidence:

  | Measure | With critic | Without critic |
  |---|---|---|
  | Readout | 98.8% | 14.2% |
  | Flow | 98.3% | 16.7% |
  | Camera pose | 97.9% | 16.2% |
  | People, single-axis rollouts | 35/35 | 5/32 |
  | People, windows judged against the command | 0/321 | 31/288 |
  | People, overall difference | +57.9 [+43.0, +71.5] | |

- B calls it "the paper's most solid and most transferable finding"; A, "a methodological lesson worth publishing"; C, "clean".
- The revision makes this the paper's thesis: title, abstract, first contribution, first results section.

**2. The critic fixes a failure every action-conditioned world model trained on logged video faces.**
- Under teacher forcing, the command comes from the footage the context continues, so copying the context lowers the loss.
- Without the critic, the model shows exactly this:
  - agreement with flipped commands stays negative for 4,000 steps while agreement with observed commands stays positive;
  - from rest it stands still in 165 of 240 rollouts.
- A names it: "the classic copycat problem of teacher-forced conditioning". The behaviour-cloning literature calls it causal confusion (de Haan et al., 2019) or the copycat problem (Wen et al., 2020). Both are new citations; the authors should verify the bib entries.
- A fix for that is "high impact on at least one sub-area" (G4). A says his significance rating would rise if the critic is "a general fix for teacher-forced copycat behaviour". The mechanism is shown in the paper's own training curves.

**3. The critic is a portable technique, so "why not pose?" answers itself.**
- **The recipe has three steps:**
  1. define the command in units you can measure on generated video;
  2. distil that measurement, online, into a latent critic;
  3. train the generator through the critic onto the commanded value.
- Nothing in these steps refers to PCA.
  - Eq. 7-9 use only a readout $\mathcal{T}$ (decode, measure) and a target $y$ in its units.
  - The paper already says "the same critic could supervise a pose-conditioned generator" (L248-250).
- A reader with pose labels can bolt the critic onto a pose-conditioned model: pose label as $y$, a pose estimator as $\mathcal{T}$.
- **Honesty line:** we demonstrate the critic with the tracking/PCA readout. For pose it is the same construction, applicable by design and not measured here.
- We use tracking because it reads every sample from the first training step with no labels. The critic does not depend on that choice.
- If pose worked as well, that would show the technique's reach.
- G2 asks for questions "where the response would likely change your evaluation". The answer to "pose vs PCA" changes no conclusion of this paper.
- **B's internal inconsistency.** B's W2 says "The critic is what makes control work, not the representation" and treats it as a weakness. B's S1 calls the critic ablation the most transferable finding. Under the revised framing, B's own sentence is the abstract.

**4. Every independent instrument agrees with the readout where it matters, and the one place people disagree is measured and explained.**
- **Direction:** pose 97.9%, flow 98.3%, people 0/321 against the command.
- **Magnitude:**
  - under pose, smaller commands turn less, 4 of 4;
  - diagonal travel is 0.86-0.87 of pure travel;
  - the null command holds still, 32 of 32.
- **Visibility:** people's verdicts follow pose turn size (K2).
- **Composition:** right diagonals proportional (0.69 vs 0.71); left diagonals a third (0.34), and those are the ones people miss.
- **C's internal inconsistency.** C calls the PCA κ = 0.00 a "Goodhart signature". The κ = 0.00 is identical for Pi3X, which C's S2 counts as a readout "the critic never trains against" (K6).
- **A's and C's magnitude objections** ask for exactly this pose dose-response. C: "A monotone Pi3X response would let me accept the 'scalable' claim." It is delivered from the rollouts C named, with no new generation.

**5. The benchmark design that all three question is the design that exposes copying.**
- From rest, a copier stands still and fails, which is what No Critic does. From a moving context, it would pass every command that matches the context.
- A's S2, B's S2 and C's S1 all praise the counterfactual design. A low-motion start is that design's cleanest form.

**6. What remains is breadth, which G5 separates from soundness.**
- One dataset, two axes, six seconds, one seed per variant: the paper states each.
- All three reviewers rate Soundness 3.
- G6: domain-specific work counts if it can "unlock new directions". A critic that turns copying into control, needs no labels and costs nothing at inference qualifies.
- A 4 is to be used "sparingly" (G3, memo 4). A technically solid paper with a single, transferable, independently confirmed result and an evaluation the reviewers call "unusually careful" meets G4.

---

## 3. What the paper must argue, passage by passage

**Page budget (estimates in two-column lines; v30 ends on page 8):**
- **Freed (about 50 lines):**
  - abstract from 304 to about 210 words (computed: wc of L60-88 is 304): about 9 lines;
  - Fig. 2 and its caption to the appendix: about 24;
  - Scope cuts (M6-M8): about 5;
  - Sec. 4.1 diagonal paragraph replaced by the table: about 8;
  - Sec. 5 cuts (M22, M23): about 3.
- **Spent (about 22 lines):**
  - new Table `tab:dose` (K2): about 12;
  - copycat mechanism and citations: about 3;
  - critic generality in Sec. 2: net 0 (replaces M9-M10);
  - CFG complement sentence: net 0 (replaces M16);
  - from-rest rationale: about 2;
  - novelty contrast in Sec. 2: about 3;
  - Table 1 transposed: about 0 to −2;
  - "Using the critic with your own action space" paragraph: about 12.
- **Net about +16 lines.** Use the surplus for figure readability. Do not add claims.
- **Priority if short:**
  1. ERR-1 and ERR-2;
  2. critic-led abstract, title and contribution 1;
  3. the "Using the critic with your own action space" paragraph;
  4. Table `tab:dose`;
  5. Sec. 2 portability paragraph;
  6. intro and from-rest wording;
  7. everything else.

### The organising change: the critic as a drop-in recipe
The author's direction: a reader who prefers poses should finish the paper thinking "I can bolt this onto my pose-conditioned model". Every passage below serves that.

The critic is written as a technique with three requirements:
- (i) a readout $\mathcal{T}$ that maps a decoded clip to the command's units and returns a value on every generated sample;
- (ii) a per-chunk target $y$ in those units;
- (iii) a one-step clean estimate.

Tracked-pixel PCA is the instance we demonstrate. It is chosen because it satisfies (i) and (ii) with no labels. Flow and camera pose are the same construction, stated as applicable, not as measured.

### Title
- **Lead with the critic and name the scope.**
- Suggested: "Action Forcing: A Latent Egomotion Critic Makes World Models Controllable from Unlabelled Video".
- Alternative: "Action Forcing: Supervising Rendered Egomotion Turns Unlabelled Video into a Controllable World Model".
- "Egomotion" answers A W7 (title broader than shown).
- Support: the equal-compute ablation (Table `tab:control_evidence`).

### Abstract (L60-88)
**Lead with the critic.** Suggested substance, about 210 words; the editor writes the final text.

1. "Video is abundant; action labels are not. We show that what turns label-free conditioning into a controllable world model is a critic: a latent network that reads the motion the generator actually renders and supervises it, online, in the units of the command."
   - Support: Eq. 6-10; ablation.
2. "The critic needs only a command that can be measured on generated video, so it applies to any action space that can be read back from pixels; we instantiate it without labels, using principal components of tracked pixel motion, which give signed throttle and yaw coordinates that both steer the generator and measure what it renders."
   - Support: Eq. 7-9 (no PCA-specific term); L248-250 (critic could supervise pose); Sec. 3.2.
   - Wording rule: "applies to" describes the construction. Do not write "works with pose", which would read as measured.
3. "Trained on 88 hours of city-rover video with no recorded actions, telemetry, calibration or camera trajectories, the model drives forward, backward and through turns on command, nearly all in cities it never saw, although reverse is about 1% of its footage."
   - Support: L479-486; CN facts (29 of 30 contexts); CN real (632 of 60,632 = 1.04%).
4. "Switch off the critic's gradient at equal compute and the model copies its context instead: sign-correct control falls from 97.9% to 16.2% under camera pose, which the critic never sees (98.8% to 14.2% by our readout), and blinded annotators who are not authors pass 35 of 35 single-axis rollouts with the critic and 5 of 32 without, and never see the critic-trained model move against a command."
   - Support: Table `tab:control_evidence`; CN human (0/321).
5. ERR-1 sentence: "Under camera pose, every diagonal turns less than the pure turn on its side; right diagonals turn in proportion to the command, and left diagonals about a third as far as a pure left turn, which are the diagonals people miss."
   - Support: CN dose.
6. "On a joint test of control and quality, the protocol cannot separate it from the best two of eight released world models and places it above the other six."
   - Support: Sec. 4.4; CN branch-A, left recalibration and WorldCam sections (57.5 vs 58.3 and 54.2; six significantly below).

**Cut from the abstract:**
- the 63.4 / 64.0 / 66.0 parity sentence (moves to Sec. 4.1, stratified; K4);
- "in readout units the response grows with command magnitude" (replaced by pose);
- "(approximately 6% of training samples after oversampling)" if space requires (it stays in Sec. 4 Setup);
- "reference points, not a ranking" (sentence 6 carries the meaning; the Table 3 caption keeps it).

**Pre-empts:** A W1, B W1, C W1 (juxtaposition); B W11 (selective diagonals); C W6 (equivalence); A W5, B W4, C W3 (magnitude).

### Introduction (L97-198)
- **Paragraph 3 (L129-136).** Recast the "one idea" around the critic.
  - "The approach rests on one idea: supervise the motion a generator renders, in the units it is commanded in."
  - Then the PCA idea, as what supplies those units without labels.
- **Paragraph 4 (L138-148).** Keep "Recorded commands say what a robot was told to do; pixels say what it did."
  - Add the mechanism: "Under teacher forcing, the commanded motion is the motion the context is already making, so a conditioned generator can lower its loss by continuing the context; without the critic ours does exactly that (Section~\ref{sec:controllability})."
  - Support: Fig. `fig:following_nocritic`; 165/240 near-static. Cite de Haan et al. 2019 and Wen et al. 2020 (new bib entries).
  - Replace L146-148 as in A-W4.
- **Results line (L150-151).** Keep. "Blinded annotators confirm all 35 single-axis rollouts" stays.
- **Scope (L154-172).** Rewrite as a portability statement:
  - "Our claim concerns the critic, and the critic is portable. It needs a readout that returns a value on every generated sample, in the command's units; with a pose-conditioned generator and a pose estimator that reads every sample, the construction is identical. We demonstrate it with a tracked-pixel readout because that readout needs no labels, calibration or training and reads every sample from the first training step; nothing in the critic depends on that choice. Which instrument is best is a separate question from the one we answer."
  - Support: Eq. 7-9; L248-250. The pose case is applicability, not a measurement; the sentence says "construction is identical", not "works".
  - Keep "The recipe asks only that egomotion dominate ... before any training".
  - Cut M6, M7 and M8 (§5).
- **Contributions.** Reorder: critic first.
  1. "A drop-in latent critic for action-conditioned video generation. Define the command in units you can measure on generated video, distil that measurement online into a latent critic, and train the generator through the critic onto the commanded value, with no gradient through the decoder or the measurement and no inference cost. It applies to any action space that can be read back from pixels (tracks, flow, camera pose). We demonstrate it with tracked pixels, where at equal compute it is the difference between control and copying the context."
     - Support: Eq. 6-10; L470-471 (no inference cost); Table `tab:control_evidence`; Fig. `fig:following_nocritic`.
     - "Applies to" is the construction; only the tracked-pixel case is measured.
  2. "A training-free action space recovered from unlabelled video by point tracking and PCA, in the same units as the measurement, which is what makes the critic possible without labels."
     - Support: Sec. 3.2; Table `tab:readout_real`.
  3. "Counterfactual action forcing with independent judges: flow, camera pose and blinded people confirm direction, pose measures turn size, and people's verdicts follow it."
     - Support: Tables `tab:control_evidence`, `tab:dose`.
  - Replace "a response that grows with command magnitude in readout units" with "turning that grows with the commanded turn under camera pose" (CN dose).

### Sec. 2 Related work (L200-265)
- **"Actions recovered from video" paragraph (L211-260).** Restructure into two moves.
  - (a) What the critic needs, and why any total, command-unit readout fits it.
    - "Models conditioned on estimated camera motion~\citep{yume,gem} already have a readout in their command's units, a pose estimator, so the critic of Section~\ref{sec:critic} bolts onto them unchanged. A grounded latent-action encoder is the same case. We do not compare instruments: our claim is that supervising rendered motion is what turns conditioning into control, and that claim does not depend on the instrument."
    - Support: L248-250; Eq. 7-9. "Bolts onto them unchanged" describes the construction, not a measurement.
    - Keep one clause for our instrument's totality: "Point tracking returns a reading on every sample by construction."
    - The 130 of 1,920 Pi3X failures move to App. B, or stay as one clause (CN left recalibration and WorldCam sections). Optional.
  - (b) The novelty contrast (B-W5):
    - "ControlNet++ and reward fine-tuning backpropagate a per-image reward through the decoder; our critic learns online, in latent space, to read a multi-frame motion measurement of the generator's own samples, and supervises it toward the motion measured in the training chunk itself."
    - Support: L252-260; Eq. 6-9. The ControlNet++ characterisation is from the cited paper.
- **Add one sentence on copying:** "Conditioning on logged actions invites a learner to exploit correlates of the action in its history, which behaviour cloning calls causal confusion or the copycat problem~\citep{dehaan2019,wen2020}; our critic counters this by supervising rendered motion directly." New citations; the authors verify them.
- **Cut** M9 and M10 (§5).
- **Pre-empts:** A W3, B W2, B W5, C (none).

### Sec. 3 Method (L268-473)
- **Opening sentence before 3.1 (new):** "The method supervises the motion a generator renders, in the units it is commanded in. The critic (Section~\ref{sec:critic}) works with any command that can be measured on generated video; Section~\ref{sec:pca} gives the label-free instance we use." Support: structure; Eq. 7-9.
- **Consider reordering** to 3.1 flow matching, 3.2 critic written with a generic readout $\mathcal{T}$ and target $y$, then 3.3 our readout. This makes the portability visible in the equations themselves.
  - Eq. 7 already writes $\mathcal{T}_8$; define $\mathcal{T}$ generically first and name $\mathcal{T}_8$ as our instance.
  - Cost: about 3 lines of forward references. The editor decides.
- **New boxed or bold paragraph at the end of Sec. 3.3: "Using the critic with your own action space."** About 10-12 lines; the page budget has room. Substance:
  1. **Readout.** Choose $\mathcal{T}$ that maps a decoded clip to the command's units and returns a value on every generated sample, including the poor samples of early training. Here $\mathcal{T}$ is decode, track and project; a flow or pose pipeline that reads every sample is the same construction.
  2. **Target.** For each training chunk, $y$ is its command in $\mathcal{T}$'s units: here $\mathcal{T}$ of the real chunk; with labelled data, the label, provided it is in $\mathcal{T}$'s units.
  3. **Critic step.** Form $\hat{x}_{\mathrm{clean}}$; compute $y^{\mathrm{teach}}=\mathcal{T}(\mathrm{sg}(\hat{x}_{\mathrm{clean}}))$; regress $D_\phi(\mathrm{sg}(\hat{x}_{\mathrm{clean}}),\tau,y)$ onto it (Eq. 7-8).
  4. **Generator step.** Add $\lambda\,\|D_{\bar\phi}(\hat{x}_{\mathrm{clean}},\tau,y)-y\|^2$ to the flow loss (Eq. 9-10).
  - Nothing passes gradients through the decoder or $\mathcal{T}$, and nothing runs at inference.
  - Close with the honesty line: "We demonstrate the critic with the tracked-pixel readout; other readouts are applicable by construction, not measured here."
  - Support: Eq. 6-10; L470-471; L248-250.
  - Pre-empts: A W3, B W2 ("which component carries the result"), B W5 (novelty: a reusable technique, not a pipeline).
- **Sec. 3.2, L362-365 (M11).**
  - Replace "their reading as throttle and yaw follows from the spatial structure of the recovered displacement fields."
  - With: "the generator and critic use them as returned; the names throttle and yaw describe their displacement fields (Figure~\ref{fig:basis}a,b) for the reader and the benchmark's compass."
  - Support: L362-365; Fig. 1.
- **Sec. 3.3 opening (L377-380).** Lead with: "The critic is the core of the method."
- **Sec. 3.3 y paragraph (L432-438).** Put the gradient-path argument (L452-454) before the shuffling numbers (B W8).
- **Add after L470 (A W9, A Q5):** "$\mathcal{L}_{\mathrm{act}}$ applies at every noise level, and the critic is conditioned on it, so it learns where the one-step estimate carries readable motion." Support: CN facts; L1484-1487.

### Sec. 4 Setup (L478-536)
- **From-rest rationale.** After "low-egomotion contexts" (L494), add: "Starting from rest makes every motion attributable to the command: a model that continues its context stays still." Support: Table `tab:quality_denominators` (No Critic 165 near-static).
- **Comparisons.** Keep as is.

### Sec. 4.1 Controllability (L539-658)
- **Retitle:** "The critic turns copying into control".
- **Order:** the critic paragraph first, then the evidence.
- **Criterion (L549-553).** Apply ERR-3. Keep the near-stasis validation sentence.
- **Critic paragraph (L596-616).**
  - Lead with the mechanism (FLIP negative, GT positive; 165/240 near-static; 45.3% of moving rollouts vs 99.2%).
  - Replace L605-606 (M16) with: "The critic acts in training and adds nothing at inference; classifier-free action guidance would act at sampling, needs a model trained with the action dropped, and doubles the denoiser evaluations, so the two are complements, and neither of our models uses guidance."
    - Support: L470-471; App. F.1 L1604; K10.
  - Replace M17 with: "Both runs use the same action coordinates, so the ablation isolates the critic."
- **People paragraph (L558-594).** Retitle per ERR-1.
  - Content:
    - people confirm every single-axis rollout (35/35, Wilson [90.1, 100], computed) against 5/32 without the critic;
    - 0/321 windows against the command;
    - pose passes all 71.
  - Then ERR-1's L579-583 replacement, pointing to the new Table `tab:dose`.
  - Then the parity, stratified: "Diagonals are where people pass fewest rollouts for every model they judged: Default $10$ of $36$, minWM $8$ of $25$, Yume-1.5 $11$ of $25$; overall pass rates are not distinguishable at this sample size ($63.4\%$, $64.0\%$, $66.0\%$; reweighted to an equal command mix, $63.9\%$, $64.0\%$, $66.0\%$)."
    - Support: CN human; K4 (computed).
  - Keep the real-footage gentle-curve sentence (23% vs 80%; gyro 5.8 vs 10.8); it still explains why people miss small turns.
  - Keep "on minWM the readout passes 80.0% and people 64.0%".
- **New Table `tab:dose`** (K2):
  - Rows: the six turning commands. Columns: turn component, Pi3X median turn (deg, n = 30 each), people pass (count).
  - Caption: "Turn under camera pose and people's verdicts for Default. People judged random subsets (Appendix Table~\ref{tab:human_direction}); a diagonal passes when both its travel and its turn are seen."
  - Support: CN dose; HS `pass_by_command.csv`.
  - Optionally add one line: diagonal travel 0.87 (forward) and 0.86 (backward) of pure travel, pooled (CN dose). Never per command (K3).
- **Response paragraph (L625-631).** Keep the readout sentence on backward throttle beyond −0.3, pointing to the appendix figure. Move Fig. 2 there.
- **Table 1.** Transpose: models as rows, the eight arrows as columns, no rotation.
- **Table 2 (`tab:control_evidence`).** Apply ERR-2.
- **Pre-empts:** A W1-W5, B W1-W4 and W6, C W1-W3 and W6.

### Sec. 4.2 Quality (L717-754)
- **First sentence.** Tie the paired-fidelity argument to the thesis: "under observed commands, agreement with the real continuation rewards copying the context, the failure the critic removes." Support: Sec. 4.1.
- **The rest:** keep. The caveats are interpretive (§5.2).

### Sec. 4.3 Stationarity
- Keep. Optionally add "the third point of the dose response" phrasing in Sec. 4.1: "and at the null command it holds still on all 32 contexts." Support: L814.

### Sec. 4.4 Combined (L827-840)
- **Resolve C's tension.** After the minWM and Matrix-Game 3.0 intervals: "The protocol resolves differences of roughly $\pm15$ points on these contexts; it cannot order the top three and places the other six below."
- Keep "not evidence of equivalence".
- Support: L830-840; CN branch-A, left recalibration and WorldCam sections. The "roughly ±15" is the half-width of [−15.4, +13.8] (computed).

### Sec. 5 Conclusion and Limitations (L842-865)
- **Opening.** Replace "Pixels are enough." with a critic-led headline.
  - Suggested: "Supervise what a world model renders, not only what it is told: with a latent critic that reads its own motion, a generator trained on unlabelled video stops copying its context and starts following commands."
  - Support: ablation; Fig. `fig:following_nocritic`.
- Then the existing summary, with ERR-1 applied: "steering that combines with throttle, in proportion on the right and about a third as far on the left, as camera pose shows". Support: CN dose.
- **Limitations.**
  - Cut M22 and M23.
  - Add the B scope clause: "actions that leave the camera still, such as manipulation".
  - Keep the rest once.
- **Last line (L863-865).** Keep, with "supervised in" emphasised.

### Appendix
- **App. B:** ERR-1 and ERR-2 replacements; §5 X1, X2.
- **App. B, new short paragraph "Turn under pose"** if Table `tab:dose` needs a home for its full values. Otherwise ERR-1's App. B replacement carries them.
- **App. F.3:** receives Fig. 2 with its caption unchanged.
- **App. G.1:** ERR-4.
- **App. I.5:** X8 (pending the authors' fact).

---

## 4. Rebuttal letter (draft, under 600 words)

We thank the reviewers. All three single out the same result as the paper's strongest: at equal compute, switching off one coefficient, the critic's gradient into the generator, decides between control and copying. The revision makes that result the paper's thesis.

**1. The critic is the contribution.** The same generator, data, action coordinates, teacher and compute (862 vs 857 GPU-h) without the critic's gradient copies its context: agreement with flipped commands stays negative for 4,000 steps while agreement with observed commands stays positive, and from rest it stands still in 165 of 240 rollouts. With the critic, sign-correct control is 97.9% under camera pose, which the critic never sees (16.2% without), and 98.8% by our readout (14.2%). Blinded annotators pass 35 of 35 single-axis rollouts with the critic and 5 of 32 without, and never see the critic-trained model move against a command (0 of 321 judgements).

**2. Why not pose or latent actions?** We would gently ask what the answer would change. The critic is a portable recipe: define the command in units you can measure on generated video, distil that measurement online into a latent critic, and train the generator through it. A pose-conditioned model uses its pose label as the target and a pose estimator as the readout, with the same construction; the revision states this as a drop-in recipe, demonstrated with tracked pixels and applicable to pose by construction. We use tracked pixels because they need no labels, calibration or training. Recorded commands are outside the setting and not an upper reference: on real footage, people agree with our yaw coordinate more than with the gyroscope (AUC 0.980 vs 0.901).

**3. Magnitude and composition, under pose (A-Q4, B-Q3, C-Q1/Q2).** From the existing step-5,000 rollouts: under Pi3X, every diagonal (turn 0.354) turns less than the pure turn (0.5) on its side, diagonal travel is 0.86-0.87 of pure travel, and the null command holds still on all 32 contexts. Against the model's own pure turn, right diagonals turn 0.69 as far (commanded 0.71) and left diagonals 0.34. People's verdicts follow these sizes: pure turns 18 of 18, right diagonals 9 of 15, left diagonals 1 of 21. We have corrected our earlier statement that the missed diagonals turn "about the commanded size"; that held in readout units only. The asymmetry is not in the yaw axis (pure turns 52.8° and 55.8°) or the origin (yaw offset 0.0013).

**4. Circularity (all).** Pi3X shows the same κ = 0.00 with people on Default's 71 study rollouts, because it too passes all of them. The pattern belongs to any sign test on this model, and pose confirms the motion and measures its size.

**5. Guidance and longer training (all).** Classifier-free action guidance needs a model trained with the action dropped, so it cannot be applied to these checkpoints. It also doubles sampling cost, whereas the critic adds nothing at inference, and the two can be combined. The copying signature is stable from step 1,000 to 5,000.

**6. Benchmark from rest (all).** A context-copier does nothing from rest, so every motion is the command's. Redirection against motion is tested on held-out moving windows by the FLIP probe.

**7. Smaller points.** The critic's input y is fixed data, so the generator can lower the loss only by changing what it renders (B). Reweighted to an equal command mix, human pass rates are 63.9, 64.0 and 66.0% (C). No Critic's diagonal count is corrected to 1 of 32; its 9.4% is unchanged.

**Revisions:** a critic-led title, abstract and contributions; a drop-in critic recipe; a pose-and-people turn table; corrected composition wording.

---

## 5. Overt honesty that hurts us

I read the whole v30 .tex, main text and appendix. Items applied by memos 3 and 4 are not repeated. Entries marked ERR are in §1.

### 5.1 Cut or rephrase

**Main text**

| # | Location (first words) | Quote | Why it costs us | Action |
|---|---|---|---|---|
| M1 | Abstract L74, "People pass our label-free model as often as ..." | "as often as two released models ... (63.4% against 64.0% and 66.0%, within the study's precision)" | Puts 63.4 next to 98.8, which is every reviewer's W1. C W6: an equivalence claim without a test. | CUT from the abstract; REPHRASE in Sec. 4.1 as the stratified, "not distinguishable" statement (K4). |
| M2 | Abstract L80-82, "throttle and steering combine ... in readout units the response grows ..." | "in readout units the response grows with command magnitude" | Concedes magnitude to the trained readout when pose now supports it. | REPHRASE to the pose statement (CN dose). |
| M3 | Abstract L84-86, "We evaluate on held-out rover rides ... as reference points, not a ranking." | "as reference points, not a ranking" | Fourth statement of the caveat; C finds it contradicts "significantly below". | REPHRASE into abstract sentence 6 (§3). |
| M4 | Intro L143, "The critic is what makes control work." | (keep) | The right thesis, buried mid-paragraph. | REPHRASE: promote it to paragraph 3's first line (§3). |
| M5 | Intro L146-148, "Trained only on the commands its own footage implies ..." | "follows commands chosen regardless of the context's motion" | Broader than the benchmark tests; all three reviewers attack it. | REPHRASE (A-W4 wording). |
| M6 | Intro Scope L161-162 | "we claim that this representation suffices, not that it is preferable" | Invites "then why not pose?"; frames the representation as the claim. | REPHRASE to the generality statement (§3 Scope). |
| M7 | Intro Scope L157-160 | "latent-action codes, which must be grounded with labels or inspection, are not signed ... so without that grounding they cannot serve as our critic's target" | A W3 turns "inspection" against our PCA naming. | REPHRASE: any grounded readout could teach the critic; ours needs no training. |
| M8 | Intro Scope L164-166 | "The released world models in Section 4 are reference points under a shared protocol, not controlled comparisons of action sources." | Repeats the Comparisons paragraph and the Table 3 caption; reads defensive in the Scope paragraph. | CUT. |
| M9 | Sec. 2 L245-250, "This is a design principle, not a measured comparison ..." | "This is a design principle, not a measured comparison, and it concerns the critic's readout, not the conditioning input" | Announces an untested comparison; C (v29) and B (v30) build on it. Under the new framing nothing needs qualifying. | CUT; replace with the generality statement (§3 Sec. 2). |
| M10 | Sec. 2 L216-220, "Latent-action codes must be grounded ..." | "and we do not treat such models as comparators" | Reads as avoidance. | CUT the clause; keep the signed-and-origin point inside the generality sentence. |
| M11 | Sec. 3.2 L362-365, "Components are selected solely by explained variance ..." | "their reading as throttle and yaw follows from the spatial structure" | A W3: "relies on inspecting", "a light form of grounding". | REPHRASE (§3 Sec. 3.2). |
| M12 | Sec. 3.3 L435-438, "Input shuffling shows ..." | the order: shuffling share first | B W8 quotes "2-6%" as a shortcut; the decisive argument (y is data) comes 15 lines later. | REPHRASE: gradient-path sentence first, then shuffling. |
| M13 | Sec. 4.1 L549-550 | "people provide the magnitude test" | ERR-3. | REPHRASE (ERR-3). |
| M14 | Sec. 4.1 L558 heading | "diagonals turn by about the commanded amount" | ERR-1. | REPHRASE (ERR-1). |
| M15 | Sec. 4.1 L579-583 | "Those turns are delivered at about the commanded size ..." | ERR-1. | REPHRASE (ERR-1). |
| M16 | Sec. 4.1 L605-606 | "Neither model is trained with the action dropped, so neither has an unconditional branch for classifier-free guidance" | Phrased as a gap; A W2 and B W3 quote it. | REPHRASE to the complement sentence (§3 Sec. 4.1; K10). |
| M17 | Sec. 4.1 L610-612 | "so the ablation tests the role of that measurement, not the choice of representation" | Negative framing that points reviewers at the untested representation comparison. | REPHRASE: "so the ablation isolates the critic." |
| M18 | Fig. 2 caption L640-643 | "so the two branches use different contexts" | Needed caveat, but C W3 and A W5 use the figure against the magnitude claim, and it is unreadable at print size (A W9). | MOVE the figure and caption, unchanged, to App. F.3; magnitude in the main text rests on pose. |
| M19 | Sec. 4.4 L834 | (no change) | | Add the resolution sentence (§3 Sec. 4.4). |
| M20 | Sec. 5 L844 | "Pixels are enough." | Leads with the representation, the part reviewers say is not shown to matter. | REPHRASE to the critic-led headline (§3 Sec. 5). |
| M21 | Sec. 5 L850 | "and pass it as often as two released models controlled by camera poses or trajectory-derived commands" | Same as M1. | REPHRASE: "and cannot separate it from the best released models on a joint test of control and quality" (Sec. 4.4). |
| M22 | Sec. 5 L858-859 | "and same-data pose or latent-action conditioning" | Lists as missing what the paper now argues is beside its claim; A W3 and B W2 cite the limitations list. | CUT. |
| M23 | Sec. 5 L859-861 | "Quality failures can grow with how far a rollout moves, while near-static rollouts fail control but can pass quality tests." | First half is unmeasured self-criticism (motion bins "NOT for use", CN readout checks); second half repeats Sec. 4.2. | CUT. |

**Appendix**

| # | Location (first words) | Quote | Why it costs us | Action |
|---|---|---|---|---|
| X1 | App. B L1177-1178, "Camera pose is a geometric alternative ..." | "Pi3X returned valid poses for all rollouts of our eight variants, but" | B W2 and B Q1 quote it verbatim. Table `tab:readout_generated`'s Pose n column (all 240) already shows the fact. | CUT the clause; keep "Pi3X returns no pose for 130 of the 1,920 released-model rollouts ...". |
| X2 | App. B L1136-1138, "These results support the use of PCA coordinates ..." | "rather than as calibrated measurements of physical motion" | A W5 and B W4 quote it. Broader than the evidence: yaw magnitude agrees with pose at r = 0.72, and the throttle r = 0.08 is a scale-free comparison (K9). | REPHRASE: "These results support PCA magnitude as a measure of movement strength; Pi3X translation is scale-free per sequence, so its throttle magnitude $r$ is not comparable across clips, while for yaw PCA magnitude agrees with pose at $r=0.72$ and with flow at $0.85$." Support: Table `tab:readout_real`; CN dose and PT ("scale-free"). |
| X3 | App. B L1251-1260 | "The two diagonals that turn by about the commanded amount ..." | ERR-1. | REPHRASE (ERR-1). |
| X4 | App. B L1284-1286 | "Backward-left ... combines a rare motion ... with Default's smallest diagonal turn ($0.310$)" | Wrong under pose; an explanation that does not fit forward-left. | CUT (ERR-1). |
| X5 | App. G.1 L2167 | "In this run, FLIP agreement is positive in all eight directions." | Duplicate of the preceding sentence. | CUT (ERR-4). |
| X6 | App. G.2 Fig. `fig:abl_injection` caption L2200-2201 | "Dual injection ... converges fastest and reaches the strongest response" | Single-run ordering stated as fact; memo 4 fixed the same wording in the text (L2186-2187) but not here. | REPHRASE: "in these single runs, dual injection converges fastest". |
| X7 | App. I.5 Table `tab:val_hf` rows and caption L3229-3243 | "original analysis"; "original-panel rescore"; "separate the original Laplacian analysis from rescoring" | Project history; reads as a downgrade from 0.85 to 0.68 (C S5 noticed it). | REPHRASE rows by reference, pending the authors' fact (FACT?, open since memo 4 X6). Do not cut the rows: dropping a visible higher AUC looks like hiding. |
| X8 | App. B L1281-1284, "This is consistent with a turn of the diagonal's size during forward travel being a gentle curve ..." | "rather than with the turn being absent" | Still true for visibility, but now pose shows the turn's size directly. | REPHRASE: "Pose shows the turn directly (Table~\ref{tab:dose}); the real-footage labels show that people rarely mark turns of this size during travel." |

**Count: 31 items.**
- 23 in the main text (M1-M23), 8 in the appendix (X1-X8).
- **Cuts: 10.** M1 (from the abstract), M8, M9, M10 (clause), M22, M23, X1 (clause), X4, X5, plus M18 as a move out of the main text.
- **Rephrases: 20.**
- **No change: 1** (M19, an addition).
- **Plus the genuine errors in §1:** ERR-1 (five locations) and ERR-2 (two tables plus CN).

### 5.2 Keep: caveats a reader needs to interpret a number

- **"At equal training compute"** (abstract, L378-379, L852): the scope of the critic claim.
- **The sign rule and the near-static rule, with its validation against people** (L542-553): define every control number.
- **The 6× oversampling and 5.9%** (L485-486): qualify "about 1%".
- **Reverse support of −0.3 vs commanded −0.5** (L503-504): interprets backward results.
- **"Within the study's precision" / "not distinguishable at this sample size"** for the human pass rates: qualifies 63.4 vs 64.0 vs 66.0.
- **"Pose turn is a median over 30 rollouts; people judged random subsets"** (new table caption): the two columns have different n.
- **Throttle-under-pose as a pooled ratio only** (K3): any per-command claim would be false for backward-left.
- **Default's per-diagonal human counts and κ = 0.00 with its reason** (L1213-1215; Table `tab:human_direction` caption): the raw human data.
- **Turn-matching contexts are also evaluation contexts, chosen by a yaw band** (L1732-1734): fairness; reviewers find it anyway.
- **Forward speed not matched** (L527): interprets baseline control.
- **Only our model is scored in its training domain** (L521-522; Table 3 caption).
- **In-sample instrument AUCs; κ = 0.40; intervals treat instruments as correct** (L736-745): the precision of the joint rate.
- **HF includes the candidate; leave-self-out** (L735-736): motivates Table `tab:hf_leave_self_out`.
- **"Not evidence of equivalence"; minWM 39-70% under near-stasis** (L833-836): qualifies 57.5 vs 58.3.
- **No correction for multiple comparisons** (L3553): qualifies the 1-of-21 setting.
- **Single training run per variant** (Table 4 caption; App. L.2).
- **Authored interface extensions; the zero-element no-op** (App. F.2).
- **Resolution rescoring: WorldCam 29.6 → 35.4** (L1623).
- **No-op flag fires on 6% of real continuations** (L822-823): the reference for the No-op column.
- **Style counts weather and lighting; relocation's ambiguous cases** (L3017-3021, L3104-3106).
- **Wet-lens exclusion** (L554-556): defines the denominators.
- **Sharp-turn readout caveat** (L1411-1413): justifies scoring backward turns with flow and pose.
- **No Critic's late FLIP drift on backward and backward-right** (Fig. `fig:following_nocritic` caption): describes what the figure shows; a reviewer reading the figure would find it.
- **Limitations after M22 and M23:**
  - lateral motion and pitch;
  - other cameras, platforms, backbones and datasets;
  - scenes dominated by moving objects;
  - beyond six seconds and downstream use;
  - plus B's scope clause on non-egomotion actions.
  - This is protection under G1. Do not lengthen it.

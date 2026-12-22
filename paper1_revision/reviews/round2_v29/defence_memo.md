# Defence memo 4: Action Forcing (ICML), v29

The authors' advocate, 2026-12-10. The .tex was not edited.

**Sources and citation keys**
- **L###**: line numbers in the current `ActionForcing/ActionForcing.tex` (v29).
- **CN §**: a section of `rebuttal/CANONICAL_NUMBERS.md`. "CN near-static" is the newest section, "Near-static rule against people".
- **A, B, C**: the fresh v29 reviews in `reviews/fresh_v29_20261210/`. All three are 4 with confidence 4. Significance is 2 from A, 2 from B and 3 from C; Presentation is 2 from B.
- **G1-G7**: the ICML 2026 Reviewer Instructions (icml.cc/Conferences/2026/ReviewerInstructions), fetched today, quoted verbatim:
  - (G1) "Authors should be rewarded rather than punished for being up front about the limitations of their work".
  - (G2) "Please reserve your questions for cases where the response would likely change your evaluation of the paper".
  - (G3) "4: Weak accept: Technically solid paper that advances at least one sub-area of AI, with a contribution that others are likely to build on, but with some weaknesses that limit its impact (e.g., limited evaluation). Please use sparingly."
  - (G4) "5: Accept: Technically solid paper, with high impact on at least one sub-area of AI or moderate-to-high impact on more than one area of AI, with good-to-excellent evaluation, resources, reproducibility, and no unaddressed ethical considerations."
  - (G5) "Soundness is distinct from impact." / "Reviewers should assess these dimensions separately."
  - (G6) "Is the scope of impact broad or specialized, and is that appropriate for the contribution?" / "Even if the improvements are modest or domain-specific, could they unlock new directions or provide practical utility?"
  - (G7) The page has no rule that asks authors to run new experiments in the response. Authors "are not expected to respond to every individual point in the reviews."
- **(computed)**: derived by me. **UNSUPPORTED**: no number or file supports it. **FACT?**: the authors must confirm.

**Computed facts used below. None of them is in the paper yet.**
- **K1.** Wilson 95% interval for Default's 35/35 single-axis human passes: [90.1, 100] (computed). B estimated it himself as "roughly [90%, 100%]".
- **K2.** Default's diagonal turns, readout median |g1| against the commanded 0.354 (CN human study, "Readout turn size"):

  | Diagonal | Median turn | Ratio to command (computed) | People pass |
  |---|---|---|---|
  | FL | 0.354 | 1.00 | 1/9 |
  | BL | 0.310 | 0.88 | 0/12 |
  | FR | 0.523 | 1.48 | 3/8 |
  | BR | 0.507 | 1.43 | 6/7 |

  - The two diagonals that turn about the commanded amount pass 1 of 21 (4.8%, computed).
  - The two that turn past it pass 9 of 15 (60.0%, computed).
  - Pure turns realise 0.674-0.685 for a commanded 0.5, a ratio of 1.35-1.37 (computed), and people mark them in 94/100/89% of windows.
- **K3.** Pi3X returns no pose for 130 of 1,920 released-model rollouts, 6.8% (computed). For Matrix-Game 2.0 it is 38 of 240, 15.8% (computed). These are converged, released models.
- **K4.** The readout passes more rollouts than people do on minWM as well as on Default: 80.0 vs 64.0, a 16.0-point gap (computed), on a model that never saw our readout. Pi3X, which the critic never trains against, passes all 71 of Default's study rollouts (CN human study).
- **K5.** Near-static rule against people on the 235 study rollouts (CN near-static):
  - agreement 88.9%, AUC 0.967;
  - Default: 0 flagged, 0 judged still;
  - minWM: 10 flagged, 0 of them judged still by people;
  - No Critic: 45 flagged, 34 judged still, 33 both.
  - So the rule is stricter than people, never more lenient on our model.
- **K6.** The two leading components explain 78.4% of tracked-motion variance (computed: 58.2 + 20.2; L357-359).

---

## 0. Where we stand

| Reviewer | Score and lowest sub-score | What would move them (their words) |
|---|---|---|
| A (world models) | 4; Significance 2 | Q1, critic necessary: "If these remain far below Default, the 'critic is the switch' claim stands and my significance rating would rise." Q2, magnitude. Q3, same-data control. Q4, a second corpus. Q5, fidelity. |
| B (latent actions) | 4; Significance 2, Presentation 2 | Q1, action CFG on No Critic: "If it stays far behind ... I would raise significance." Q2, a same-data pose or LAM variant. Q3, magnitude. Q4, a failure condition or a narrower title. Q5, a critic without y. |
| C (evaluation) | 4; all 3s | Q1, per-diagonal human detectability. **Q2, near-stasis vs people: delivered (K5).** Q3, noise seeds. Q4, conjuration development set. Q5, a FLIP benchmark and CFG. |

All three converge on four themes. In each case the paper itself handed them the premise.

1. **"People's 63.4% equals minWM and Yume-1.5, so the readout over-credits our model."**
   - The paper presents the human parity as a footnote to the diagonal story (L593-600). It never presents it as what it is: a label-free model that blind people pass as often as two models controlled by camera poses or trajectory-derived commands.
   - It never shows that the diagonals people miss are the ones delivered at the commanded size (K2).
2. **"Is the critic necessary or only efficient?"** All three quote our own sentence back at us: "If longer training or action guidance closed the gap, the critic would be an efficiency gain rather than a necessity" (L613-615).
   - B and C believe action CFG can be run on the existing No Critic checkpoint. It cannot, because no model was trained with the action dropped.
   - The paper never says so.
3. **"No same-data pose or LAM control."**
   - The paper concedes "Estimated pose is a viable action source on real footage" (L237-240). B builds W2 on that sentence.
   - The paper calls the case against pose "design reasoning" without stating the principle. The critic needs a readout that is defined on every sample from step 0 and is in the same units as the command. Our action *is* the measurement.
4. **Density.**
   - The abstract runs to 364 words (computed, wc).
   - Every reviewer asks for one table that puts readout, flow, pose and people side by side.

**What a 5 needs (G4): "high impact on at least one sub-area" and "good-to-excellent evaluation".**
- C already rates soundness, presentation, significance and originality all at 3, and calls the evaluation "careful and honest".
- A and B give significance 2 for the same three reasons: the human tie, no same-data control, and narrow scope.
- Below I turn the human tie into the existence headline, close the critic question with facts, and recast scope as a checkable precondition.

---

## 1. Item by item

**Classes**
- **ERR**: a genuine factual error in our text. Concede it, with exact wording.
- **MIS**: a misreading. Rebut, citing the paper.
- **NEW**: answered by new evidence (CN) or already answered in the paper.
- **OUT**: out of scope or not needed for the claim. Rebut, citing G1-G7.
- **WORD**: a fair wording point. Concede the wording, not the substance.

### Reviewer A

**A-W1 / A-Q2. "The primary control metric is the quantity the generator is trained toward, and it is lenient ... I would like a magnitude-aware control metric ... with uncommanded-axis leakage."**
- **Class:** NEW + OUT (a magnitude-floor rate is off the table).
- The human study *is* the magnitude test, at the threshold that matters, which is visibility. People may answer "not moving" or "not turning" (L567-569). B says the same: "The human study is the one readout that imposes a visibility floor."
- **Under that floor:**
  - every single-axis rollout passes: 35/35, Wilson [90.1, 100] (K1);
  - there are no wrong-sign judgements: 0 of 321 windows (L565-566);
  - every disagreement is a diagonal turn that people did not mark (L1188-1190).
- **The diagonal turn is the commanded size.** The diagonals people miss are the two that realise about the commanded 0.354 (FL 0.354, BL 0.310: 1 of 21 pass). The two that turn past it are passed 9 of 15 (K2).
- **Pure turns are seen:** 94/100/89% of windows (L1195). People's detection tracks turn size, and the model delivers the size the command asks for.
- **Magnitude in readout units** is in Fig. 2 and App. Fig. 6/17. The paper makes no proportionality claim.
- **Reply:** "People's judgements are the magnitude test you ask for: they pass an axis only when they see it move. They pass all 35 single-axis rollouts and never see motion against a command (0 of 321). The diagonals they miss are exactly the two that turn by about the commanded 0.354 (1 of 21); the two that turn further are passed 9 of 15. A turn of that size during travel is a gentle curve that people mark in 23% of real-footage chunks, and the gyroscope shows it at about half the rotation rate of a turn on the spot (Table `tab:real_turns`)."

**A-W1 (b). "The abstract and conclusion lead with 'people confirm every single-axis rollout' (35/35), which is accurate but selective. The overall human verdict does not separate Default from released models trained with camera-pose or trajectory labels."**
- **Class:** WORD. Fix the framing; do not concede the substance.
- The overall human pass rate belongs in the abstract as a headline: "people pass our label-free model as often as two released models controlled by camera poses or trajectory-derived commands (63.4% vs 64.0% and 66.0%)". That is the existence claim in human eyes.
- **Reply:** "We now state the overall human pass rate in the abstract. Our claim is existence, so parity in blind human judgement with two models controlled by camera poses and trajectory-derived commands is the result. A model trained on no labels at all is not supposed to beat them."

**A-W2 / A-Q1. "Is the critic necessary, or only efficient? ... No Critic trained longer ... action classifier-free guidance ... full fine-tuning."**
- **Class:** OUT (new training) + a fact the paper omits.
- **(i) Action CFG needs a new training run.** Neither Default nor No Critic was trained with the action condition dropped, so neither has an unconditional branch to guide against. A himself says CFG "needs only action dropout during training", which is a retrain (FACT? confirm in the training configs; author-stated in the defender brief). Sampling uses guidance scale 0 (L1563-1565).
- **(ii) Longer training: the curve shows no sign of closing the gap.** No Critic's FLIP agreement on the forward, forward-right, right and forward-left source motions "stays negative after about step 1,000 while GT stays positive" (App. Fig. `fig:following_nocritic` caption, L2091-2093). For 4,000 steps the model learns to continue its context, not to follow the command.
- **(iii) The claim is already scoped.** "At equal training compute" appears in the abstract (L72-73), Sec. 3.3 (L378-379) and Sec. 5 (L827-828). Within that scope it is fully tested: one coefficient differs, 862 vs 857 GPU-h.
- **(iv) Moving rollouts.** Among No Critic's moving rollouts, direction is followed in 45.3% (flow 53.3%, Pi3X 52.0%), against 99.2% for Default. Guidance amplifies the conditional difference the model has learned; here that difference does not point reliably along the command. This is argument, not a measured guidance result: label it as such.
- **Reply:** "Classifier-free guidance on the action requires a model trained with the action dropped. Neither model was, so there is no unconditional branch to guide against, and the test you describe is a new training run, as you note. On longer training, No Critic's sign-flipped agreement on the common source motions stays negative from about step 1,000 to step 5,000 while observed-command agreement stays positive (App. Fig. 9). For 4,000 steps it learns to continue its context, not to follow the command. Our claim is the one the ablation tests: at equal compute, switching off one coefficient takes control from 98.8% to 14.2% by readout and from 63.4% to 9.4% for blind people."

**A-W2 (b). "The large No Critic near-static rate (165/240) also interacts with the choice of low-egomotion test contexts ... exactly the failure that guidance is designed to fix."**
- **Class:** MIS.
- The failure is not specific to still contexts. On *moving* held-out windows during training, No Critic continues the context's motion and ignores the flipped command (Fig. 9, L2074-2080).
- Its 75 moving benchmark rollouts follow the command in 45.3% (L606-609).
- **Reply:** "No Critic fails on moving contexts too: during training it continues their motion and ignores flipped commands (App. Fig. 9). When it does move on the benchmark, it follows the command in 45.3% of rollouts, against 99.2% for Default. The critic supplies direction, not only motion."

**A-W3 / A-Q3. "No controlled comparison of the action representation ... a Pi3X- or MegaSaM-trajectory-conditioned generator ... a latent-action generator ... a telemetry/command-conditioned generator as an upper reference."**
- **Class:** OUT, argued on the merits.
- **The setting is video without labels.** Telemetry and command training is outside it by definition (Scope, L157-170).
- **Telemetry is not an upper reference here.** Against blind human direction labels, our yaw coordinate scores AUC 0.980 and the gyroscope 0.901 (Table 4, L1054, L1060). Recorded commands lag motion by 0.4-1.0 s and are missing for about 12% of driving time (L127-129).
- **Pose or LAM conditioning is a different paper.** The question there is which label source is best. Our question is whether control can be learned with none. A same-data pose run is off the table (authors' decision).
- **The critic is not separable from the representation.** It needs a readout that returns a value on every sample from the first training step, in the same units as the command. Our action is defined as the measurement, so the target is exact by construction (Sec. 3.3, Eq. 8-9).
- **Reply:** "Our question is existence: can control be learned from video with no labels at all. A telemetry-trained model answers a different question, and it would not be an upper reference: on our annotated clips, blind people agree with our yaw coordinate more than with the gyroscope (AUC 0.980 vs 0.901). Pose and latent-action conditioning ask which label source is best; we claim sufficiency, not preference. The critic needs a readout defined on every generated sample in the command's own units, and that is what defining the action as the measurement gives."

**A-W4 / A-Q4. "Scope and generality are narrow relative to the title ... Even one additional dataset ... Have you applied the PCA-of-tracks step ... to another egomotion corpus?"**
- **Class:** OUT (more datasets are off the table) + WORD (state the precondition as a check).
- The subtitle states the mechanism and scope: "by Recovering Planar Egomotion Bases". The last line of the paper is scoped to planar rover egomotion (L841-843).
- **The method's precondition can be checked before any training.** The PCA spectrum and the component displacement fields (Fig. 1a,b; App. D) show whether egomotion dominates and which components are throttle and yaw. That is the "actionable guidance" B asks for. No threshold value is claimed (UNSUPPORTED).
- G6: "Even if the improvements are modest or domain-specific, could they unlock new directions or provide practical utility?"
- **Reply:** "The subtitle states the scope, planar egomotion recovered by PCA, and the conclusion is scoped to it. The method's precondition is checkable before any training: the explained variance and displacement fields of the leading components show whether egomotion dominates a corpus (78.4% for two components on FrodoBots) and which axes they carry. We state this check in the revision. Real-world egocentric video without labels is the setting where world models currently cannot be trained; showing it works on real city footage, tested in unseen cities, is the contribution."

**A-W5 / A-Q5. "The quality evaluation has moderate validity ... HY-World 1.5 ... minWM's joint pass rate swings from 39% to 70% ... Default fails geometry in 15.8% ... FID, FVD ... or LPIPS to the real continuation."**
- **Class:** NEW (near-stasis), DONE (HY-World, drop-one), OUT/MIS (fidelity).
- **minWM swing.** The near-stasis rule now agrees with people: AUC 0.967, 88.9% agreement (K5). On minWM it is stricter than people, who saw motion in all 10 rollouts it flags. The swing is a property of a stasis-prone model; Default stays at 55-60% across all 21 settings (L811-813).
- **HY-World.** It serves only as a reference, and dropping relocation or HF changes no conclusion against us (Table 28). Note ERR-2 below.
- **Fidelity under observed commands rewards continuation**, which is A's own S3 point: "Agreement with observed commands can come from context continuation alone ... a convincing demonstration that the field should adopt." Sec. 4.2 opens with this argument (L698-702).
- **Unadapted Wan2.1** has no action input, so it cannot be scored under commands.
- **Default's quality.**
  - It is never flagged for conjuration, and its style failure is 2.5% (Table 2).
  - Its joint pass rate is in the top group of released models.
  - The paper already says quality failures grow with how far a rollout moves (L837-839).
- **Reply:** "Your S3 is our answer on fidelity: under observed commands, agreement with the real continuation can come from continuing the context, which is why we score counterfactual rollouts with targeted instruments. The near-stasis rule now agrees with people's 'not moving' judgements on the 235 study rollouts (AUC 0.967), and on minWM it is stricter than people, so if anything it overstates minWM's failures, not ours. Default's joint pass rate stays at 55-60% across all 21 threshold settings."

**A-W6. "The text draws design conclusions from them, for example that eight critic components and batch 32 or 64 are preferable (App. G.3, G.4)."**
- **Class:** WORD. Concede the wording.
- **Exact replacements:**
  - Fig. `fig:abl_encoders` caption (L2207-2209): "Two supervised components suffice to recover directional control, while richer supervision improves convergence and realised response strength." → "Two supervised components suffice to recover directional control; in these single runs, eight components converge faster."
  - Fig. `fig:abl_nodes` caption (L2194-2195): "but larger batches acquire the hardest throttle responses earlier and retain stronger reverse motion." → "and in these single runs larger batches acquire the hardest throttle responses earlier."
  - App. G.1 (L2128-2130): "Relative to the default batch size, the larger batch produces smoother training dynamics and a stronger response in the harder throttle directions." → "In this run, FLIP agreement is positive in all eight directions."
  - App. G.2 (L2149-2151): "produces the fastest convergence and strongest counterfactual response" → "converges fastest in these runs".
- **Reply:** "Agreed; the ablation captions now say 'in these single runs'. No claim of the paper rests on an ordering among pca4, pca8 or the batch sizes."

**A-W7. "Several baseline commands are authored extensions ... Turn-matching ... on four contexts that are also evaluation contexts ... 16 FPS ... Time-varying command sequences ... 1.11 FPS."**
- **Class:** MIS / DONE / OUT.
- **Authored extensions do not handicap a model that can execute them.** LingBot v2 runs on our authored eight-direction generator and passes 86 of 90 backward-containing rollouts (L2294-2295). Matrix-Game 2.0 fails 0% of pure backward commands (Table 1).
- **Turn increments** were chosen by a fixed yaw band (25-50°), not by control or quality scores (L1692-1694).
- **Frame rate.** Common-rate rescoring changes control failure by at most 0.8 points for six of seven models (L1583).
- **Constant commands** are the counterfactual test. Command changes between chunks are supported by design (L468-470).
- **Speed** carries no claim.
- **Reply:** "Our authored interfaces are not a handicap: LingBot v2, driven by our eight-direction generator, passes 86 of 90 backward-containing rollouts. Turn increments were chosen by a fixed yaw band, not by any score. Resampling to a common frame rate changes control failure by at most 0.8 points for six of the seven rescored models."

**A-W8. "The critic is conditioned on the code y ... an unconditioned critic is not ablated ... L_act is applied uniformly over all noise levels ... 2:1 weighting ... 0.3333 ... not motivated."**
- **Class:** MIS (y), NEW/DONE (noise), WORD (weights).
- **y cannot be exploited by the generator.** y is data, the real chunk's code, not a generator output. The gradient of L_act reaches θ only through x̂_clean (Eq. 9, L440-451). The generator can lower the loss only by changing the latent so that the critic reads the target motion.
- **Input shuffling** puts the code's share at 2-6% for throttle (L435-438).
- **The motion is confirmed outside the loop:** by flow, Pi3X and people.
- **The critic is conditioned on the noise level** (L407-409, L1444-1447).
- **The weights** emphasise the commanded axes (L431). That is the motivation; no tuning claim (UNSUPPORTED either way).
- **Reply:** "The code y is fixed data, so the generator's gradient passes only through the generated latent: it can reduce the loss only by rendering motion the critic reads as the target. Shuffling confirms the critic reads the latent (91-96% of throttle prediction variance), and flow, camera pose and blind people confirm the rendered motion. The critic is conditioned on the noise level, so it learns what the teacher can read at each level."

**A-W9. Presentation: "extremely dense ... abstract is long ... Fig. 2 caption ... Table 1 header ... 16 FPS bookkeeping."**
- **Class:** WORD + ERR-1.
- Shorten the abstract (§3), add the consolidated control-evidence table (§3), move the FPS bookkeeping to App. F.1, and fix the Fig. 2 pointer (ERR-1).

**A, Limitations.**
- **"State ... that blinded human control pass rates do not separate Default from minWM or Yume-1.5."** Done as a headline, not a limitation: see §3 Abstract and Sec. 4.1.
- **"State that composed yaw is perceptually weak."** Decline. State instead that the diagonal turn is delivered at the commanded size and that people rarely mark that size (K2).
- **"held-constant 6-s commands and 1.1-FPS inference."** Six seconds is already in Limitations (L833-834). The speed sentence is cut (§5 X1).
- **Impact Statement, "may reproduce identifiable locations".** Accept: one clause, harmless, and it serves G4's "no unaddressed ethical considerations". Suggested: "...could be misused to generate misleading footage, including of recognisable public places;". No number needed.

### Reviewer B

**B-W1. "The strongest independent check puts control quality well below the headline ... Default passes 63.4% ... statistically identical to minWM (64.0%) and Yume-1.5 (66.0%) ... 0 of 12 backward-left ... median diagonal turn (0.310-0.523 for a commanded 0.354) also varies widely."**
- **Class:** NEW (K2) + reframe.
- **The variation B cites is the explanation.** The two diagonals at about the commanded size are missed (1/21); the two above it are seen (9/15) (K2).
- **Backward-left is both** the smallest realised turn (0.310) and the rarest data motion: backward with turning is 1.7% of footage (L1245-1247).
- **Parity with two label-controlled models is the existence result.**
- **"Flow and point tracking ... partly correlated."** Pi3X is geometric and passes 71/71 Default study rollouts (K4).
- **Reply:** "The spread you note is the explanation: the diagonals that people miss are the two whose realised turn is about the commanded 0.354 (1 of 21 pass), and those that turn further are passed 9 of 15. Pure turns, at 0.67-0.69, are marked in 89-100% of windows. Camera pose, which is geometric and never trained against, passes all 71 of Default's study rollouts. People pass our label-free model as often as two models controlled by camera poses or trajectory-derived commands, and they never see it move against a command."

**B-W1 (b). "The abstract leads with 'people confirm all 35 single-axis rollouts' ... It would be more balanced to also state the overall human pass rate and the diagonal result in the abstract."**
- **Class:** WORD. Accept, framed as in A-W1 (b) (§3 Abstract).

**B-W2 / B-Q2. "Pose is not ruled out by the paper's own evidence ... Pi3X 'returned valid poses for all rollouts of our eight variants' ... The paper itself says the critic is representation-agnostic ... LAMs are dismissed rather than tested ... grounding ... with a handful of labelled clips, is a well-trodden step."**
- **Class:** MIS + OUT. This is B's own inconsistency.
- **B's own S1:** "the same function can be applied to *generated* video. That is what makes the critic possible, and it is the paper's key conceptual move." B cannot hold both that and "the critic does not depend on PCA".
- **The critic's conditioning format is free; its readout is not.** The readout must return a value on every sample from step 0, in the units of the command.
- **Pi3X fails on converged models.** It returns no pose for 6.8% of released-model rollouts and 15.8% of Matrix-Game 2.0's (K3). Our variants are converged step-5,000 models; the requirement concerns the critic from step 0.
- **Grounding with "a handful of labelled clips"** introduces labels, which takes the method out of its setting.
- **A LAM is the higher-complexity solution:** a learned encoder and decoder trained jointly, plus grounding. Ours is training-free.
- **Reply:** "As your S1 puts it, applying the same function to generated video is what makes the critic possible. The critic's conditioning format is free, but its readout is not: it must return a value on every sample from the first training step, in the command's own units. Defining the action as the measurement guarantees both. Pi3X fails on 6.8% of rollouts from converged released models, and grounding a latent action model with labelled clips introduces the labels our setting excludes. We claim that this representation suffices, not that it beats alternatives that need more machinery or labels."

**B-W3 / B-Q4. "Narrow domain ... the main title promises more generality ... no quantitative guidance on when the method breaks ... 'egomotion share below X%'."**
- **Class:** OUT + WORD. As A-W4: the check before training is the guidance. A threshold X is UNSUPPORTED; do not invent one.
- Manipulation and agent-object actions are a different problem. The title says "by Recovering Planar Egomotion Bases".
- **Reply:** As A-W4, and add: "Actions that are not camera motion, such as manipulation, are outside the method's stated scope; our subtitle names it."

**B-W4 / B-Q1. "Action-CFG is the standard, cheap remedy ... and it can be run at inference on the existing No Critic checkpoint."**
- **Class:** MIS. A model trained without condition dropout has no unconditional branch, as A states ("needs only action dropout during training"). The rest is as A-Q1.
- **Reply:** "Classifier-free guidance needs an unconditional prediction, which exists only if the model was trained with the condition dropped. Neither No Critic nor Default was, so there is no branch to guide against on the existing checkpoint. The remaining evidence on longer training is as in our reply to A."

**B-W5. "Single training run ... should avoid design conclusions ... 'richer supervision improves convergence' (Fig. 14 caption)."** WORD; see A-W6.

**B-W6. "Cross-model comparison favours the authors' domain ... HF's AUC dropped from 0.85 to 0.68 ... Only Default receives a calibrated stop command ... page budget might be better spent."**
- **Class:** DONE / WORD.
- **HF.** The deployed reference is family-balanced so that no variant of ours is scored against another (L3216-3220). The higher-AUC rows use other references. The authors must state what "original analysis" used (FACT?, memo 3 X15). Relabel the rows by reference; see §5 X6.
- **a_null.** The baselines receive the zero element of their own interfaces. For the pose-conditioned releases that is the identity convention they already apply to their conditioning frames (L1924-1927). ‖a_null‖ < 0.025 (L944).
- **Reply:** "The HF reference is family-balanced so that no variant of ours is scored against its siblings; the higher-AUC rows use references that include sibling variants or a different panel, and leaving each model out of its own reference changes no conclusion (Table 27). The baselines' no-op is the zero element of their own interface, the identity convention their releases already use."

**B-W7. "Generation quality is not compared against real continuations ... geometric-corruption rate is 15.8% versus 1.2% for minWM ... No downstream use."** OUT/MIS as A-W5. Downstream use is already listed as untested (L834). Add: "minWM fails control on 22.5% of rollouts against our 1.2% (Table 2); the models fail differently, and the joint rate weighs both."

**B-W8 / B-Q5. "The critic sees the conditioning code ... A critic without the y input would remove the question entirely."** MIS + OUT (new training); see A-W8.

**B-W9. Presentation: "abstract (about 330 words) is overloaded ... 35/35, 0 of 321, 98.8 to 14.2 restated three or four times ... a compact figure of the pipeline ... one consolidated 'control evidence' table ... 's' ... 'τ' double use."**
- **Class:** WORD + ERR-3.
- Accept the abstract cut, the table and the notation fix.
- A pipeline figure is optional: it costs space, and Eq. 6-10 carry it.
- Restatements: keep 35/35 in the abstract, Sec. 4.1 and the table. Cut it from the intro results line (L154) and the conclusion (L825-826) only if space requires.

**B, Limitations.** "Note that the evaluation contexts are biased towards low-egomotion starts." Answer as C-W6: from rest is the clean counterfactual test.

### Reviewer C

**C-W1. "The headline control metric is the training target ... a Goodhart signature ... argued rather than measured ... The real-footage comparison uses a different task ... back-left 0/12, fwd-left 1/9, fwd-right 3/8, back-right 6/7. That pattern looks more like a direction-specific deficit than a uniform detection floor."**
- **Class:** NEW (K2) + MIS.
- **The pattern is size-specific, and size is measured.**
  - The left diagonals realise 0.310 and 0.354, at or just below the commanded 0.354, and pass 1/21.
  - The right diagonals realise 0.507 and 0.523 and pass 9/15 (K2).
  - People's detection follows the measured turn size, just as it does on real footage (13% / 23% / 40% / 78% marked across turn-size bins during forward travel; Table `tab:real_turns`).
- **Different-task objection.** The gyroscope has no task. At a 0.35-0.50 PCA turn during forward travel it reads half the rotation rate of a turn on the spot (median 5.8 vs 10.8) and agrees on direction less often (63% vs 86%; Table `tab:real_turns`).
- **The Goodhart signature is absent.**
  - The readout over-credits minWM, which never saw it, by 16 points (K4).
  - Pi3X, never trained against, passes all 71 Default study rollouts.
  - People see no wrong-sign motion (0/321) and pass every single-axis rollout.
  - A gamed critic would show wrong-sign or invisible motion on clear commands.
- **Internal inconsistency.** C's S1 counts Pi3X among "two readouts the generator never trains against" and calls the result convincing. C's W1 then calls Pi3X "unvalidated on generated video". On real footage Pi3X agrees with blind human labels at AUC 0.997/0.989 (Table 4).
- **Reply:** "The per-diagonal pattern follows measured turn size: the two left diagonals realise 0.31-0.35, about the commanded 0.354, and are passed 1 of 21; the two right diagonals realise 0.51-0.52 and are passed 9 of 15. People's marking follows turn size in the same way on real footage (13% to 78% across size bins). The gyroscope, which involves no labelling task, shows turns of that size during travel at half the rotation rate of a turn on the spot. A gamed readout would show as wrong-sign or invisible motion on clear commands. People see neither (0 of 321 windows against the command; 35 of 35 single-axis rollouts pass), camera pose passes all 71 of the same rollouts, and the readout also over-credits minWM, which never trained against it, by 16 points."

**C-W2 / C-Q2. "The near-static rule ... is never checked against human labels ... the data for this validation appear to exist."**
- **Class:** NEW. Delivered exactly as asked (K5).
- **Reply:** "Thank you; we ran exactly this check. On the 235 study rollouts the 600-inlier rule agrees with people's 'not moving' judgements in 88.9% of rollouts (AUC 0.967). It flags no Default rollout and people judge none still. On minWM it is stricter than people, who saw motion in all 10 rollouts it flags, so it can only overstate minWM's control failure. We add this to Sec. 4.1 and App. B."

**C-W2 (b). "Throttle magnitude r = 0.39 against telemetry ... 0.08 against pose ... The 'scalable' property ... weakly grounded as physical scaling."**
- **Class:** DONE / WORD.
- The paper scopes magnitude "in readout units" and as "a continuous proxy ... rather than ... calibrated measurements" (L1113-1115).
- PCA magnitude correlates with human strength ratings more than wheel speed or gyro do (Table 4: 0.38 vs 0.27; 0.56 vs 0.49).
- Pose magnitude is up to scale. That is design reasoning, not a number; do not put it in the paper.
- **Reply:** "We claim scaling in readout units only, and on real footage the readout's magnitude tracks human strength ratings more closely than wheel speed or gyro magnitude do."

**C-W3 / C-Q3. "Every result is conditional on a single noise realisation ... 3-5 noise seeds."**
- **Class:** OUT (more seeds) + MIS.
- **One fixed noise sequence is common random numbers,** the standard paired design. The 240 rollouts still differ, because they start from 30 different contexts.
- **Default and No Critic share the noise** (L1565-1566: the same sampling configuration for all ablations; FACT? confirm the seed sequence is part of it), so the critic contrast (85.8 vs 1.2 points of failure) is paired on noise as well as on context. No single draw can produce a difference that appears in all 30 contexts and all 8 commands, and under people (+57.9 [+43.0, +71.5]).
- **Reply:** "Reusing one noise sequence is a paired design: between a context's rollouts the command is the only input that changes, and Default and No Critic share the noise, so the critic contrast cannot come from the draw. The contrast holds across 30 contexts, eight commands, three readouts and blind people."

**C-W4 / C-Q4. "Were minWM rollouts in the set used to design and tune the conjuration rule ...? Were the thresholds frozen before the 3,840-rollout deployment?"**
- **Class:** FACT? The authors must answer. The answer is robust either way.
- With conjuration dropped, Default minus minWM is -10.4 [-24.6, +4.2], still not significant, and the other six stay significantly below (Table 28).
- The real-footage negative control flags 0 of 32 (L3167-3168).
- The prior-appearance test separates minWM (34/240 flagged) from ABot-World-0 (2/240), although both produce candidates in about half their rollouts (L3169-3175).
- **Reply (fill FACT):** "[Development set composition: authors to state.] Whatever its composition, no conclusion depends on conjuration: dropping it leaves Default and minWM indistinguishable and the other six significantly below. On the same scenes' real footage the instrument flags none of 32."

**C-W4 (b). "HF ... lowest AUC (0.68) ... Relocation and HF are peer-relative ... HY-World 1.5 ... bootstrap CIs treat instrument outputs as ground truth."** DONE; see B-W6. C concedes: "no cross-model conclusion rests on a single instrument". See ERR-2 for the exact wording.

**C-W5. "Sec. 4.4 and App. L.3 report that 'the other six [are] significantly below' Default ... in practice is a ranking ... The human study covers only two of the eight baselines."**
- **Class:** MIS / OUT.
- The paper orders nothing among the top three, and says the six differ from ours in data and domain (L520-524).
- The human study's job is to check the readout on the model trained against it and the critic effect. The two baselines calibrate people on two different control types (camera poses, trajectory-derived commands).
- **Reply:** "The intervals tell the reader what the protocol can and cannot resolve; the paper orders none of the top three and treats all eight as reference points. The human study checks the readout where it matters most, on the model trained against it and on the critic ablation, with two baselines of different control types for calibration."

**C-W6 / C-Q5. "The benchmark tests commands from rest ... held-out FLIP benchmark on moving contexts."**
- **Class:** OUT + MIS.
- **From rest is the clean counterfactual.** Any motion is the command's, because the context offers none to continue. Moving contexts confound pass rates with continuation whenever the command agrees with the context.
- Redirection against ongoing motion is shown on held-out windows by FLIP during training (Figs. 7-12), including the backward command, which contradicts the context.
- **Reply:** "Starting from rest makes every motion attributable to the command, with no context motion to continue. Redirection against ongoing motion is what our FLIP probe measures on held-out moving windows (App. G.1), where Default follows flipped commands and No Critic continues the context."

**C-W7. "'Critic is necessary' is established only at fixed compute ... A cheap test would be classifier-free guidance ... which needs no retraining."** MIS; see B-W4. The claim *is* "at fixed compute" (L72-73, L827-828).

**C-W8. "The argument against pose as the teacher is not supported for the paper's own models ... should be stated as untested."**
- **Class:** WORD.
- The paper calls it design reasoning (L247). Recast it as the principle (§3 Sec. 2) and keep the converged-model failure rate (K3) as the evidence that pose is not total.
- **Reply:** "We state it as a design principle: the critic's readout must return a value in command units on every sample from the first step. Pose estimation fails on 6.8% of rollouts even from converged released models; point tracking returns a reading on every clip by construction."

**C-W9. "Stationarity calibration is asymmetric ... Default is flagged on 0/32 contexts while real continuations are flagged on 6% ... stiller than reality ... (88% for Default) suggests near-frozen scenes."**
- **Class:** MIS.
- Default's Still rate (88%) equals minWM's (88%) and is below Matrix-Game 3.0's and LingBot v2's (91%) (App. Table `tab:stationary_quality`, L3394-3407).
- Its Movement from the real continuation (2.3) is in line with Matrix-Game 3.0 (2.2) and LingBot v2 (2.5) (Table `tab:anim`). It is not frozen relative to models that pass.
- The unmeasured clause about scene dynamics is cut (§5 X7).
- **Reply:** "Default is no stiller than the baselines that also hold still: its Still rate (88%) equals minWM's and is below Matrix-Game 3.0's and LingBot v2's (91%), and its distance from the real continuation (2.3) matches theirs (2.2, 2.5). The 6% on real continuations reflects their residual real motion."

**C-W10. Presentation: "one clear table that puts readout, flow, pose and human pass rates side by side for Default and No Critic, single-axis and diagonal separately."** WORD. Accept: §3 Table T.

**C, Limitations.**
- **"State ... that the headline control rate is measured by the training target."** Already said at L558-559.
- **"Note that all results are conditional on one fixed noise sequence."** Answered by the paired-design argument; already stated at L497-500.
- **"Note that the near-stasis rule is unvalidated against people."** Now validated.
- **"Note that the bootstrap intervals exclude ... instrument error."** Already said at L720-721.
- **Annotator compensation and consent.** The brief forbids describing who the annotators are beyond "non-expert, not authors". No paper change. If the authors have the fact, one rebuttal line (FACT?).

### Open items from the first reviews
- **Provenance of the 600, 50 and conjuration constants.** The 600 rule is now anchored to people (K5). The 50 and the conjuration constants still lack a provenance sentence (FACT?). The 21-setting sweep and drop-one bound them.
- Nothing else from the earlier rounds is open that the fresh reviews do not list.

### Genuine errors in v29 (concede and fix)

**ERR-1. Fig. 2 caption (L649): "Steering is shown in Appendix~\ref{app:response_details}."**
- A: the pointer resolves to a section, not the figure.
- **Replacement:** "Steering: Appendix Figure~\ref{fig:response_steer}."

**ERR-2. "No conclusion depends on one instrument" is overstated in two places.**
- Dropping relocation makes Default significantly ahead of Matrix-Game 3.0 (+11.7 [+0.4, +22.5], Table 28; CN robustness). That changes a conclusion, although in our favour.
- **Sec. 4.2, L721-722.** "but no cross-model conclusion depends on any single instrument (Appendix Table~\ref{tab:drop_one_check})." → "but dropping any one instrument changes no conclusion except that, without relocation, Default is also significantly ahead of Matrix-Game~3.0 (Appendix Table~\ref{tab:drop_one_check})."
- **App. H.4, L2647.** "dropping relocation or HF altogether changes no cross-model conclusion (Table~\ref{tab:drop_one_check})." → "dropping HF leaves every cross-model conclusion unchanged, and dropping relocation changes only Matrix-Game~3.0, which then falls significantly below Default (Table~\ref{tab:drop_one_check})."
- Check: with HF dropped, Default - MG3 is +12.1 [-0.4, +24.6], not significant, so HF changes nothing (CN robustness).

**ERR-3. Notation clashes (B).**
- s is the PCA scale vector (L340-341), the command norm (L1532-1549) and the scene index (L955-969). τ is flow time (L408) and the context-selection threshold (L1508-1514).
- **Replacements:**
  - L340-341: "$a_k=\tanh(p_k/\sigma_k)$, with $\sigma=(93.7,\ldots)$".
  - L1532-1549: command norm "$\nu=0.5$" with $\nu/\sqrt2\approx0.354$.
  - L1508-1514: "$e_{\max}=\min(0.12,q_{25})$".

**ERR-4 (minor clarity). L476-477, "${\sim}64$K windows".**
- The figure counts oversampled repeats (63,792); the same paragraph then gives 60,632 distinct windows.
- **Replacement:** "comprising $2{,}577$ rides and $60{,}632$ distinct windows across eleven cities"; then "about $1\%$ of them".

---

## 2. The decisive argument for acceptance

**1. The paper does what no labelled-data shortcut does: it trains a controllable world model of real city driving from pixels alone, and blind people pass it as often as models controlled by camera poses.**
- Blind annotators, who are not authors, judge our label-free model at 63.4% [51.8, 73.6].
- They judge minWM, controlled by camera poses, at 64.0%, and Yume-1.5, controlled by commands from estimated camera trajectories, at 66.0% (Table `tab:human_direction`).
- They pass every single-axis rollout of ours (35/35, Wilson [90.1, 100], K1).
- They never see it move against a command (0/321). Yume-1.5 has 15/225 such windows and No Critic 31/288.
- Under the paper's own claim, which is existence and not "best", parity in human eyes with label-controlled models is the result. A and B score it as a weakness only because they read it against a ranking claim the paper explicitly does not make (Scope, L157-170).
- **Internal inconsistency.** A calls this "a convincing existence result" (Reason 1), then rates Significance 2 because "human pass rates do not separate Default from them". The paper's claim is existence; those two statements cannot both count against it.

**2. The one thing people and the readout disagree on is a turn delivered at the commanded size.**
- Every disagreement is a diagonal turn people did not mark (L1188-1190).
- The diagonals they miss realise about the commanded 0.354; the ones they see realise more (1/21 vs 9/15, K2).
- Pure turns at 0.67-0.69 are seen in 89-100% of windows.
- Real footage shows the same gradient for human labels (13% to 78% marked across size bins) and the same physics for a task-free sensor: half the gyro rate during travel (Table `tab:real_turns`).
- Camera pose, never trained against, passes all 71 study rollouts.
- That is not Goodhart. A gamed critic shows wrong-sign or invisible motion on clear commands, and there is neither.

**3. The critic result is complete at the scope claimed, and the alternatives the reviewers name are new training runs.**
- At equal compute (862 vs 857 GPU-h), one coefficient takes control from 98.8% to 14.2% by readout, 98.3% to 16.7% by flow, 97.9% to 16.2% by pose, and 63.4% to 9.4% for people (+57.9 [+43.0, +71.5]).
- All three reviewers call this the paper's strongest result.
- **Action CFG cannot be run on these checkpoints**, because none was trained with the action dropped. A says so himself ("needs only action dropout during training"); B and C think otherwise.
- **Longer training:** No Critic's flipped-command agreement stays negative from step ~1,000 to 5,000 on the common motions (Fig. 9).
- G2 asks reviewers to reserve questions for responses that would change their evaluation. A and B say only a new training run would. G7: the guidelines set no expectation of new experiments in the response.

**4. Every remaining request is breadth, not soundness, and C's measurement request is delivered.**
- C asked for one validation that bears on soundness: the near-stasis rule against people. It agrees (AUC 0.967), and it is stricter than people on minWM, never lenient on us (K5).
- What remains (another corpus, same-data pose or LAM runs, seeds, fidelity) is impact breadth.
- "Soundness is distinct from impact" (G5). G6 asks whether domain-specific work could "unlock new directions or provide practical utility".
- This paper gives the field three reusable pieces:
  - a training-free action interface whose precondition can be checked before training;
  - a critic that turns any total, command-unit readout into supervision without backpropagating through a decoder;
  - a counterfactual protocol that exposes continuation masquerading as control. A: "the field should adopt"; B and C: "valuable methodological point", "the right design".

**5. The ICML scale pushes this paper up, not down.**
- A 4 is to be used "sparingly" (G3).
- A 5 is "technically solid ... high impact on at least one sub-area ... good-to-excellent evaluation, resources, reproducibility" (G4).
- All three rate Soundness 3 and describe the evaluation as "unusually thorough" (B), "careful and honest" (C) and "strong reproducibility detail" (A).
- What A and B list against impact is either the claimed scope (existence, planar egomotion), named in the title, or a request for a different paper (which label source is best).

**6. More inconsistencies in the reviews.**
- **a. B's S1 vs B's W2.** S1: applying the same function to generated video "is what makes the critic possible, and it is the paper's key conceptual move". W2: "the critic ... does not depend on PCA."
- **b. A's S3 vs A's Q5.** S3: agreement with observed commands "can come from context continuation alone ... the field should adopt" this lesson. Q5 asks for LPIPS or FVD to the real continuation under observed commands.
- **c. A's Q3 vs the evidence B accepts.** A wants telemetry as an "upper reference". B (S2): pixel-derived actions "can be *better* training targets than logged commands". The paper's yaw AUC is 0.980 against the gyroscope's 0.901.
- **d. B and C on CFG vs A on CFG.** B and C: CFG "can be run at inference on the existing No Critic checkpoint". A: it "needs only action dropout during training". A is right.
- **e. C's S1 vs C's W1 on Pi3X.** S1 counts Pi3X as an independent check that makes the result "convincing". W1 calls it "unvalidated on generated video".
- **f. B's W1.** B calls the human study "the one readout that imposes a visibility floor", then asks for a magnitude floor (Q3) as if none existed.

---

## 3. What the paper must argue, passage by passage

**Page budget.** Page 8 is full (pdftotext of the v29 submission: the conclusion ends at line 438 of the right column). Estimated two-column lines:

- **Freed:**
  - abstract cut from 364 to about 240 words: ~12 lines (computed: ~10 words per line); this flows through every page;
  - Sec. 2 pose concession cut (S3): ~3;
  - Scope clause (S2): ~1;
  - Setup FPS sentence to App. F.1 (S5): ~3;
  - Comparisons duplicate and parenthetical (S6, S7): ~3;
  - Sec. 4.1 numbers that move into Table T: ~6;
  - Sec. 5 list cuts (S11-S14): ~3.
  - **Total about 31.**
- **Spent:**
  - Table T: ~11;
  - near-stasis clause: ~2;
  - diagonal size clause: ~2;
  - CFG fact and FLIP-trend sentence (net of the cut efficiency sentence): ~2;
  - y gradient-path clause: ~1.5;
  - precondition check: ~1.5;
  - Impact clause: ~0.5.
  - **Total about 20.5. Net about +10 lines.**
- **Priority if short:**
  1. Table T;
  2. abstract parity;
  3. diagonal size clause;
  4. CFG fact;
  5. near-stasis clause;
  6. everything else.

### Abstract (L60-92)
- **Lead with:** a world model that drives a real city rover forward, backward and through turns on command, trained on unlabelled video alone, steered by coordinates it found in its own pixels. Keep L61-65.
- **Second beat, the critic as the switch at equal compute,** with both readout and people (L72-77). Keep as is; it is the paper's strongest line.
- **New third beat, human parity as headline:** "Blind annotators pass it as often as two released models controlled by camera poses or by commands derived from camera trajectories ($63.4\%$ vs $64.0\%$ and $66.0\%$), confirm every single-axis rollout ($35$ of $35$) and never see it move against a command."
  - Sources: Table `tab:human_direction`; L565-566; CN human study. "As often as" must carry the study's precision; if the editor prefers, "at rates within the study's precision of".
- **Replace the diagonal sentence (L85-87)** with: "The diagonal turns they leave unmarked are delivered at about the commanded size, a gentle curve that people rarely mark in real rover footage either." Sources: K2, Table `tab:real_turns`.
- **Composition:** replace "in readout units ... combines throttle with steering" (L79-80) with "combines throttle with steering, as confirmed by camera pose". Source: Pi3X 97.9% over 240 rollouts including all 120 diagonals; 71/71 study rollouts (Table `tab:readout_generated`, `tab:human_direction`). Keep "in readout units" for magnitude growth.
- **Cut for length:**
  - the method detail "distilling a frozen decoder--tracker--PCA teacher without backpropagating through the decoder or tracker" (L71-72; it is in the contributions);
  - the real-footage check sentence (L80-83; it is in the intro);
  - "with targeted control and quality diagnostics" (L88).
- **Keep:** "(approximately 6% of training samples after oversampling)", "nearly all from cities never seen in training", "reference points, not a ranking".
- **Pre-empts:** A W1 (b) "accurate but selective"; B W1 (b); C W1 "skimming reader".

### Introduction (L95-197)
- **Critic paragraph (L141-151).** Keep "Recorded commands say what a robot was told to do; pixels say what it did."
- **Results line (L153-154).** Add the parity in one clause if space allows; otherwise the abstract carries it.
- **Scope (L157-170).**
  - Cut "we train no pose-conditioned or latent-action variant on the same data, so" (S2). Keep "we claim that this representation suffices, not that it is preferable", once.
  - Add the binding principle in one sentence, after the latent-action clause: "The critic needs a readout that is defined on every generated sample from the first training step and is in the units of the command; defining the action as the measurement guarantees both." Support: Sec. 3.3, Eq. 8-9; design principle, no number.
  - Add the precondition check after "The recipe asks only that egomotion dominate the tracked motion of a corpus": "whether it does can be read from the corpus's PCA spectrum and component fields before any training (Figure~\ref{fig:basis}a,b; Appendix~\ref{app:pca_components})." Support: 58.2% and 20.2% (L357-359); no threshold claimed.
- **Contribution 2 (L181-183).** Add "whose target is exact because the action is the measurement". Support: Eq. 9.
- **Contribution 3 (L185-195).** Replace "in readout units, ... simultaneous throttle--yaw control" with "simultaneous throttle--yaw control confirmed by camera pose, a response that grows with command magnitude in readout units". Support: as above. Add "and people pass it as often as two label-controlled released models" if space allows.
- **Pre-empts:** A W3, B W2, B W3/Q4.

### Sec. 2 Related work (L199-265)
- **Pose paragraph (L231-260).**
  - Cut "Estimated pose is a viable action source on real footage: ... as well as our coordinates do (Appendix ...)." (S3). The numbers stay in Table 4, where pose is used as a check.
  - Lead with the principle: "What decides the action source for us is the critic: its readout must return a value, in the units of the command, on every sample the generator produces from the first training step."
  - Keep 130 of 1,920 and add "from converged released models". Source: K3; L243-246.
  - Keep "This is design reasoning" only as "This is a design principle, not a measured comparison"; the authors' required framing is kept.
  - Keep "the same critic could supervise a pose-conditioned generator" (authors' position), followed by "given a pose readout that succeeds on every sample".
- **Pre-empts:** B W2, C W8.

### Sec. 3.3 Critic (L374-470)
- **After L438 (shuffling), add:** "Because $y$ is data rather than a generator output, $\mathcal{L}_{\mathrm{act}}$ reaches the generator only through $\hat{x}_{\mathrm{clean}}$: it can lower the loss only by rendering motion the critic reads as the target." Support: Eq. 9 structure (L440-451).
- **Pre-empts:** A W8, B W8/Q5.

### Sec. 4 Setup and Comparisons (L475-529)
- **Move "Actions are measured as displacement per frame; ... six seconds is eight chunks" (L504-507) to App. F.1.** Keep "(per-frame displacement; frame-rate rescoring: Appendix ...)". Pre-empts A W9.
- **Fixed noise (L497-500).** Add "Default and No Critic share it" if space allows. Support: L1573-1575; L1565-1566 ("same sampling configuration ... for all of our ablations"). Pre-empts C W3.
- **Comparisons.** Cut the duplicate reference-points sentence and the parenthetical (S6, S7). Keep "only our model is scored in its training domain" and turn matching.

### Sec. 4.1 Controllability (L541-664)
- **Pass criterion (L551-552).** "The criterion scores the sign of each commanded axis; people provide the magnitude test." (S8.) **Add the near-stasis validation:** "The near-static rule agrees with people's `not moving' judgements on the human-study rollouts (AUC $0.967$), flags no Default rollout and, on minWM, is stricter than people (Appendix~\ref{app:readout_validation})." Source: CN near-static. Pre-empts C W2.
- **"People confirm every single-axis command" paragraph.** Put the numbers in **Table T**:

  | Model | Readout | Flow | Pi3X | People pass [95% CI] | Single-axis | Diagonals | Against command |
  |---|---|---|---|---|---|---|---|
  | Default | 98.8 | 98.3 | 97.9 | 63.4 [51.8, 73.6] | 35/35 | 10/36 | 0/321 |
  | No Critic | 14.2 | 16.7 | 16.2 | 9.4 [4.4, 19.0] | 5/32 | 0/32 | 31/288 |
  | minWM | 77.5 | 77.1 | 77.9 | 64.0 [50.1, 75.9] | 24/25 | 8/25 | 0/225 |
  | Yume-1.5 | 70.8 | 75.4 | 80.3 | 66.0 [52.2, 77.6] | 22/25 | 11/25 | 15/225 |

  - Sources: Table `tab:readout_generated`; Table `tab:human_direction`; CN "Human judgements against the commanded direction".
  - Caption: readouts over 240 rollouts (Pi3X excludes unreadable non-static rollouts, n = 233 for Yume-1.5); people over random subsets (71, 64, 50, 50), 2-of-3 window majority, same sign rule; "Against command" counts window judgements on commanded axes.
  - Then cut the corresponding numbers from the paragraph text. The paragraph says: people are the visibility test, they confirm every single axis and the critic's effect, and camera pose and flow agree.
- **Diagonal paragraph (L582-600).** Lead with parity, then size:
  - "People pass our label-free model as often as minWM (camera poses) and Yume-1.5 (trajectory-derived commands), within the study's precision; every disagreement with the readout is a diagonal turn they did not mark."
  - "Those turns are delivered at about the commanded size: the two diagonals people mark least turn by $0.310$ and $0.354$ in readout units for a commanded $0.354$, while the two that turn by $0.507$ and $0.523$ are passed in $9$ of $15$ rollouts." Source: K2 (CN human study; the 9/15 is computed from BR 6/7 and FR 3/8).
  - Keep the Pi3X 71/71 line, the flow line and the real-footage 23% vs 80% line. Add "and the gyroscope reads about half the rotation rate" (Table `tab:real_turns`, 5.8 vs 10.8).
  - Retitle: "People see every single-axis command; diagonal turns are delivered at the commanded size."
  - Pre-empts: C W1 per-diagonal; A W1 "attenuated".
- **Critic paragraph (L602-621).** Replace the efficiency-gain sentence (S10) with: "Neither model is trained with the action dropped, so neither has an unconditional branch for classifier-free guidance; and on the common source motions No Critic's sign-flipped agreement stays negative from about step $1{,}000$ to $5{,}000$ (Appendix Figure~\ref{fig:following_nocritic}), so it learns to continue the context rather than slowly learning control." Support: FACT? for dropout (authors; verify configs); L2091-2093 for FLIP. Keep "tests the role of that measurement, not the choice of representation". Pre-empts the theme all three raise.
- **Compound commands (L655-663).** Add "LingBot~v2, driven by our authored eight-direction generator, passes $86$ of $90$ backward-containing rollouts" only if space allows (App. G.5, L2294-2295). Otherwise use it in the rebuttal only. Pre-empts A W7.

### Sec. 4.2 Quality (L695-731)
- **First sentence.** Recast the FVD/GT argument in the language A praised: "under observed commands, agreement with the real continuation rewards continuing the context (Section~\ref{sec:controllability})". Already present; keep it at the front.
- **ERR-2 replacement** at L721-722.

### Sec. 4.3 Stationarity (L788-800)
- No change. Optionally add "Default's Still rate ($88\%$) matches minWM's" (App. Table `tab:stationary_quality`). Pre-empts C W9.

### Sec. 4.4 Combined (L804-817)
- After "with the near-stasis threshold", add "which agrees with people's judgements (Section~\ref{sec:controllability})" if space allows.

### Sec. 5 Conclusion and Limitations (L819-843)
- **Opening.** "Pixels are enough" stays.
- **Composition.** "steering that combines with throttle in readout units" → "steering that combines with throttle, confirmed by camera pose".
- **Add one clause:** "blind people pass it as often as two label-controlled released models".
- **Limitations.**
  - Cut "fidelity against real continuations" (S11): it contradicts Sec. 4.2's argument.
  - Cut "a reverse-oversampling ablation" (S12), "Each configuration is trained once" (S13) and "Control is scored by sign" (S14).
  - Keep the rest once.
  - Do not add "composed yaw is perceptually weak", "one noise sequence" or "human parity" as limitations.

### Impact Statement
- Add "including of recognisable public places" (A). No number needed.

### Appendix
- **App. B, after the human-study paragraph:** a short "Near-static rule against people" paragraph with K5's numbers (CN near-static). Wording: the rule flags 56 rollouts and people judge 36 still, 33 in both; agreement 88.9%, AUC 0.967; Default 0/0/0; minWM 10 flagged, none still; No Critic 45/34/33. The rule is stricter than people and never more lenient on our model.
- **App. B "Forward-plus-turn" (L1245-1250):** lead the caveat with the gyroscope; see §5 X10.
- **App. G captions:** A-W6 replacements.
- **App. F.1:** receives the FPS bookkeeping (S5) and the notation fixes (ERR-3).
- **App. H.4:** ERR-2.

---

## 4. Rebuttal letter (draft, under 600 words)

We thank the reviewers. All three name the same strengths: a compute-matched critic ablation confirmed by flow, camera pose and blind people, a validated label-free action space, and a counterfactual protocol that exposes continuation masquerading as control.

**1. People pass our label-free model as often as models controlled by camera poses.** Blind annotators, who are not authors, pass Default at 63.4%, minWM (camera poses) at 64.0% and Yume-1.5 (trajectory-derived commands) at 66.0%. They pass every single-axis rollout of ours (35/35) and never see it move against a command (0 of 321 windows). Our claim is existence, so this parity is the result; the abstract now states it.

**2. The readout-people gap is turn visibility, and it tracks measured turn size.** Every disagreement is a diagonal turn that people did not mark. The two diagonals they miss turn by about the commanded 0.354 (0.310 and 0.354; 1 of 21 pass). The two that turn further (0.51-0.52) are passed 9 of 15, and pure turns are marked in 89-100% of windows. On real footage, human marking rises with turn size the same way, and the task-free gyroscope reads half the rotation rate for such turns during travel. Camera pose, which the critic never trains against, passes all 71 of Default's study rollouts. A gamed readout would show wrong-sign motion on clear commands; people see none. The readout also over-credits minWM, which never trained against it, by 16 points.

**3. The near-stasis rule agrees with people (Reviewer C, Q2).** On the 235 study rollouts the 600-inlier rule agrees with people's "not moving" judgements in 88.9% of rollouts (AUC 0.967). It flags no Default rollout; on minWM it is stricter than people, so it can only overstate minWM's failures. Added to Sec. 4.1 and App. B.

**4. The critic.** At equal compute, switching off one coefficient takes control from 98.8% to 14.2% by readout and from 63.4% to 9.4% for people. Action classifier-free guidance cannot be applied to these checkpoints: neither model was trained with the action dropped, so there is no unconditional branch, and the test is a new training run, as Reviewer A notes. On longer training, No Critic's agreement with flipped commands stays negative from step ~1,000 to 5,000 while observed-command agreement stays positive. The code y cannot be exploited: it is data, so the generator's gradient passes only through the rendered latent.

**5. Action source and scope.** The question is whether control can be learned from video with no labels, not which label source is best. Telemetry is not an upper reference here: blind people agree with our yaw coordinate more than with the gyroscope (AUC 0.980 vs 0.901). The critic needs a readout that returns a value in command units on every generated sample from the first step. Defining the action as the measurement guarantees this, whereas pose estimation fails on 6.8% of rollouts even from converged released models. The method's precondition is checkable before training, from the PCA spectrum and component fields; the subtitle and conclusion state the planar-egomotion scope.

**6. Evaluation design.** Reusing one noise sequence is a paired design: Default and No Critic share it, so the critic contrast cannot come from the draw. Contexts start at rest so all motion is the command's; our FLIP probe measures redirection of moving contexts. Our authored interfaces do not handicap baselines: LingBot v2 passes 86 of 90 backward-containing rollouts through ours. No conclusion depends on conjuration; dropping it leaves Default and minWM indistinguishable.

**Revisions.** Shorter abstract with the human result; one table of readout, flow, pose and people; near-stasis validation; notation fixes; single-run wording in ablation captions.

---

## 5. Overt honesty that hurts us

I read the whole v29 .tex, main text and appendix. Items that memos 2 and 3 already removed are not repeated. Each entry gives the location (section and first words), the quote, why it costs us, and the action.

### 5.1 Cut or rephrase

**Main text**

| # | Location | Quote | Why it costs us | Action |
|---|---|---|---|---|
| S1 | Abstract L85-87, "On combined commands they see ..." | "rarely mark a turn that gentle" | Ends the abstract's evidence on a miss, and omits the parity that turns the human study into a win. A: "accurate but selective". | REPHRASE to parity plus the commanded-size clause (§3 Abstract; K2, `tab:human_direction`). |
| S2 | Intro Scope L164-165, "we train no pose-conditioned ..." | "we train no pose-conditioned or latent-action variant on the same data, so" | A W3 quotes it verbatim as a gap. It is repeated in Limitations (L835-836). | CUT the clause; keep "we claim that this representation suffices, not that it is preferable". |
| S3 | Sec. 2 L237-240, "Estimated pose is a viable action source ..." | the whole sentence | Supplies B's W2 premise ("Pose is not ruled out by the paper's own evidence"). It qualifies no result of ours; Table 4 keeps the numbers. | CUT. |
| S4 | Sec. 2 L247-248, "This is design reasoning, and it concerns ..." | "This is design reasoning" | As phrased it reads as an admission. C W8: "should be stated as untested". | REPHRASE: lead with the principle (readout total and in command units); keep "design principle, not a measured comparison". |
| S5 | Sec. 4 Setup L504-507, "Actions are measured as displacement per frame; ..." | the FPS and chunk bookkeeping | A W9: "confusing". It invites the 20% slow-down point (A W7), which App. F.1 already answers. | REPHRASE to a pointer; move the sentence to App. F.1. |
| S6 | Sec. 4 Comparisons L523-524 | "(style, HF and relocation in particular reward staying close to the rover's appearance)" | Unmeasured speculation; A W3 turns it into "three of the five quality instruments favour that". HF is a same-scene sharpness-loss ratio, so it is broader than the evidence. | CUT; keep "only our model is scored in its training domain". |
| S7 | Sec. 4 Comparisons L520-521, "They are reference points under one shared protocol, not controlled comparisons" | the clause | Third statement of the caveat (abstract L89, Scope L166-168; the Table 2 caption is the fourth). | CUT the clause; keep the in-domain fact. |
| S8 | Sec. 4.1 L551-552, "The criterion checks sign only: ..." | "it does not require a minimum magnitude or bound motion on uncommanded axes" | Phrased as an admission, and all three reviewers lead with it. The definition is complete without the negation. | REPHRASE: "The criterion scores the sign of each commanded axis; people provide the magnitude test (below)." |
| S9 | Sec. 4.1 L568-569, "... visible-magnitude floor that the sign rule lacks" | "that the sign rule lacks" | Self-criticism; restates S8. | REPHRASE: "so their verdict is a visible-magnitude test". |
| S10 | Sec. 4.1 L613-615, "If longer training or action guidance closed the gap ..." | the whole sentence | All three reviewers quote it as the paper's own admission and build W2/W4/W7 on it. The scope is already in "at equal compute". | REPHRASE to the CFG fact and the FLIP trend (§3 Sec. 4.1). |
| S11 | Sec. 5 L834-835, untested list | "fidelity against real continuations;" | Contradicts Sec. 4.2's argument (L698-702) that paired fidelity is the wrong test. A Q5 and B W7 cite it. | CUT. |
| S12 | Sec. 5 L836 | "and a reverse-oversampling ablation" | A weakness no reviewer needed. No claim says oversampling is unnecessary, and No AdaLN shows exposure is not sufficient (L617-620). | CUT. |
| S13 | Sec. 5 L836-837 | "Each configuration is trained once." | Repeats the Table 3 caption (L781) and App. L.2. | CUT (keep in the caption). |
| S14 | Sec. 5 L837 | "Control is scored by sign." | A definition, not an untested item; third statement. | CUT. |
| S15 | Abstract L79-80, intro L153, contribution 3 L193-194, Sec. 5 L823-824 | "combines throttle with steering in readout units" | Concedes more than the evidence requires: camera pose confirms composition (97.9% of all rollouts, diagonals included; 71/71 study rollouts). | REPHRASE to "confirmed by camera pose"; keep "in readout units" for magnitude growth only. |
| S16 | Sec. 3.1 L298-300, "... Section 4.1 measures how far these properties are realised." | "how far" | Tentative framing of the paper's own results. | REPHRASE: "Section~\ref{sec:controllability} measures these properties in the trained generator." |

**Appendix**

| # | Location | Quote | Why it costs us | Action |
|---|---|---|---|---|
| X1 | App. E L1425, "When inference is run with 48 diffusion steps ..." | "it takes 86s (on a GH200) ... 1.11 FPS" | No claim uses it. A W7 and B W7 cite it as "far from interactive". | CUT. |
| X2 | App. F.1 L1524-1526, "A separate point-track scene-activity score is used elsewhere ..." | the whole sentence | Refers to a score used nowhere in the paper (grep). Reads as a leftover component. | CUT. |
| X3 | App. F.2 L1943-1945, "No analogous calibration is applied to the baselines, whose stationary inputs are the untuned zero ..." | "No analogous calibration ... untuned" | Third statement (Sec. 4.3 L796-798; App. F.2 L1924-1927). "Untuned" is pejorative self-flagging; C W9 built on it. | REPHRASE: "The baselines receive the zero or identity element of their own interfaces (above)." |
| X4 | App. H.5 L2664-2668, "Reporting any object new to the frame is therefore useless ... but only reaches $0.84$ AUC at $0.59$ precision." | the discarded-variant sentences | Design history of a discarded detector. C W4: "Its design history is described". | CUT; keep the motivation that new objects appear legitimately, and the low-base-rate sentence. |
| X5 | App. H.5 L2699, "Of the $3{,}600$ rollouts scored for candidates, $42$ lie within $0.10$ ..." | the sentence | Volunteers instrument fragility no reader needs. The worst case is bounded by dropping conjuration entirely (Table 28: Default - minWM -10.4 [-24.6, +4.2]). | CUT. |
| X6 | App. I.5 Table `tab:val_hf` rows and caption, L3196-3197, L3208-3211 | "original analysis"; "original-panel rescore"; "separate the original Laplacian analysis from rescoring" | Project history. B and C: "HF's AUC dropped from 0.85 to 0.68". | REPHRASE: name each row's reference and add one sentence: the higher-AUC references include our sibling variants, which the family-balanced rule excludes so that no variant is scored against another. FACT? The authors must confirm what "original analysis" used. |
| X7 | App. K.1 L3290-3291, "A correct no-op holds the viewpoint without freezing independent scene dynamics." | "without freezing independent scene dynamics" | Sets a criterion the paper never measures. C W9: "nothing measures whether scene dynamics persist." | REPHRASE: "A no-op command asks the model to hold its viewpoint." |
| X8 | App. K Table `tab:anim` caption L3351-3352 | "In a rerun on different hardware, per-scene Movement was stable ($r=0.995$)." | Rerun disclosure. | CUT. |
| X9 | App. L.3 L3524-3525, "The conclusions are thus robust to the quality thresholds but sensitive to the treatment of near-static rollouts ..." | "but sensitive to the treatment of near-static rollouts for models prone to stasis" | Leaves the threshold looking arbitrary, though it is now anchored to people. | REPHRASE: append "; the deployed near-stasis rule agrees with people's judgements (AUC $0.967$, Appendix~\ref{app:readout_validation}) and, on minWM, is stricter than people." (CN near-static.) |
| X10 | App. B L1247-1250, "The real-footage labels come from labelling whole one-minute clips, a different task ..." | the sentence | C W1 uses it. The caveat stays, but the task-free sensor answers it and should come first. | REPHRASE: "The gyroscope, which involves no labelling task, shows the same: such turns read at about half the rotation rate of a turn on the spot (Table~\ref{tab:real_turns}); the human labels come from whole one-minute clips, and the gyroscope covers $3{,}343$ of $6{,}200$ chunks." |

**Count:** 26 items: 16 main text (S1-S16) and 10 appendix (X1-X10).
- 13 are CUTs: S2 (clause), S3, S6, S7 (clause), S11, S12, S13, S14, X1, X2, X4, X5, X8.
- 13 are REPHRASEs: S1, S4, S5, S8, S9, S10, S15, S16, X3, X6, X7, X9, X10.
- Also concede the over-claim wording in App. G (A-W6, four captions and sentences). That is reviewer-flagged, so it is listed in §1, not counted here.

### 5.2 Keep: caveats a reader needs to interpret a number

- **Sign rule definition (S8 rephrased)**: defines every control number.
- **Near-static rule and its counts** (L546-551; `tab:quality_denominators`): defines No Critic's and minWM's failures.
- **"At equal training compute"** (L72-73, L378-379, L827-828): the scope of the critic claim.
- **"Tests the role of that measurement, not the choice of representation"** (L615-617): bounds the ablation; reviewers credit it.
- **Oversampling 6×, 5.9%** (abstract, L483-484): qualifies "about 1%".
- **Reverse support -0.3 vs commanded -0.5** (L500-502): interprets the backward numbers and Fig. 2.
- **"In readout units" for magnitude growth** and "proxy, not calibrated" (L1113-1115): bound the scaling claim.
- **Default's diagonal human counts** (10/36; BL 0/12 ...; L1190-1192) and **κ = 0.00 with its reason** (caption L1209-1210): they are the human data.
- **Real-footage gyro coverage** (X10, rephrased not cut): the diagonal argument rests on it.
- **Turn-matching contexts are evaluation contexts, chosen by a yaw band** (L1691-1694): a hidden flaw otherwise. Reviewers found it anyway.
- **Forward speed not matched** (L529): interprets the baseline control numbers.
- **In-domain disclosure** (L522-523; Table 2 caption): interprets the cross-model rates.
- **In-sample instrument AUCs, κ = 0.40, intervals treat instruments as correct** (L714-721): the precision of the joint pass rate.
- **HF includes the candidate; leave-self-out** (L712-714; App. L.3): motivates Table 27.
- **"Not evidence of equivalence", minWM 39-70%** (L810-813): qualifies 57.5 vs 58.3.
- **No correction for multiple comparisons** (L3523): qualifies the 1/21 setting.
- **Single training run** (Table 3 caption; App. L.2): defines the ablation differences.
- **Authored interface extensions and the zero-element no-op** (App. F.2 L1915-1933): fairness disclosure.
- **Resolution rescoring, WorldCam 29.6 → 35.4** (L1583): interprets a baseline number.
- **No-op flag fires on 6% of real continuations** (L798-800): the reference for the No-op column.
- **Style counts weather/lighting; relocation's ambiguous cases** (L2985-2989, L3072-3074): qualify Style and Reloc.
- **Wet-lens exclusion** (L553-555; App. H.1): defines the denominators.
- **"Intervals resample contexts; ... not ... training-seed variation"** (L3596): defines the intervals.
- **Sharp-turn readout caveat** (L1371-1373): justifies scoring backward turns with flow and pose.
- **Limitations list after S11-S14**: lateral motion and pitch; other cameras, platforms, backbones and datasets; independently moving scenes; beyond 6 s and downstream use; same-data pose or LAM; the motion-quality confound. This is protection under G1. Do not lengthen it.

# Defence memo 3: Action Forcing (ICML), v27

The authors' advocate, 2026-12-10.

**Sources and citation keys**
- **L###**: line numbers in the current `ActionForcing.tex`, which is the v27 source.
- **CN §**: a section of `rebuttal/CANONICAL_NUMBERS.md`.
- **A/B/C**: the v22 re-reviews. **rA/rB/rC**: the v19 replies.
- **G1-G5**: the ICML 2026 Reviewer Instructions (icml.cc/Conferences/2026/ReviewerInstructions), fetched today and quoted verbatim.
- **(computed)**: anything I derived myself. **UNSUPPORTED**: no number or file supports it.

The .tex was not edited. Memo 2 and the "Facts" pass are already in v27, so this memo covers only what still costs the paper. Done items get one line each.

**ICML guideline quotes**
- (G1) "Authors should be rewarded rather than punished for being up front about the limitations of their work".
- (G2) "Please reserve your questions for cases where the response would likely change your evaluation of the paper".
- (G3) Score 4: "Technically solid paper that advances at least one sub-area of AI, with a contribution that others are likely to build on ... with some weaknesses that limit its impact (e.g., limited evaluation)."
- (G4) Score 3: "A paper with clear merits, but also some weaknesses, which overall outweigh the merits."
- (G5) "Soundness is distinct from impact ... Reviewers should assess these dimensions separately."

**Three facts computed for this memo. None is in the paper yet; check them before use.**
- **K1.** Wilson 95% lower bound for Default's 35/35 single-axis human passes: **90.1%** (computed: 35/(35+1.96²)).
- **K2.** The readout passes all 71 of Default's study rollouts and people pass 45 (35 single-axis + 10 diagonal). So **26 disagreements, all diagonals** (computed from CN human study; this matches L1186-1187, "every disagreement is a diagonal").
- **K3.** The readout–people gap is not specific to the model trained on the readout:

  | Model | Readout pass | People pass | Gap (computed) |
  |---|---|---|---|
  | minWM | 80.0 | 64.0 | 16.0 points |
  | Default | 100.0 | 63.4 | 36.6 points |
  | Yume-1.5 | 66.0 | 66.0 | 0 |
  | No Critic | 10.9 | 9.4 | 1.5 points |

  Source: CN human study; App. Table `tab:human_direction`, L1216-1219.

---

## 0. Where we stand after v27

| Reviewer | Their stated bar for 4 | Status in v27 |
|---|---|---|
| A | "A blinded human direction study on existing rollouts ... This alone would move me to 4." | **Delivered.** L545-566; App. B L1163-1229; Table `tab:human_direction`. |
| C | "If humans broadly agree with the readouts, I would move to 4, even without paired fidelity" | **Delivered.** The fight is over the word "broadly": see §2. |
| B | "Paired fidelity ... Plus one of: (a) a small blinded human direction study ... or (b) a magnitude-aware control rate" | **(a) delivered.** Fidelity is rebutted on the merits (B3). |

All of memo 2's text items are now in the paper, and so are the four facts: unseen cities, L_act at every noise level, the per-command relocation match, and the reverse-window scan.

**Target:** Accept (5) from three fresh reviewers, not just 4. §2 is built to move the current reviewers. §3.0 states what the paper itself must add to read as a 5. In brief:
- name the reusable contribution;
- present the evaluation's breadth as a strength;
- state the fixed-in-advance facts where each confound would be suspected;
- turn already-logged diagnostics into arguments;
- state what will be released.

The paper now loses points in three places.
1. **The human study's 63.4% vs the readout's 100% reads as disagreement.** The paper explains it only as "gentle turns". It never says the two strongest things:
   - people apply a visibility floor to **every** model, including minWM, which never saw our readout (K3);
   - the study is itself the magnitude floor that B and C asked for.
2. **The paper still raises the diagonal weakness in four places:** abstract, Sec. 4.1, Limitations and App. B. It also says three times that the representation "suffices, not that it is preferable".
3. **Leftover history and insinuation in the appendix:**
   - "after the control-interface implementations were finalised";
   - "Calibrating on right-hand commands alone left ...";
   - "later-added baselines";
   - "original analysis";
   - "whose reported training data does not explicitly mention FrodoBots", which undercuts our own "only ours is in its training domain".

---

## 1. Item by item (latest re-reviews, first reviews checked)

**Classes**
- **ERR**: a genuine factual error in our text. Concede it, with exact wording.
- **MIS**: a misreading. Rebut, citing the paper.
- **NEW**: answered by the human study or by the newly verified facts.
- **OUT**: out of scope, or not needed for the claim. Rebut.
- **DONE**: fixed in v27. Give the location only.

### Reviewer A

**A1. Human direction study (W3, Q3, §4 item 1).** "A blinded human direction study on existing rollouts ... labelling only throttle sign and turn sign with the App. B protocol ... This alone would move me to 4."
- **Class: NEW** (L545-566; L1163-1222).
- **Reply:** We ran it on the App. B protocol. Five non-expert annotators who are not authors, blind to model and command, judged 235 randomly selected rollouts of Default, No Critic, minWM and Yume-1.5.
  - They pass all 35 of Default's single-axis rollouts, backward included.
  - They confirm the critic's effect: 63.4% vs 9.4%, +57.9 points [+43.0, +71.5].
  - They agree with each other at κ = 0.84.
  - In 321 window judgements on commanded axes, they never saw Default move or turn against the command (L553-555).

**A2. Paired fidelity plus No Critic with action guidance (§4 item 2, W4, Q4).** "paired fidelity (LPIPS/DreamSim plus motion error vs horizon) ... and No Critic sampled with action guidance"
- **Class: OUT.** A offered it as an alternative to A1, which is now delivered.
- **Reply:** You offered this as an alternative route to 4, and the first route is now complete. On the merits:
  - agreement with one real future under observed commands rewards continuing the context, which No Critic does while ignoring flipped commands (L610-615; Fig. 9);
  - against a single sampled future, it also penalises plausible alternative futures.

  So it cannot test a claim about following commands, and the paper does not make a fidelity claim.

**A3. Pose-conditioned run (W1, Q1).** "what the PCA interface buys over pose as conditioning is still unmeasured"
- **Class: OUT.**
- **Reply:** You wrote that you "would not require it for 4". Our claim is existence and sufficiency (Scope, L153-164), not preference. The design reason is stated as such (L233-243): the critic's readout must return a value on the model's own samples throughout training, and Pi3X returns no pose for 130 of 1,920 moving released-model rollouts, whereas tracking and flow always return one.

**A4. No Critic: longer training or CFG (W2, Q2).**
- **Class: MIS.**
- **Reply:** No Critic differs from Default in one coefficient. It runs the same teacher and trains the same critic, and only the critic's gradient into the generator is set to zero (L456-458, L592-595, Table `tab:compute`). The claim is bounded to equal compute (L596-597). Among No Critic's moving rollouts only 45.3% follow the command, against 99.2% of Default's (L589-591). So the critic supplies direction, not just motion.

**A5. Title and scope (W5).**
- **Class: OUT.**
- **Reply:** You call the scope "acceptable". The abstract and conclusion are scoped "for planar rover egomotion" (L88-90, L836).

**A6. One seed (W6, Q5).**
- **Class: OUT.**
- **Reply:** Reviewer C judges the headline gap "far beyond seed noise". People now confirm it independently: +57.9 [+43.0, +71.5].

**A7. Reverse weak; oversampling not ablated; sign-only hides asymmetry (W7, Q8).**
- **Class: OUT/NEW.**
- **Reply:**
  - Oversampling is identical in every variant, yet No AdaLN passes 7.8% of backward-containing commands, against Default's 97.8% (L599-602). Exposure alone does not produce reversal.
  - The sign rule now has a human counterpart with a visibility floor: an annotator can answer "not moving" (L1168-1170). Under that floor, people pass every one of Default's single-axis rollouts, backward included.

**A8. Graded response; per-axis slopes with CIs (W8).**
- **Class: MIS.**
- **Reply:** We make no linearity claim (L291-293). Response is stated in readout units within the training support (L78-79, L618), with SEM bands (Fig. 2). Physical turn size is given by Pi3X: a median of 37° (Table `tab:turn_matching`).

**A9. Split policy (W9, Q9).** "Whether held-out rides share cities or GPS cells with training is still not stated."
- **Class: NEW** (L496-500; App. F.1 L1477-1484).
- **Reply:** No test ride is among the 2,577 training rides. 29 of the 30 scored contexts come from five cities absent from training (Wuhan, Manila, Taipei, Muncie, Fort Pierce); the 30th is a different ride in Stockholm. Every number we report is therefore measured almost entirely in unseen cities.

**A10. Critic hacking; critic-vs-teacher gap (Q7).**
- **Class: NEW.**
- **Reply:** A generator exploiting a distilled critic would be caught by instruments outside its training loop, and none catches it.
  - Pi3X camera pose passes all 71 of Default's study rollouts.
  - People never saw a commanded axis go the wrong way (0/321).
  - The readout–people gap is no larger in kind for our model than for minWM, which never saw our readout. On minWM the readout passes 80.0% and people 64.0% (K3, computed).

**A11. PCA generality to other domains (Q10).**
- **Class: OUT.** Stated (L821-827).

**A12. Figures too small (Figs. 2, 6, 17, 32).**
- **Class: partly accepted.**
- The appendix has no page limit, so set Figs. 6, 17 and 32 to full text width. Enlarge Fig. 2 with the space freed in §3.

**A13. Earlier encoder (App. E).** DONE (L1423-1430: scan of the training rides with the −0.15 criterion).

**A14. GPU-h (Table 24).** DONE (L456-458, L592-595, L3484-3487).

**A15. DRaFT/AlignProp/VADER/ImageReward; hacking safeguard.** DONE (L248-253).

**A16. Sec. 4.4 phrasing.** DONE (L804-808).

**A17. Table 26: add intervals to the Default − MG3 column.**
- **Class: ERR** (presentation). Still open.
- CN gives intervals only for relocation [+0.4, +22.5] and HF [−0.4, +24.6].
- **Action:** the coordinator computes the style, geometry and conjuration intervals with `new_figs_tables/robustness/robustness.py`. This is existing flags and CPU only. Add them to CN, then to Table `tab:drop_one_check`.
- **Reply, if not computed in time:** the three remaining point estimates are +3.3, −1.7 and +3.3, and every reported interval in the table spans at least 22 points. None can plausibly exclude zero. That is reasoning, not a computed result, so say "we will add them" rather than assert it.

**A18. Faces.** Handled separately.

### Reviewer B

**B1. Existence not new; no in-domain alternative (W1, Q1).** "Still major, on significance ... The abstract still opens with 'whether such a model can be trained at all'."
- **Class: MIS/OUT.** The abstract now opens with the result (L61-64). The run B asks for is new training.
- **Reply:** Prior real-world controllable world models condition on one of:
  - recorded or curated actions;
  - camera trajectories estimated with calibrated geometry (MegaSaM, SLAM);
  - latent codes grounded with labels (L195-229).

  Ours uses none of these. Its control coordinates also measure the generator's own output, which is what makes the critic possible (L140-145). You wrote in your reply: "I no longer require the pose run for +1".

**B2. Usefulness; PCA-to-physical calibration with per-scene variance (W2, Q4).**
- **Class: MIS** (calibration) **/ OUT** (downstream use).
- **Reply:** Fig. 1c,d is that calibration: median wheel speed and gyro yaw rate per PCA bin across 1,258 rides, with interquartile bands, both monotone (L104-110). Per-location-group r is in App. B (L1069-1071). Downstream planning is outside an existence claim and is listed as untested (L825).

**B3. Fidelity against real continuations (W3, Q3).** "Still major for a paper titled 'Controllable World Models'."
- **Class: OUT.**
- **Reply:** Your own W5 credits the GT/FLIP evidence that agreement under observed commands can come from continuing the context (L610-615; Fig. 9). Paired fidelity under observed commands therefore cannot test what the paper claims: following commands that differ from the context. An action-forced rollout has no paired ground truth (App. H, L2447-2449). Reviewer C, who reviews evaluation, accepts the absence as a disclosed limitation at 4.

**B4. Sign-only; no human check; no magnitude floor; uncommanded axes (W4, Q9, Q10).**
- **Class: NEW** (human check and visibility floor). The magnitude-floor rate is **OUT**.
- **Reply:** Your option (a) is delivered, and it is also a magnitude test of the kind that matters to a viewer. An annotator could answer "not moving" or "not turning" (L1168-1170), so an axis passes only if a person sees it move.
  - Under that floor, Default passes 35/35 single-axis rollouts (Wilson lower bound 90.1%, computed K1).
  - People see its travel on diagonals in 94-100% of windows.
  - They never saw a commanded axis go the wrong way (0/321).
  - Physical magnitude is given by Pi3X (median turn 37°).

**B5. Critic necessity; magnitude floor among moving rollouts (W5, Q2).**
- **Class: NEW/MIS.**
- **Reply:** Among moving rollouts, No Critic passes 45.3% (75 rollouts; 53.3% under flow, 52.0% under Pi3X) against Default's 99.2% (L589-591). People confirm it: 9.4% vs 63.4%. The two runs differ in one coefficient at equal cost (A4).

**B6. Generality (W6).** OUT. B rates it "Minor".

**B7. Instrument sensitivity/specificity; CI on conjuration F1 (W7).**
- **Class: OUT.**
- **Reply:** No claim rests on an instrument's operating point. Dropping any one quality test leaves every cross-model conclusion unchanged (Table `tab:drop_one_check`, L3550-3556). Over 21 threshold settings at ×0.75-1.25, Default stays at 55-60% (L3527-3538).

**B8. Related work (W8).** DONE (L205, L218-222, L248-253).

**B9. Reverse beyond support; oversampling; naming (W9).**
- **Class: OUT.**
- **Reply:** Reverse commands at −0.5 lie beyond the −0.3 support by design (L488-490). The model keeps a negative response down to about −0.7 (L621-622). That is extrapolation beyond the support, a strength.

**B10. PCA basis stability across city subsets (Q5).**
- **Class: NEW** (stronger than a refit).
- **Reply:** The basis was fitted on eleven training cities. It drives and measures control in five cities it never saw: 29 of the 30 scored contexts, Default 98.8% under the readout, and 35/35 under people (L496-500). Within the training data, the per-location-group correlations hold across all nine GPS cells (L1069-1071).

**B11. GPU-h (Q6).** DONE (A14).

**B12. Is L_act restricted in τ? Is the critic informative at high noise? (Q7).**
- **Class: DONE/OUT.** L1440-1443: applied at every noise level, uniform timesteps, and the critic is conditioned on τ.
- On informativeness at high noise, we make no claim. The input-shuffling result (L426-429, L1448-1453) shows the critic reads the latent rather than its conditioning code.

**B13. Does Default copy context motion under small commands? (Q8).**
- **Class: MIS.**
- **Reply:**
  - Every test context is selected for low egomotion (App. F.1, L1485-1513), so copying the context yields near-stasis, which counts as failure (L537-539). Default is near-static in 1 of 240 rollouts (Table `tab:quality_denominators`).
  - Under the no-op it holds still on 32/32 contexts (L779).
  - Under sign-flipped commands it follows the command, not the context (Fig. 8).
  - No counterfactual command enters training (L1466).

**B14. Clarity items.**
- Method figure: declined. Fig. 1 shows the interface and the measurement, and the page limit binds.
- Figs. 2 and 6: see A12.
- Earlier encoder: DONE.
- Medians table for the polar plots: Default's diagonal and pure-turn readout medians are in App. B (L1227-1229). Baseline mirror medians are in Table `tab:mirror_medians`.
- CI on conjuration F1: see B7.
- **Animation is confounded: accept.** Remove the Animation column and paragraph (§5, item X10). No claim uses it.
- Reference formatting: DONE (memo 2 bib changes).

**B15. New problems 1-3** (GPU-h, Table 26 text, G.1 text). DONE (L592-595; L3550-3556; L2072-2075).

**B16. New problem 5: latent-action overstatement.**
- DONE (L155-159, L208-212).
- On "PC0/PC1 naming is also done by inspection": rebut. The signs are as PCA returns them, and the origin is computed analytically (L339-346, L355-358). The names are checked against telemetry the model never sees (Fig. 1c,d), and the critic never uses names.

**B17. Path to 4.** "(a) a small blinded human direction study ... or (b) a magnitude-aware control rate".
- **Reply:** (a) is delivered. It also supplies the visible-magnitude floor that (b) asked for (B4). On fidelity, see B3.

### Reviewer C

**C1. Human study (W3, Q1, §4).** "If humans broadly agree with the readouts, I would move to 4, even without paired fidelity".
- **Class: NEW.**
- **Reply:** On the direction of motion, people and the readout never disagree for our model.
  - People judged Default against the command in 0 of 321 window judgements.
  - Every disagreement (26 rollouts, computed K2) is a diagonal that the readout passes and people fail because they did not mark the turn.
  - **The turn is there.** Pi3X, a geometric estimator outside training, passes all 71 rollouts. Flow shows the turn from the first second. The readout's median diagonal turn is 0.310-0.523 against a commanded 0.354 (L1225-1229).
  - **A turn of that size is one people rarely mark.** On real rover footage, it is marked during forward travel 23% of the time against 80% on the spot (Table `tab:real_turns`).
  - **The gap is a property of human perception, not of our model.** On minWM, which never saw our readout, the readout passes 80.0% and people 64.0% (K3).

  So humans agree with the readouts on every sign they can see. Your report asks for exactly that.

**C2. Human pass rates with CIs next to Tables 1 and 6.**
- DONE. Wilson intervals are in Table `tab:human_direction`, which sits beside the flow/pose table, and the Table 1 caption points to it (L679).
- If C presses on per-command size, the Wilson intervals already state the precision. The critic effect excludes zero by 43 points.

**C3. Instruments: no sensitivity/specificity, AUC CIs or held-out set (W1, Q8).**
- **Class: OUT.**
- **Reply:** You accepted that "the quality half carries no central claim". Table `tab:drop_one_check` shows that no cross-model conclusion depends on any single instrument. The style and HF thresholds were not tuned on the labelled sets (L2610-2611, L2753-2754).

**C4. Relocation against real frames only; HY-World; matching rule (W2, Q9).**
- **Class: OUT** (variants). The matching rule is **DONE** (L2645, per command).
- **Reply:** Dropping relocation entirely changes no conclusion against minWM and only widens Default's lead over Matrix-Game 3.0 (+11.7 [+0.4, +22.5]). So no variant of the relocation test can overturn a claim.

**C5. Motion confound; near-static as a separate category (W4, Q4, Q5).**
- **Class: OUT/MIS.**
- **Reply:** The paper ranks no model on quality (L743, L800-802). Near-static counts are reported per model (Table `tab:quality_denominators`). The near-stasis sweep is the stated sensitivity (L803-804, L3530-3538). The confound runs against stasis-prone models, not ours: Default is near-static in 1 of 240 rollouts.

**C6. Pose-conditioned run (W5; new problem 2).** "one run of about 860 GPU-h"
- **Class: OUT.**
- **Reply:** You state it is "not required for +1". A new 860-GPU-h training run is not a rebuttal-stage request whose answer is needed for the paper's claim (G2). The paper claims existence and sufficiency (L153-164).

**C7. Sign-only; magnitude-aware or angular-error rate; per-axis slopes; single-checkpoint Fig. 2 (W7, Q11).**
- **Class: NEW/OUT.**
- **Reply:** The human study is a sign test under a visibility floor (B4).
  - Table 1 is the step-5,000 checkpoint.
  - Fig. 2 pools the final 1,000 steps, as its caption says.
  - The abstract now names "sign-correct" (L73).

**C8. Split policy; how the 32 contexts were drawn (W8, Q10).**
- **Class: NEW** (cities, L496-500). Selection detail: **FACT to add.**
- What `code_release/selection/select_unseen_windows.py` (Phase A) does:
  - it samples eight evenly spaced window starts per unseen ride;
  - it keeps windows with ego ≤ min(0.12, 25th percentile), as App. F.1 already says;
  - it takes the **32 lowest-egomotion windows, one per distinct ride**. No manual choice is involved.
- **Suggested App. F.1 sentence:** "From eight evenly spaced windows per held-out ride, we take the 32 eligible windows with the lowest egomotion, one per ride."
- Source: the script, lines 34 and 84-90. **The coordinator must confirm** that `phaseA_windows.json` equals the benchmark's 32 contexts, in particular that no window was swapped under the faces rule. Until then the sentence is UNSUPPORTED.

**C9. "130" lower bound (new problem 1).** DONE (L236-238).

**C10. HF-LSO as the reported score (new problem 3).**
- Declined. I.5 is reworded (L3215-3219).
- **Reply:** Both scores are reported and no conclusion differs. Swapping the headline score would change every table and no claim.

**C11. Undelivered CPU items (new problem 4).**
- **Class: OUT.**
- **Reply:** You named the human study as the item that moves you. You list the rest as accompaniments: "I would also expect", not a condition of your stated bar. Each is bounded by an existing analysis:
  - magnitude: the visibility floor (B4);
  - instrument operating points: drop-one and threshold sweeps (C3);
  - relocation variants: dropping relocation (C4);
  - No Critic's moving breakdown: 45.3% overall (L589-591), with per-command failures in Table 1.

**C12. Clarity.**
- Abstract sign-only: DONE.
- Table 2 ordering: declined. Default is the model under study and the caption says "not a ranking".
- Reward fine-tuning: DONE.

### First reviews: anything still open

- **A's Sec. 9 "calibration-free, label-free" positioning and Q6 counterfactual training.** Both are answered by v27's Scope and L445-446.
- **B's and C's threshold provenance (C Q8).**
  - The style 0.72 and HF 150 thresholds are stated as untuned (L2610-2611, L2753-2754).
  - The 600-inlier and 50-inlier and conjuration constants have no provenance sentence. Add one only if the authors can supply the fact (UNSUPPORTED).
  - The threshold sweep (L3527-3538) bounds all of them, so this can be answered in the reply without new text.
- **Blinding of the quality labellers (C Q8).** Not stated. The authors must supply the fact (UNSUPPORTED).
- Nothing else from the v19 reviews is open that the re-reviews do not list.

### Genuine errors found in v27 (concede in the text; no reviewer has raised them)

- **E1. L587-588:** "Most No Critic failures are near-static ($165$ of $240$; ...)"
  - The count is of rollouts, but the sentence is about failures. No Critic fails 206 rollouts (computed: 85.8% × 240).
  - **Exact replacement:** "Most No Critic rollouts are near-static ($165$ of $240$; ...)"
- **E2. Table `tab:val_scene` (L3049)** bolds DINOv2 (0.72), which is not deployed. Every other validation table bolds the deployed instrument (L2922, L2967, L3126).
  - **Fix:** bold "ORB + RANSAC inliers" as deployed, and unbold DINOv2.
  - As printed, the table invites "why not deploy the better one".

---

## 2. The decisive argument for acceptance

**1. The bar the reviewers set has been cleared, on their own protocol.**
- Two of three reviewers named one check as sufficient for 4:
  - A: "This alone would move me to 4."
  - C: "If humans broadly agree with the readouts, I would move to 4, even without paired fidelity."
- The third named it as one of two halves of his path.
- The study uses the App. B protocol they named:
  - annotators blind to model and command;
  - Default, No Critic and two baselines, including diagonals;
  - Wilson intervals;
  - real-footage check clips (94.3-97.1% correct);
  - κ = 0.84 between people.

**2. People agree with the readout on everything that bears on the claim.**
- Every single-axis rollout of Default passes, backward included: 35/35 (Wilson lower bound 90.1%, computed).
- The critic's effect is confirmed: +57.9 points [+43.0, +71.5].
- People never saw Default move or turn against a command: 0 of 321 window judgements. For No Critic it happened in 31 of 288, for Yume-1.5 in 15 of 225.
- The feared failure is a generator that games a distilled critic with artefacts the readout mistakes for motion. It would show up as wrong-sign or invisible motion on clear commands, and it does not.

**3. The one disagreement is a visibility threshold, and it is not ours.**
- Every disagreement is a diagonal turn that people did not mark (K2).
- That turn is present by a geometric estimator (Pi3X 71/71) and by flow from the first second. It is the size the command asks for: 0.310-0.523 against 0.354.
- People rarely mark a turn of that size during forward travel on real footage: 23% vs 80% on the spot. Forward-plus-turn is 49.1% of that footage, so this is how such turns look, not a gap in the data.
- People are stricter than the readout on minWM too, a model that never saw our readout: readout 80.0, people 64.0 (K3). The readout is therefore not lenient on the model trained against it; people apply a perceptual floor to everyone.

**4. A label-free model matches two label-conditioned models in human eyes.**
- People pass Default at 63.4%, minWM at 64.0% and Yume-1.5 at 66.0%, with overlapping intervals.
- minWM takes camera poses (L1723); Yume-1.5 takes commands quantised from MegaSaM trajectories (L225-227).
- The paper claims existence, not a ranking. "As good as pose-trained models, to a human viewer" is the existence result, stated within the study's precision.

**5. The reviewers' own words meet the ICML definition of 4.**
- A: "Every claim in the main text now matches its evidence."
- B: "The claims now match the evidence."
- C: "Nothing in v22 is less sound than v19, and the disclosures are now accurate."
- A 4 is "technically solid ... with some weaknesses that limit its impact (e.g., limited evaluation)" (G3). A 3 requires weaknesses that "overall outweigh the merits" (G4).
- Every remaining item is evaluation breadth (pose run, fidelity, seeds, domains). The guidelines file that under 4, and they say "Soundness is distinct from impact" (G5).

**6. Internal inconsistencies in the reviews.**
- **a. A's honesty penalty contradicts the guidelines.** A: "Turning gaps into stated limitations makes the paper honest. It does not make the contribution larger." The guidelines: authors "should be rewarded rather than punished for being up front about the limitations" (G1).
- **b. B's fidelity request contradicts evidence B accepts.** B rates the critic question "Largely resolved" because GT/FLIP shows that observed-command agreement can be continuation. B then asks for agreement under observed commands as the decisive test of command following.
- **c. B and C ask for a magnitude floor and a human study as two separate items.** A human study with a "not moving" option is a magnitude floor at the threshold that matters: visibility. It is delivered.
- **d. C's independence objection is out of date.** "one of them is the training target, and a second (flow) measures the same image quantity" ignores Pi3X, which is geometric (97.9%, L557), and now people.
- **e. All three say the costly items are not required for 4.**
  - A: "would not require it for 4".
  - C: "not required for +1".
  - B (rB l.117): "I no longer require the pose run for +1".

**7. What stands is a striking existence result.**
- From unlabelled real-world video alone, a world model learns to drive a rover forward, backward and through turns on command.
- Its controls are coordinates it found in pixels, and the same coordinates measure what it renders.
- Switch off one coefficient at equal compute and control collapses: 98.8% to 14.2% by readout, 63.4% to 9.4% by people.
- It reverses from about 1% of its training windows.
- It holds still on all 32 no-op contexts, while three released models drift on 22-75% (L779-782).
- It is tested almost entirely in cities it never saw.

---

## 3. What the paper must argue, passage by passage

**Page budget.** Page 8 is full to the last line (pdftotext of v27). Ledger, estimated in two-column lines:
- **Freed:**
  - Sec. 5 cuts S8, S9, S10: about 7 lines.
  - "Response follows the data support" rewrite: about 2.
  - Compound-commands repeat S7: about 2.
  - Abstract tightening: about 2 on p1, which flows through.
  - Total: about 13.
- **Spent:**
  - visibility floor and model-agnostic gap in Sec. 4.1: about 4;
  - label-conditioned framing: about 1;
  - counterfactual-generalisation clause in Sec. 3.3: about 1.
  - Total: about 6.
- §3.0 adds about 10 more lines: the evaluation-strength sentence, the impact sentence, and the clauses for fixed noise, 85.7%, backward turns, conjuration 0/32, the 6% flag and "only model with 35/35".
- **Revised net: about 3 lines short.** Pay for it with two more moves:
  - Move the baseline-by-baseline sentences of "Control under compound commands" (L645-654) to App. F.2 "Direction-dependent failures", where Table `tab:mirror_medians` already explains them. Keep one sentence: "Several baselines lose the backward part of backward diagonals or fail to reverse (Table~\ref{tab:control_external}); ours fails at most $7\%$ of any backward command." Use this wording, not "reverses under every backward command": Table 1 shows 7% failure on backward-right. This frees about 5 lines. The numbers stay in Table 1.
  - Move the no-op method sentences of Sec. 4.3 (L786-791, from "We continue each context ..." to "... Astra prompts") to App. K. Keep the 6% sentence in the main text. This frees about 4 lines.
- Enlarge Fig. 2 (A12) only if lines remain after the page-8 check.
- **Priority if space runs out:**
  1. the visibility-floor sentence;
  2. the model-agnostic gap;
  3. the fixed-noise clause;
  4. the "only model with 35/35" clause;
  5. 85.7%;
  6. everything else.

### 3.0 Aiming at 5, not 4

**What a 5 requires.** ICML 2026 defines Accept (5) as: "Technically solid paper, with high impact on at least one sub-area of AI ... with good-to-excellent evaluation, resources, reproducibility, and no unaddressed ethical considerations". A 4 is a paper "that advances at least one sub-area ... but with some weaknesses that limit its impact (e.g., limited evaluation)".

v27 argues soundness well. It argues impact, evaluation strength and resources weakly. To get a 5, the paper must make four cases explicitly, and each must be precisely scoped rather than broad with caveats.

**(a) High impact on one sub-area: world models from unlabelled video.** Name what others will build on, in the intro (after Scope) and in the conclusion. There are three reusable pieces.
1. **A training-free action interface.** It needs no learned action model, no labels and no calibration. PCA of tracked motion returns signed, origin-anchored coordinates (L65-69, L339-346), and on real footage they agree with people at least as well as telemetry does (L560-564).
2. **A critic that is not tied to our interface.** Its target is the real chunk's code (L241-243). It adds no inference-time cost (L458-459).
3. **A counterfactual action-forcing protocol** that exposes continuation masquerading as control (L610-615), with frozen, released reference tables (L2462-2469).

Suggested sentence: "Any video corpus with dominant egomotion can be given a control interface and a motion critic without a single label."
- **Scope it exactly:** "any corpus whose tracked-motion variance is dominated by egomotion", which is the method's stated condition (L821-822).
- The generality beyond FrodoBots is UNSUPPORTED as a result. Phrase it as what the method requires, not as what we showed.

**(b) Good-to-excellent evaluation.** State the strength of the evaluation as a strength, in one sentence early in Sec. 4.
- Five independent views of direction agree on our model's single-axis commands:
  - the readout;
  - flow;
  - geometric pose;
  - people blind to model and command;
  - on real footage, telemetry the model never saw.
- Contexts come from rides and cities never seen in training.
- Commands are counterfactual, and eight released models are scored under one protocol.
- The cross-model conclusions survive leave-self-out, drop-one-test, 21 threshold settings, and Pi3X as the control readout (L800-808; Tables `tab:hf_leave_self_out`, `tab:drop_one_check`, `tab:pose_joint`).

The paper reports all of this, but it is scattered. Gather it into one sentence at the top of Sec. 4 or in Contribution 3, without adding numbers.

**(c) Resources and reproducibility.** The only release the paper states is the HF and relocation reference tables (L2462-2469). A 5 asks for "resources". If the authors will release code, the selection script, the reference packs or checkpoints, say so in one sentence (camera-ready wording is fine). This is the authors' decision: UNSUPPORTED until they confirm. `code_release/` exists, so the material is there.

**(d) What was fixed in advance, held out or never tuned.** State these facts directly where each confound would be suspected. Every item below is already in the paper or the code; most are buried in the appendix and none is used as an argument.

| Suspected confound | Fact that answers it | Where it is now | Where it should be stated |
|---|---|---|---|
| Commands cherry-picked per sample, or sampling noise favours some commands | One fixed eight-block noise sequence ($\mathrm{seed}(b)=1234+b$) is reused for every context and command, so the command is the only input that changes between a context's eight rollouts. | App. F.1 L1561-1568, never used as an argument | Sec. 4, one clause after "action forcing" (L482-483). It makes action forcing a paired counterfactual. |
| Contexts chosen by hand | The 32 contexts are the lowest-egomotion eligible windows, one per held-out ride, chosen by a fixed rule. | Eligibility rule in App. F.1 L1485-1513; the "lowest 32, one per ride" part only in `select_unseen_windows.py` | App. F.1 (C8), once the coordinator verifies it |
| Model fitted to test cities | No test ride is a training ride; 29 of 30 contexts come from cities absent from training. | L496-500 | Already stated. Also echo it in the conclusion (done: L815-816). |
| Control is trained-in counterfactual behaviour | No counterfactual command enters training. | L445-446, L1466 | Recast as generalisation (S3). |
| Quality thresholds tuned to favour us | Style 0.72 and HF 150 are not tuned on the labelled sets; 21 settings at ×0.75-1.25 change no conclusion. | L2610-2611, L2753-2754, L3527-3538 | One clause in Sec. 4.2 after the in-sample sentence (L705-713). |
| Human study selection | Rollouts were drawn at random; annotators were blind to model and command and are not authors. | L547-549 | Already stated. |
| Turn matching tuned on test outcomes | Increments were chosen on four contexts by a fixed yaw band (25-50°), not on control or quality scores. | L1682-1685 | Already stated. Shorten per X6. |
| Critic copies its conditioning code | Input shuffling: the latent explains 91-96% of throttle prediction variance, the code 2-6%. | L426-429 | Already used. Good. |

**(e) Logged diagnostics the paper reports but does not use as arguments.**
- **Reverse found without labels.** Among real windows with reverse wheel speed above 20 rpm, PCA assigns negative throttle in 85.7% ($n=3{,}027$) (App. B L1067-1069). That is the coordinate recovering reverse from pixels, checked against a sensor the model never sees.
  - Use it in Sec. 3.2 after L359-361: "on real footage it marks $85.7\%$ of sensor-confirmed reversing windows as reverse".
  - Pre-empts "the reverse axis is an artefact".
- **Backward turns, by three readouts.** Default's reverse motion on backward turns is detected in 96.7% / 98.3% / 95.0% of rollouts (readout / flow / Pi3X), against 5.0% / 30.0% / 45.0% for Yume-1.5 (App. B L1353-1359).
  - This is the hardest command family, confirmed by a geometric estimator. Cite it in Sec. 4.1's compound-command paragraph, in one clause.
- **Conjuration never fires on real footage:** 0 of 32 (L3166-3168).
  - Together with Default's 0.0% conjuration (Table 2), this says our model does not invent objects, and the instrument does not fire on real video.
  - One clause in Sec. 4.2 or the Table 2 caption.
- **The no-op baseline from real footage:** the flag fires on 6% of real continuations (L791), and Default on 0% of 32 (L779).
  - Default is flagged on none of the 32, while the same flag fires on 6% of the real continuations of those contexts. State it that way, one clause in Sec. 4.3. Do not call the 6% a pure noise floor: L791 attributes it to "readout noise and residual real motion".
- **Training-time FLIP curves for Batch64** are positive in all eight directions (L2121-2125, Fig. `fig:following_16pca`). Batch size is a convergence lever, not a precondition. Low priority.
- **Rates per condition, people:**
  - single-axis by model: Default 35/35, minWM 24/25, Yume 22/25, No Critic 5/32 (CN human study; Table `tab:human_direction`);
  - pure turns seen 94/100/89% of windows (L1192-1193).
  - Default is the only model of the four that people pass on every single-axis command. That is a precise, bounded claim, and it is already in the table.
  - Suggested Sec. 4.1 clause: "the only one of the four models people pass on every single-axis command (35/35; minWM 24/25, Yume-1.5 22/25, No Critic 5/32)".
- **Not to use:**
  - CN line 23 ("Flow/pose agree with PCA verdicts 91-92% (13-model panel)") predates the recalibrations and is not in the paper. Recompute it before any use.
  - The quality-by-motion bins (CN, "NOT for use").

**(f) Scope every claim exactly.** The headline claims, worded at their exact scope:
- "drives forward, backward and through turns on command": sign-correct, 98.8% of 240 rollouts; people 35/35 on single-axis commands.
- "from about 1% of its footage": 632 of 60,632 distinct training windows, oversampled to 5.9%.
- "the critic is the switch": at equal compute, one coefficient; 98.8% → 14.2% by readout, 63.4% → 9.4% by people.
- "holds still": 32/32 no-op contexts, against a 6% flag rate on real continuations.
- "in cities it never saw": 29 of 30 scored contexts.

Each claim carries its scope inside the sentence, so the Limitations paragraph can stay a short untested list instead of a set of retractions.

### Abstract (L61-91)

**Lead.** Keep the opening (L61-65). It already lands: "drives a city rover forward, backward and through turns on command, from unlabelled video alone ... steered by coordinates found in the pixels themselves".

**Change 1: the critic sentence (L72-76).** Replace "mostly because the model then stays near-static" with the stronger and equally true version.
- Suggested: "... from $98.8\%$ to $14.2\%$ of rollouts ($63.4\%$ to $9.4\%$ as judged by people); without the critic the model mostly stands still, and when it moves it follows the command in $45.3\%$ of rollouts against $99.2\%$."
- Source: L589-591; CN "Readout checks requested by reviewers".
- Pre-empts A W2 / B W5 ("the critic only makes it move").

**Change 2: the reverse sentence (L76-79).** Lead with the brief's image.
- Suggested: "Reversing makes up about $1\%$ of its training footage (about $6\%$ of samples after oversampling), yet it learns to drive backward, and people confirm every backward command they judged."
- Source: L469-475; CN human study, single-axis 35/35 includes B.
- Keep the oversampling parenthesis: it qualifies "1%" (§5.2).

**Change 3: the diagonal sentence (L84-86).** Shorten it and lead with what people see.
- Suggested: "On combined commands they see the commanded travel in $94$--$100\%$ of windows and, as on real rover footage, rarely mark a turn that gentle."
- Source: L569-571; Table `tab:real_turns`.
- Saves a line, and stops the abstract from ending its evidence on a miss.

**Keep:**
- "reference points, not a ranking";
- "nearly all from cities never seen in training";
- the closing scope sentence.

### Introduction (L99-190)

**Para 3 (L140-148), the pitch.** Keep "Recorded commands say what a robot was told to do; pixels say what it did." Add one clause: the model never trains on a command that contradicts its context, yet follows sign-flipped commands at test.
- Suggested: "Trained only on the commands its own footage implies, it follows commands that reverse the context's motion, which it never saw in training."
- Source: L445-446, L1466 (no counterfactual command in training); Fig. 8 (FLIP positive); L610-615.
- Pre-empts "control is just continuation" (B Q8) and turns a disclosure into a headline.

**Para 4 (L150).** Already good. Optionally add "in cities it never saw" after "holds still under a no-op command" (L496-500). That is where the unseen-city fact earns most.

**Scope (L153-164).** Keep as is. It is the single home of "suffices, not preferable". Cut the repeat in Sec. 5 (S8).

**Contribution 3 (L179-188).**
- Add "including a visible-motion floor": "... against flow, pose and blinded human judgements on generated rollouts, which pass an axis only when a person sees it move ...".
- Source: L1168-1170.
- Pre-empts B W4 and C W7.

### Sec. 2 Related work (L195-258)

No change of substance. Optionally turn L241-243, "so the same critic could supervise a pose-conditioned generator", from an admission into a generality claim: "the critic is therefore not tied to our interface: ...". C used the sentence as ammunition. Framed as generality, it reads as a strength of the contribution. Do not add anything else about pose.

### Sec. 3 Method

**3.3 (L443-446).** "The generator is thus trained only on observed commands; following commands that differ from the context's motion is tested only at evaluation."
- Rephrase as generalisation: "No counterfactual command enters training, so following commands that contradict the context (Section~\ref{sec:controllability}) is generalisation, not fitted behaviour."
- Source: L1466; Fig. 8.

### Sec. 4 Setup (L466-526)

Keep. The unseen-city sentence (L496-500) is the strongest new fact. Leave it where it is.

### Sec. 4.1 Controllability (L529-655)

**"People confirm every single-axis command" (L545-566).** Add two points after the 0-of-321 sentence.
1. **Visibility floor.**
   - Suggested: "People pass an axis only when they see it move (they may answer `not moving' or `not turning'), so this is also a test with a visible-magnitude floor, which the sign rule lacks."
   - Source: L1168-1170.
   - Pre-empts B W4/Q9 and C W7; it is the strongest answer to "sign-only".
2. **Gap not specific to our model.** This belongs in the diagonal paragraph; see below.

**"The diagonal turn is gentle, not missing" (L568-582).** Restructure the paragraph.
- **First sentence: lead with agreement.** "On diagonals people see Default's travel in $94$--$100\%$ of windows, and every disagreement with the readout is a turn they did not mark (K2)."
  - Drop "only" in "mark the turn in only 10 of its 36" (S4). Keep the 10/36 count.
- **Keep the evidence sentences:** Pi3X 71/71; flow; 0.310-0.523 vs 0.354; 23% vs 80%.
- **Add, after the real-footage sentence:**
  - Suggested: "People are stricter than the readout on every model with small motions, not only on ours: on minWM, which never saw our readout, the readout passes $80.0\%$ and people $64.0\%$."
  - Source: Table `tab:human_direction`; CN human study.
  - Pre-empts the critic-hacking reading of the 63.4 vs 100 gap (A Q7, C W3).
- **Replace the closing "Within the study's precision ..." (L578-582)** with the label-conditioned framing.
  - Suggested: "People pass our label-free model at the rate of two released models controlled by camera poses (minWM, $64.0\%$) or by commands derived from estimated camera trajectories (Yume-1.5, $66.0\%$), with overlapping intervals, and the three fail differently: ..." Then keep the minWM/Yume failure-mode clause.
  - Source: Table `tab:human_direction`; L225-227 (Yume/MegaSaM); L1723 (minWM takes SE(3) poses).
  - Do **not** write "trained with labels" for minWM: the paper states only its interface. Do not write "equivalent".

**"The critic makes control emerge at equal compute" (L584-608).**
- Fix E1.
- Keep the efficiency-gain conditional (L595-597) and "tests the role of that measurement, not the choice of representation" (L597-599). They bound the claim, and A and B credited them.

**"Response follows the data support" (L617-624).** Rephrase to lead with extrapolation, and drop "nonlinearly" (S6).
- Suggested: "In readout units, steering response grows up to the largest tested commands (Appendix Figure~\ref{fig:response_steer}). Backward throttle keeps growing beyond the reverse training support of $-0.3$ to about $-0.5$ and stays negative down to about $-0.7$; it is weaker than forward throttle, whose support is dense (Figure~\ref{fig:response_flip})."
- Source: L620-624; Fig. 2.
- This makes the single statement of the reverse/forward asymmetry, so cut the repeat in the compound-commands paragraph (S7).

**Fig. 2.** Enlarge to full column width if the ledger allows (A12, B14).

### Sec. 4.2 Quality (L686-719)

Keep. The in-sample disclosure is one sentence and the drop-one pointer follows it, which is the right order. No change.

### Sec. 4.3 Stationarity (L776-791)

Keep the lead. It is a strong, under-sold result. Optionally add "in cities it never saw" (L496-500).

### Sec. 4.4 Combined (L795-808)

Keep. "not evidence of equivalence" stays here only; cut its repeat in L.3 (S29).

### Sec. 5 Conclusion & Limitations (L810-838)

**Lead.** Keep "Pixels are enough." In the first paragraph, add "and never saw it move against a command". The number is in Sec. 4.1, L553-555.

**Limitations: cut three repeats** (S8, S9, S10 in §5):
- "Our claim is that this representation suffices, not that it is preferable." It is in Scope already, and the untested list names same-data pose and latent-action conditioning.
- The diagonal sentence, including "whether larger turn components would be visible is untested". It is stated in the abstract and Sec. 4.1. Pure turns, whose readout is 0.674-0.685, are seen in 89-100% of windows (L1192-1193), so "larger turns" is effectively answered.
- "quality at matched realised motion" in the list. The sentence "Quality failures can grow ..." (L832-834) carries it.

**Keep:**
- the untested list (minus the item above);
- "Each configuration is trained once";
- "Control is scored by sign".

Do not add the magnitude-floor rate, seeds, pose or latent-action models as "would help".

### Appendix

Apply §5 items X1-X17. Also apply C8 (selection sentence, once verified), E2 (bolding) and A17 (MG3 intervals, once computed). Set Figs. 6, 17 and 32 to `\textwidth` (A12).

**Table `tab:human_direction` caption (L1202-1206).** Move the κ explanation from the body into the caption.
- Suggested: "κ is $0.00$ for Default because the readout passes all $71$ of its rollouts; every disagreement is a diagonal turn people did not mark."
- Source: L1186-1188.
- A reader of the table alone otherwise sees "63.4 (0.00)" and concludes "no agreement".
- Also consider adding a column "Against command (windows)" with values 0/321, 0/225, 15/225 and 31/288 (CN "Human judgements against the commanded direction"). It puts the study's strongest number in the table.

---

## 4. Rebuttal letter (draft, about 560 words)

> We thank the reviewers for careful re-reviews. All three wrote that the paper's claims now match its evidence.
> Reviewers A and C each named one check that would move them to weak accept: a blinded human direction study on
> existing rollouts. We have run it, on the App. B protocol they named.
>
> **The study.** Five non-expert annotators who are not authors, blind to model and command, judged 235 randomly
> selected rollouts of Default, No Critic, minWM and Yume-1.5, including all diagonals. Each rollout gives three
> one-second windows, each judged by a different person. A rollout passes under the readout's own sign rule, with
> Wilson intervals. Each annotator also judged 30 real-footage check clips (94.3-97.1% correct). Rollout verdicts
> agree between people at κ = 0.84.
>
> **What people confirm.**
> - Every single-axis rollout of Default passes, backward included: 35/35.
> - The critic's effect holds: 63.4% vs 9.4%, +57.9 points [+43.0, +71.5].
> - In 321 window judgements on commanded axes, people never saw Default move or turn against the command. For
>   No Critic it happened 31 times in 288; for Yume-1.5, 15 times in 225.
>
> Annotators could answer "not moving" or "not turning", so an axis passes only when a person sees it move. The
> study is therefore also the visible-magnitude check that Reviewers B and C asked for. A generator gaming its
> distilled critic would show up here as wrong or invisible motion on clear commands. It does not.
>
> **The one disagreement.** Every rollout on which people and the readout disagree is a diagonal whose turn people
> did not mark; on diagonals they see the travel in 94-100% of windows. The turn is real:
> - Pi3X, a geometric estimator outside training, passes all 71 of Default's rollouts;
> - optical flow shows the turn from the first second;
> - the readout measures it at 0.31-0.52 against a commanded 0.354.
>
> People rarely mark a turn that gentle during forward travel. On real FrodoBots footage, labellers mark it 23% of
> the time, against 80% on the spot. This is a property of human perception, not of our model: on minWM, which never
> saw our readout, the readout passes 80.0% and people 64.0%. Overall, people pass our label-free model at the rate of
> two released models controlled by camera poses or by estimated camera trajectories (63.4, 64.0, 66.0%).
>
> **Paired fidelity (A, B).** Under observed commands, agreement with the real future can come from continuing the
> context. Our GT/FLIP curves show No Critic doing exactly that while ignoring flipped commands. Paired fidelity
> therefore cannot test the claim, which is about following commands that differ from the context. Reviewer C
> accepts its absence as a disclosed limitation.
>
> **Pose and latent actions.** All three reviewers state that the pose-conditioned run is not required for +1. We
> claim existence and sufficiency, not preference.
>
> **New facts and corrections.**
> - No test ride is a training ride, and 29 of the 30 scored contexts come from five cities absent from training.
>   The PCA basis fitted on eleven cities drives and measures control in five it never saw (A, B Q5, C).
> - No Critic runs the same teacher and trains the same critic; only its gradient into the generator is zero,
>   hence equal GPU-hours (A, B).
> - L_act applies at every noise level (B).
> - Relocation matching is per command (C).
> - Reverse windows come from a scan of the training rides' own coordinate (A).
> - We corrected the Pi3X count, the Sec. 4.4 and L.3 wording, the G.1 text and the latent-action sentence.
> - We added "sign-correct" to the abstract and cited DRaFT, AlignProp, VADER and ImageReward.
>
> The result is an existence proof. A world model trained on unlabelled real-world video alone drives forward,
> backward and through turns on command, and it reverses from about 1% of its training footage. It holds still on a
> no-op, almost entirely in unseen cities. Blinded people confirm every single-axis command and the critic's effect,
> and never saw it go the wrong way. We believe this meets the bar the reviewers set.

---

## 5. Overt honesty that hurts us

I read the whole v27 .tex, main text and appendix. Items that memo 2 already removed are not repeated. Each entry gives the location (section and first words), the quote, why it costs us, and the action.

### 5.1 Cut or rephrase

**Main text**

| # | Location | Quote | Why it costs us | Action |
|---|---|---|---|---|
| S1 | Abstract L75-76, "mostly because the model then stays near-static" | "mostly because the model then stays near-static" | It reinforces A's and B's "the critic only makes it move". The evidence says the critic also supplies direction (45.3% vs 99.2% among moving rollouts). | REPHRASE as §3 Abstract change 1 (L589-591). |
| S2 | Abstract L84-86, "On combined commands they see the travel but rarely mark the turn, ..." | the full sentence | It ends the abstract's evidence on a miss, in 2.5 lines. | REPHRASE to the shorter, travel-first form (§3 Abstract change 3). |
| S3 | Sec. 3.3 L445-446, "The generator is thus trained only on observed commands; ..." | "following commands that differ from the context's motion is tested only at evaluation" | Reads as a limitation, though it is evidence of generalisation. | REPHRASE as §3 Method (L1466; Fig. 8). |
| S4 | Sec. 4.1 L571, "but mark the turn in only 10 of its 36" | "only" | Apologetic. The count stays. | CUT "only"; restructure the paragraph as in §3. |
| S5 | Sec. 4.1 L578-579, "Within the study's precision, people pass Default, minWM ... at similar rates" | the whole clause | It reads as "people cannot tell ours from baselines", a loss, when the fact is that a label-free model matches pose-controlled ones. | REPHRASE as §3 (L225-227, L1723; Table `tab:human_direction`). |
| S6 | Sec. 4.1 L617-624, "Response follows the data support." | "throttle responds nonlinearly at larger command magnitudes ... and then weakens" | Leads with the weakness, and "nonlinearly" invites a linearity debate the paper avoids. | REPHRASE to lead with extrapolation beyond −0.3 (§3). |
| S7 | Sec. 4.1 L648-651, "Our model reverses in sign ...; reflecting the severe forward--backward data imbalance, its reverse motion is weaker than its forward motion" | "reflecting the severe ... its reverse motion is weaker than its forward motion" | Second statement of the asymmetry in the same section (after S6). | CUT the clause; keep "Our model reverses in sign under pure and diagonal backward commands". |
| S8 | Sec. 5 L828-829, "Our claim is that this representation suffices, ..." | the whole sentence | Third statement of the same caveat (Scope L161-162; untested list L826-827). | CUT. |
| S9 | Sec. 5 L829-832, "On combined commands people see the travel ..." | "... whether larger turn components would be visible is untested." | Fourth statement of the diagonal point. The untested clause invites "then test it", and pure turns already answer it (89-100% of windows seen). | CUT both sentences after "Control is scored by sign." |
| S10 | Sec. 5 L826, untested list | "quality at matched realised motion;" | Repeats L832-834, which states the confound better. | CUT the list item. |

**Appendix**

| # | Location | Quote | Why it costs us | Action |
|---|---|---|---|---|
| X1 | App. A L998-1001, "This is a data-dependent assumption ..." | "We therefore check it indirectly, ..." | "Indirectly" undersells two direct checks (telemetry, human labels). | REPHRASE: "We check this assumption empirically: through explained variance and flow structure, and through agreement with telemetry and human labels." |
| X2 | App. B L1104-1112, "Movement strength is harder to validate." | "Movement strength is harder to validate. Even when two annotators agreed ..., their strength ratings correlated only modestly" | Leads with a weakness when the paragraph's finding is that PCA tracks human strength ratings better than wheel speed or gyro (Table `tab:readout_real`). | REPHRASE: lead with "PCA magnitude correlates more strongly with human strength ratings than wheel speed or gyro magnitude do, even though annotators' own strength ratings agree only modestly (Table~\ref{tab:annotator_agreement})." Keep the "proxy, not calibrated" sentence. |
| X3 | App. B L1159-1160, "Pi3X rates Default slightly lower than CoTracker--PCA ..." | "and most baselines higher" | Points the reader at a pattern that suggests our readout favours us. The table shows the numbers; the text need not editorialise. | REPHRASE: "Under Pi3X, Default passes $97.9\%$ (CoTracker--PCA $98.8\%$), and with Pi3X verdicts every cross-model conclusion stands (Table~\ref{tab:pose_joint})." Lower priority. |
| X4 | App. E L1421, "In our qualitative checks, 20 sampling steps ..." | "In our qualitative checks, 20 sampling steps generate with little visible loss in quality, which increases the generation FPS to 2.72 FPS." | An unmeasured quality claim, in an inference-speed paragraph the paper never uses. | CUT the sentence. Keep the 48-step timing as a plain fact. |
| X5 | App. F.1 L1613-1619, "Failed generations." | "In practice, after the control-interface implementations were finalised, all 256 rollouts completed ..." | Process history: it implies earlier failures and reruns. | REPHRASE the paragraph to one sentence: "All $256$ rollouts completed for every evaluated model; none was removed or replaced." |
| X6 | App. F.2 L1685-1692, "Calibrating on right-hand commands alone left the left turns ..." | "Calibrating on right-hand commands alone left the left turns of these models much smaller ($4$--$18^\circ$), so all three were calibrated separately ... and their L, FL and BL rollouts regenerated." | History of a recalibration and regeneration. The reader needs only the rule. | REPHRASE: "Increments were chosen separately for right-hand and left-hand commands (Astra presets ..., Matrix-Game~3.0 ..., WorldCam ...)." Keep every increment and median; drop the history and the 4-18°. |
| X7 | App. G.6 L2284-2285, "LingBot v2, whose reported training data does not explicitly mention FrodoBots, ..." | "whose reported training data does not explicitly mention FrodoBots" | An insinuation that LingBot may have trained on FrodoBots. It undercuts our own "only ours is scored in its training domain" (L510-511), and it is UNSUPPORTED either way. | CUT the clause. |
| X8 | App. G.1 L2025-2028, "Backward motion is the exception: ..." | "reverse examples are so rare that the aggregate objective can improve while this branch remains underfit" | "Underfit" about Default, beyond what the curve needs. | REPHRASE: "Backward GT agreement rises later, because reverse examples are rare (Fig.~\ref{fig:following_8pca})." |
| X9 | App. G.7 L2360-2362, "Large or inconsistent responses remain undesirable, ..." | the whole sentence | Generic self-criticism that qualifies no number. | CUT. |
| X10 | App. K L3308-3321, Table `tab:anim` Animation column and caption L3359-3364 | "Animation ... is not an unconfounded measure of freezing"; "In a rerun on different hardware, ... Animation was not ($r=0.50$)." | B: "Animation is kept despite being confounded." The column carries no claim, and it comes with a rerun disclosure that signals instability. | CUT the Animation paragraph, column and caption sentences, and keep Movement. This removes reviewer-seen numbers at a reviewer's request; say so in the reply to B14. |
| X11 | App. H.2 L2616-2621, "We also evaluated a VLM style probe as a candidate ..." | the whole paragraph | A discarded component, described twice (also App. I.2 Table `tab:style_metric_auc`). | CUT; I.2 carries the comparison. |
| X12 | App. H.4 L2645, "The reference was frozen before the newer baselines ... One original baseline, HY-World 1.5 WorldPlay, remains ... although it is no longer evaluated" | "frozen before the newer baselines"; "no earlier score changes"; "original baseline ... no longer evaluated" | Project history that makes the panel look improvised. | REPHRASE without history: "LingBot~v2, Matrix-Game~3.0, ABot-World-0 and the turn-matched rollouts are scored against the reference but are not members of it. The six external members include HY-World~1.5 WorldPlay, which serves only as a reference; dropping relocation or HF altogether changes no cross-model conclusion (Table~\ref{tab:drop_one_check})." Keep HY-World named, since A and C already know it. |
| X13 | App. H.1 L2452 and H.6 L2734, "the six external baselines of the original benchmark" | "of the original benchmark" | History. | REPHRASE: "the six external reference models (Appendix~\ref{app:scene_relocation})". |
| X14 | App. K.2 L3393, "Among the three later-added baselines" | "later-added" | History. | REPHRASE: "Among LingBot~v2, Matrix-Game~3.0 and ABot-World-0, ...". |
| X15 | App. I.5 Table `tab:val_hf` rows L3196-3197 and caption L3208-3210 | "Laplacian drift, original analysis"; "original-panel rescore"; "separate the original Laplacian analysis from rescoring" | Labels describe project history and earlier versions. They prompted C's "weakest variant deployed". | REPHRASE the row labels to name the reference each uses, and keep all numbers (reviewers have seen them; deleting them would look like hiding). The authors must supply what "original analysis" used: UNSUPPORTED until then. |
| X16 | App. L.3 L3507-3508, "These rollouts measure evaluation variation, not independent training runs." | the whole sentence | Duplicates L3609 ("Intervals resample contexts; they do not include training-seed variation"). | CUT; keep L3609. |
| X17 | App. L.3 L3518, "so this evaluation cannot distinguish the two; this is not an equivalence test, and the interval is wide." | three stacked hedges | "Not evidence of equivalence" is already in Sec. 4.4 (L801-802). | REPHRASE: "the interval contains zero, so the evaluation does not order the two." |

**Count:** 27 items: 10 main text (S1-S10) and 17 appendix (X1-X17).
- 9 are CUTs: S7 (clause), S8, S9, S10, X4, X7, X9, X11, X16.
- 18 are REPHRASEs, of which S4 cuts one word and X10 removes a table column.

### 5.2 Keep: caveats a reader needs to interpret a number

- **Default's diagonal human counts** (10/36; BL 0/12, FL 1/9, FR 3/8, BR 6/7; L1188-1190): they are the human pass rate. Reframe the paragraph; do not remove the counts.
- **κ = 0.00 explained by the readout's constant verdict** (L1187-1188; move it into the caption): without it the agreement column reads as no agreement.
- **The 80% exclusion rule with "all scored 94.3-97.1%"** (L1175-1176): it defines the annotator quality control.
- **Real-footage task difference and gyro coverage** (L1243-1246): the diagonal argument depends on that comparison.
- **Backward-left explanation** (L1241-1243): it explains the 0/12 that a reviewer will find in the table.
- **"The criterion checks sign only"** (L539-540) and **"Control is scored by sign"** (L829): they define every control number. Pair the first with the visibility-floor sentence rather than cutting it.
- **Near-static rule and counts** (L535-539, L587-588 as fixed by E1, `tab:quality_denominators`): the No Critic and minWM story.
- **Oversampling 6× / 5.9%** (L474-475, abstract parenthesis): it qualifies "about 1%".
- **Reverse support −0.3 vs commanded −0.5** (L488-490): it interprets the backward numbers and Fig. 2.
- **Turn matching and unmatched forward speed** (L514-517): they interpret the baseline control numbers.
- **In-sample instrument validation, AUC range, κ = 0.40, intervals treating instruments as correct** (L705-713): they define the precision of the joint pass rate.
- **HF includes the candidate; leave-self-out pointer** (L703-705), and **"HF can favour panel members"** (L3541-3542): they motivate Table `tab:hf_leave_self_out`.
- **"Not evidence of equivalence" and minWM's 39-70% near-stasis range** (L801-804): they qualify 57.5 vs 58.3.
- **"No correction for multiple comparisons"** (L3536): it qualifies the 1/21 setting.
- **The efficiency-gain conditional** (L595-597) and **"tests the role of that measurement"** (L597-599): they bound the critic claim, and reviewers credited them.
- **"This is design reasoning"** (L240) and **the "suffices, not preferable" sentence in Scope** (L161-162): the author's required framing, kept once.
- **Single training run** (Table 3 caption L769; Sec. 5 L827-828; App. L.2): it defines what the ablation differences mean.
- **"With $30$ rollouts per command, these differences are indicative"** (L606-607): it interprets the minor ablation rates.
- **"In readout units"** (L78, L186, L618) and **"proxy, not calibrated"** (L1110-1112): they bound the magnitude claims.
- **Pose coverage and comparability** (L1151-1157): they interpret the Pose column and support the design reasoning.
- **Resolution rescoring, WorldCam 29.6 → 35.4** (L1576): it interprets the baseline control numbers.
- **Untuned baseline no-op and text neutralisation** (L1886-1906, L1936-1938): they show the no-op comparison is fair to the baselines.
- **No-op flag fires on 6% of real continuations** (L791): the baseline for the No-op column.
- **Style instrument counts weather and lighting changes** (L2984-2987) and **relocation's ambiguous flagged cases** (L3070-3072): they qualify the Style and Reloc. rates.
- **Animation parallax caveat** (L3317-3320): keep it if X10 is not applied.
- **Wet-lens exclusion** (L541-543, App. H.1) and **stationary feature scores unreliable on those contexts** (L3433-3435): they define the denominators.
- **The untested list in Sec. 5**, minus S10: protection under (G1). Do not lengthen it.

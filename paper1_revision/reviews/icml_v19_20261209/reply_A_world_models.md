# Reviewer A's reply to the defence brief

Reviewer A (world models). Original score 3, confidence 4.

I read the whole brief. Of the files it cites, I read the No Critic training-curve figure (`/home/ashish/ARRWM/aaai/AuthorKit27_extracted/Figures/following_nocritic_by_REALdir.png`), because D1 relies on it. I did not read the v15 reviews or responses: they come from different reviewers on an earlier draft and do not bear on my assessment of this PDF. I rechecked the numbers the brief quotes against the submission.

---

## Preliminary factual points

- **P1. 127 vs 130 Pi3X failures.** I accept the correction. Table 7's "Unread." column for the eight released models sums to 130.
- **P2. Faces.** I accept. Replacing the windows, not blurring them, is the right fix.
- **P3. A further pose-count inconsistency the brief missed.**
  - Table 6 (p. 15) gives Matrix-Game 3.0 a pose n of **240**.
  - Table 7 (p. 16) lists **12** Matrix-Game 3.0 rollouts as not near-static but without a valid pose.
  - Under Table 6's own exclusion rule ("Rollouts without a valid pose are excluded ... unless already classified as near-static"), Table 6 should then show n = 228.
  - Table 6's implied missing count over the eight released models is therefore 118, Table 7's is 130, and Sec. 2 says 127. All three need to agree.
  - The Matrix-Game 3.0 row of Table 6 looks stale, probably predating the turn-matched regeneration. Please reconcile it, and recheck that row's pose pass rate (83.3).
- **P4. The new figure has eight panels, not four.** The brief says the No Critic figure covers "the same four rides as Fig. 7". It actually has eight panels, with the same titles and minutes as Fig. 8, not Fig. 7. That is fine, but the wording should match whichever figure is added.

---

## Point-by-point response

### D1. The critic result holds within budget, survives three readouts and is compute-matched. **Partly accept. This substantially weakens my W2.**

**What I accept:**
- **Compute is matched.** 862 vs 857 GPU-h (Table 24).
- **The gap holds under three readouts.** 98.8 / 98.3 / 97.9 vs 14.2 / 16.7 / 16.2 (Table 6).
- **The gap is about direction as well as motion.**
  - Among No Critic's 75 moving rollouts, 45.3–53.3% pass, against 99.2% of Default's moving rollouts. I checked the Wilson interval for 34/75: about [34.6, 56.6]%.
  - Most No Critic commands are cardinal, where chance on a single-axis sign test is 50%. So No Critic's direction among moving rollouts is close to chance.
- **I overstated the abstract.** My W2 said the "contribution list and abstract present the critic as what makes control emerge". The abstract does carry "under a fixed training budget". The unqualified sentence is the Sec. 3.3 parenthetical, as the brief says. I withdraw that part of W2.

**What the No Critic figure shows:**
- FLIP agreement is flat and negative from about step 1,000 to 5,000 on Forward (about −0.55), Forward-Right (about −0.6), Right (−0.25 to −0.7) and Forward-Left (about −0.2).
- GT agreement plateaus at about 0.55–0.65 on the forward-dominated rides.
- This is a plateau, not a slow climb. It is the evidence I asked for in W2 item 1, and it largely answers the "under-trained" worry over the observed horizon.

**What the brief understates:**
- The rare-direction panels are not flat.
  - Backward-Right FLIP rises from about −0.75 to positive after step 4,500.
  - Backward and Backward-Left oscillate around zero after step 2,500.
  - Left swings between about −0.8 and +0.8.
- These rides have 5–20 minutes of footage, so they are noisy. But they are exactly where a slow-learning No Critic model would first show a trend.
- The proposed wording 2 mentions only "the backward ride is noisy for both". It should say plainly that some rare-direction rides show late or intermittent positive FLIP.
- A flat curve over 4,000 steps argues against "nearly converged". It does not rule out eventual learning or a gain from action CFG. The brief concedes this in R4, and the proposed wording handles it correctly.

### D2. The claim is narrower than "label-free control". **Partly accept.**

**What I accept:**
- The abstract excludes estimated camera trajectories from the first sentences. Under that definition, Yume, GEM, CameraCtrl and MotionCtrl do not meet the setting.
- My W1 point that "feasibility is already known" applies to the broad wording, which appears in the final sentence of Sec. 5. The brief proposes replacing it (wording 3).
- With that change, and with CameraCtrl v1, MotionCtrl and the reward-feedback work cited (Concession 14), the framing half of W1 is resolved.

**What I do not accept:**
- D2's core distinction is that one coordinate system both conditions and measures, and that "supervising realised motion in it is what produces control". Under the paper's actual training rule, the first half is not essential to the critic (see D4).
- The shared space is essential to the **evaluation**: the sign test is in command units. It is also essential to **counterfactual** supervision, which the paper does not use. So the shared space is a real convenience and a real evaluation advantage, but it is not shown to be the mechanism behind the 14.2 → 98.8 gain.
- I would ask the authors not to state it as the mechanism. The defensible statement is: "supervising rendered motion, measured by a frozen readout, yields control at equal compute."
- The released-model reversal comparison (WorldCam, Astra, Yume vs LingBot) is confounded by data, domain and backbone, as the brief says. I give it no weight either way.

### D3. Same-data pose, telemetry and LAM runs cannot falsify a sufficiency claim, and the v15 precedent. **Partly accept.**

**What I accept:**
- The logic is right that a pose or telemetry run cannot falsify "PCA coordinates suffice".
- I said in W1 that my request concerned significance and positioning, not correctness. I still hold that.
- On telemetry, the brief's argument is fair:
  - recorded commands lag realised motion by 0.4–1.0 s;
  - they are missing for about 12% of driving time;
  - telemetry's yaw direction label is worse than the recovered coordinate's (AUC 0.901 vs 0.980, Table 4).
- So "oracle upper bound" was the wrong phrase. A telemetry-conditioned run would be another reference point, not a ceiling. **I withdraw (b), the telemetry run, as a request.**
- LAM was not my request, and I take no position on it.

**What I do not accept:**
- Sufficiency on one rover dataset is a modest contribution unless readers can tell whether to prefer this design. The brief's own steelman says this. So the significance part of W1 remains, at reduced severity (see the summary below).

**Factual note on D3:**
- D3 says that on correctness "Reviewer A C1 'Supported for direction'" accepts the control result.
- My C1 concerns recovering the axes on **real footage**. My assessments of generated-video control are C2–C5 and C7, each with caveats.

**On the precedent:**
- It comes from different reviewers on a different draft. I give it no weight on the pose question, as the brief itself recommends in R3.

### D4. "PCA as a readout for the critic, not as the conditioning input" is incoherent under Eq. 9 without a learned map. **Reject: this is a factual error.**

- Under Eq. 9, the generator target y is the PCA code of the **real training chunk**. The critic is also conditioned on y. The brief's own proposed wording 4 stresses this: "y comes from the real chunk, and no counterfactual command is used in training."
- That target can be computed by running CoTracker and PCA on the real chunk whatever the generator is conditioned on.
- A model conditioned on Pi3X pose increments of the real chunk could be trained with exactly the same L_act. The critic would still see y (PCA) and still be regressed onto the PCA-measured rendered motion. The target would still be the real chunk's PCA code.
- No map between pose and PCA coordinates is needed, because the target comes from the real chunk, not from the conditioning vector.
- A map would be needed only for counterfactual-command training (sample a, require rendered motion equal to a). The paper does not do that; it is my Q6.
- The r = 0.08 throttle-magnitude correlation is therefore irrelevant to this design.
- So my W1(a) variant is coherent and cheap to implement: it keeps the critic, keeps the readout, and changes only the conditioning input. The sentence "a pose-conditioned model could not use our critic without a learned map between the two" in proposed wording 1 is wrong and must be removed.

The rest of wording 1 is accurate and welcome: 130 failures, full coverage of the authors' own variants and of real windows, "design choice, not a tested advantage", and the monocular-scale caveat.

### D5. The conclusions do not depend on the training readout. **Partly accept. W3 downgraded from major to moderate.**

**What I accept:**
- Pi3X is never used in training and reads a geometrically different quantity.
- Default's joint pass under Pi3X verdicts is 57.1 vs 57.5. The cross-model intervals are unchanged in substance (Table 7).
- The paper reports that Pi3X moves the numbers against the authors (Table 6).
- I agree critic-hacking that fools CoTracker, Farneback and Pi3X at once is unlikely.

**What remains:**
- Two of the three readouts measure the same 2-D image quantity.
- Pi3X's pass rate is computed after excluding unreadable rollouts (n = 202 for Matrix-Game 2.0), so "100.0%" for that model is not comparable to the others.
- P3 above shows the pose table needs reconciling.
- No human has judged direction on generated video. The brief places that study "outside the bounds".
- With three agreeing readouts, I now think the risk that Default's direction claims are wrong is low. The remaining gap is about verification standards, not a likely error. Hence moderate, not major.

### D6. The quality instruments carry no central claim. GT fidelity is not a control test. **Partly accept. W4 stays, at moderate-to-major.**

**What I accept:**
- Control, reversal, composition, the no-op and the critic effect do not use the five instruments.
- The joint pass rate supports only a hedged, non-ranking statement. My review said so (C8).
- I agree with the Fig. 9 argument that GT agreement is not a control test. My W4 did not ask for it as one. I asked for it as a test of simulator accuracy, which the brief itself calls "a fair question for a world model" (R6).

**What remains:**
- The paper's title claims "Controllable World Models". A world model with no measured prediction fidelity against real futures, and 42.5% of rollouts failing at least one quality check within 6 s, has a real evidential gap.
- Disclosing it (wording 5 and the Sec. 5 limitation) is the honest minimum and I welcome it. Disclosure does not close the gap.
- The brief says paired fidelity "cannot be produced from existing data". That is true. But it needs only inference on held-out rides under their own recovered commands, with no training.

### D7. Items already in the paper. **Partly accept.**

| Item | My response |
|---|---|
| A W2, abstract budget qualifier | **Accept.** Withdrawn (see D1). |
| A W7, abstract parenthetical | **Accept that the disclosure is there.** My review already quoted the "6% after oversampling" figure. W7 was about two other things: oversampling is not ablated, and realised reverse magnitude is weak (about −0.2 vs +0.4 squashed at abs(a) = 0.5, Fig. 16a), which the sign-only test hides. The No AdaLN comparison (7.8% vs 97.8%) shows oversampling is **not sufficient**. It does not show it is **unnecessary**. W7 stands as minor. Concession 11 (magnitude-aware rate) would address its measurement half. |
| A W1 / C W5, pose works on real footage | I never disputed this. |

### Points from the brief's section 2 that concern me

- **"A's score is unlikely to move on text alone" (R7).** Correct. See the score section below.
- **The No Critic CFG.** As R4 notes, guidance relative to the no-op command needs only generation from the existing No Critic checkpoint. With no training, CFG is the cheapest remaining test of the "efficiency vs necessity" question. I would weigh a CFG result, positive or negative, more than any wording change.

---

## Which weaknesses still stand

| Weakness | Status after brief and concessions | Severity now (was) |
|---|---|---|
| W1 Overstated novelty / no same-data alternative | Framing resolved by wordings 3 and 1 (with D4's sentence removed) and Concession 14. The telemetry request is withdrawn. A pose-conditioned run with the same critic remains unrun. It is coherent and cheap (D4 rejected), so what PCA buys remains unmeasured. | **Moderate** (major) |
| W2 Critic necessity rests on an under-trained baseline | The FLIP plateau over 4,000 steps on the forward-dominated rides, plus matched compute, largely answers it. Rare-direction panels are noisy and partly rising. CFG and longer training are untested but honestly scoped by wording 2. | **Minor** (major) |
| W3 Circular readout, no human check | Pi3X agreement and Table 7 reduce the risk. There is still no human check, and the pose tables need reconciling (P3). | **Moderate** (major) |
| W4 No fidelity against real futures | Disclosed (wording 5), not addressed. | **Moderate–major** (major) |
| W5 Narrow scope | Unchanged. The abstract and Sec. 5 are scoped, and wording 3 says "planar rover egomotion". The title still says "Recovering Underlying Egomotion Bases" generally. I would like the title narrowed or qualified. | **Major for significance** (unchanged), not a correctness issue |
| W6 One seed | Unchanged. The headline critic gap is far beyond plausible seed variance, but the ablation quality swings (pca2, pca4, Batch16) are not interpretable. The paper already calls them "indicative". | **Minor** (minor–major) |
| W7 Reverse weak, oversampling not ablated | Concession 11 addresses the metric half. The oversampling ablation is not done, but Sec. 5 discloses it. | **Minor** |
| W8 Graded response | Concession 11 (slopes with CIs on one context distribution) resolves it, provided the abstract says "in readout units" (Concession 5d). | **Resolved if done** |
| W9 Split policy | Concession 12 resolves the disclosure part. | **Resolved if done** (held-out city untested) |

## Would the proposed concessions and wording satisfy me?

**Yes, with corrections:**
- Concessions 1–3, 5–7 and 9–14 are all appropriate. Wordings 2–5 are accurate and I would accept them, with one change to wording 2: also state that Backward-Right FLIP turns positive late, and that the Backward, Backward-Left and Left rides oscillate around zero.
- **Wording 1 must drop** "so a pose-conditioned model could not use our critic without a learned map between the two". It is wrong under the paper's own observed-command training (D4).
- **Fix the Table 6 / Table 7 Matrix-Game 3.0 pose count** (P3), along with the 127 → 130 fix.
- **Narrow or qualify the title** (W5 / R10), e.g., "... by Recovering Planar Egomotion Bases from Rover Video", or similar.
- **Concession 8** mainly answers Reviewer C. I support it, and I expect its numbers to move against Default, as R8 predicts. That is fine because the paper does not rank.

**What they do not satisfy:**
- They do not satisfy my Sec. 9 as written. With the No Critic curve, item 2 is mostly met. Items 1 and 3 are not met.

## Score if the concessions are made

**Score: 3 (weak reject), at the borderline. Confidence: 4.**

Why it does not move:
- The brief and the No Critic figure substantially answer my second-most important concern (W2), and the text changes fix the novelty framing.
- But the evidence on generated video is still automatic only, with no human direction check and no fidelity against real futures, in a single 2-DoF rover domain.
- The one same-data comparison that would show what the design buys is coherent and cheap, contrary to D4, and is still not run.
- Text changes make the paper more honest. They do not add evidence.

**What would move me to 4 now:** a single blinded human direction study on existing rollouts (my Sec. 9 item 3, first half; no training, no generation), together with these concessions.
- That is a relaxation of my original Sec. 9, which asked for the human study plus GT fidelity.
- I make it for a principled reason, not a rhetorical one. Item 2 is now mostly met. The human check addresses the main remaining correctness risk (W3). The fidelity gap would then be honestly disclosed rather than silent.
- Alternatively, a No Critic plus action-CFG result from the existing checkpoint (generation only), combined with the human study, would also move me to 4 even without the pose run.

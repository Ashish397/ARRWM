# Reviewer C (evaluation) — reply to the defence brief

I read the full defence brief. I also checked the one cited artefact that bears on my review: the No Critic GT/FLIP training-curve figure (`aaai/AuthorKit27_extracted/Figures/following_nocritic_by_REALdir.png`). I checked the brief's arithmetic against the submission PDF.

Two corrections to my own review come first, because the brief is right about them.

- **My factual error (W5).** I wrote that "the paper does argue that pose fails on 127/1,920 early-model rollouts". The paper says *released-model* rollouts, and it says explicitly that pose on early checkpoints was not measured. The brief (D4, last bullet) is correct.
- **My redundant request (W6).** I asked for "an analysis of whether the critic's effect survives when near-static rollouts are excluded from both arms". That analysis is already in Sec. 4.1: No Critic passes 34/75 moving rollouts (45.3% PCA, 53.3% flow, 52.0% Pi3X), against 237/239 for Default. I even cited those numbers in my Strength 4. The "anti-stasis regulariser" reading I floated in W6 is refuted by them. The critic gives direction, not just movement.

---

## Point-by-point response

### D1. The critic result is large, survives three readouts, and is matched for compute — **Accept, with one correction to the new evidence**

- The compute match (862 vs 857 GPU-h, Table 24) is in the paper. I had not weighed it, and it strengthens the "within budget" reading.
- The Wilson intervals on the conditional-on-moving pass rates are correct: 34/75 gives about [34.6, 56.5]%.
- **On the No Critic FLIP figure.** I looked at it. On Forward, Forward-Right, Right and Forward-Left, FLIP agreement is flat and negative (about −0.5, −0.6, −0.5 and −0.2) from step 1,000 to 5,000, with GT agreement correspondingly positive. That is clear evidence of context continuation, with no learning trend on the dominant directions over 4,000 steps.
- **But the brief's description is selective.** The *Backward-Right* panel rises steadily, from about −0.75 at step 1,000 to about +0.3 at step 5,000. Backward and Backward-Left also drift upward, noisily. Proposed wording 2 names only "forward, right and forward-right" and calls the backward ride "noisy for both". That omits the one panel with a clear monotone trend.
- I suspect the rise in the backward panels reflects a growing forward bias rather than control: a forward-biased model "agrees" with a flipped (forward) command on a backward ride, and GT agreement on those panels falls at the same time. That reading favours the authors. But they must make the argument, show all eight panels, and confirm the figure comes from the reported run.
- With that done, my residual W6 concern is minor.

### D2. The narrower claim: one coordinate system both conditions and measures, and supervising realised motion in it produces control at equal compute — **Partly accept**

- This framing is more defensible than "label-free control is possible", and it is what the evidence supports (Tables 1, 6, 24).
- It still rests partly on a definitional boundary. CoTracker–PCA is itself an off-the-shelf estimate of camera motion from video, just a 2-D, calibration-free one. Excluding "estimated camera trajectories" is a choice of setting, not a fact that makes Yume or GEM irrelevant.
- The honest statement of novelty is calibration-free plus supervision of realised motion in the conditioning coordinates.
- I agree the defence should not claim priority over pose-based methods that might also supervise realised motion. That remains "to verify", as the brief itself says.

### D3. Same-data pose, telemetry and LAM runs cannot falsify a sufficiency claim — **Partly accept**

- Logically correct for correctness. My W5 was explicitly about significance, and my Sec. 9 already said the pose run "is not needed" for +1. So this is not a point of disagreement for my score.
- I accept the telemetry point. With 0.4–1.0 s lag, 12% missing data and yaw AUC 0.901 against humans, it is not a clean oracle, and I should not have called it an "upper bound".
- I give no weight to the v15 precedent. Other reviewers' withdrawals on an earlier draft do not bear on the evidence here.
- The significance limitation (what PCA buys over pose) remains, at moderate severity. Proposed wording 1 states it honestly ("a design choice, not a tested advantage"), and that is what I need.

### D4. "PCA for the critic, pose for conditioning" is incoherent under Eq. 9 — **Accept**

- Eq. 9 regresses the critic's prediction onto the conditioning code, so the readout must be in the conditioning coordinates. I accept that design point.
- "Pose-conditioned with a pose-distilled critic" remains a coherent alternative, but it is a different method. As above, I do not require it.
- I accept the correction of my 127/early-model misstatement.
- I also note that the count is 130, not 127. The Table 7 "Unread." column sums to 130 (0+12+7+3+8+32+30+38). I verified this.

### D5. Circularity: conclusions do not depend on the training readout — **Accept (I already credited this as Strength 2)**

- Pi3X agreement (97.9% vs 98.8%; No Critic 16.2%) and Table 7 settle readout circularity for the automatic verdicts.
- What remains is the absence of any *human* judgement of generated direction. The brief concedes it (R5: two of the three readouts measure the same image quantity).

### D6. The quality instruments carry no central claim; the cross-model use is hedged, disclosed and robust to thresholds — **Partly accept; this moves my severity**

- **Accepted.** Control, reversal, composition, the no-op and the critic effect are all scored without the five quality instruments. That is true. I overweighted the quality half relative to the paper's actual claims. W1 and W2 therefore drop from "major" to moderate: they bear on Sec. 4.2, Sec. 4.4 and Table 2 only.
- **Not accepted: "every weakness is already disclosed".** Disclosure is not remedy. In particular:
  1. Table 21 shows the deployed family-balanced HF variant has the *lowest* AUC of the three HF variants (0.68 vs 0.78 and 0.85), and the paper never explains the choice.
  2. A peer panel containing an un-evaluated model (HY-World) is mentioned but not justified.
  3. Sensitivity and specificity at the deployed thresholds are absent.
  Concession 8 addresses all three, and I accept it as the remedy, provided the numbers are reported and not just promised. The brief's R8 correctly expects them to move against Default, and the paper should report them regardless.
- **On paired fidelity.** I never proposed GT-command fidelity as a control test. Fig. 9 is a good argument against that use, and I said so. I asked for it as an anchor of *simulator fidelity* for something titled a world model. The brief concedes this (R6). Proposed wording 5 is accurate, and I accept it as disclosure.
- **Correction to the brief.** It says paired fidelity "cannot be produced from existing data". True, but it needs inference only, no training. It is a choice not to run it.

### D7. Several "missing" items are already in the paper — **Partly accept; one misattribution**

- "C W6: separate move from direction": **accepted** (see the corrections at the top).
- "C Q7: No Critic missing from Pi3X": **misattribution**. My Q7 asked whether No Critic acquires control with 2–3x steps or CFG, and whether its moving-rollout pass rate differs from chance per command type. I never said No Critic was missing from Pi3X. The per-command breakdown in Concession 9 answers the actual question.
- "A W1 and C W5: pose works on real footage": I cited App. B for exactly this. There is no disagreement.

### Counter-argument section, Reviewer C items (brief Sec. 2)

- **Motion confound.** I accept that coarse bins over a few uncertain instruments can over-read the data, so I do not insist on the stratified table.
- But declining *any* motion-aware view leaves the confound unquantified. A cheap, non-binned alternative needs no new generation: report each model's median realised motion magnitude (CoTracker or Pi3X) next to Table 2, plus the one-clause concession that forward speed is not matched.
- With that, W4 is minor.

---

## Which weaknesses still stand, and at what severity

| My weakness | Status after the brief | Severity now |
|---|---|---|
| W1 Quality instruments weakly validated, in-sample | Stands for Table 2 and Sec. 4.4 only (D6 accepted). Concession 8 (sensitivity/specificity at deployed thresholds, AUC CIs) partly remedies it; a fresh held-out validation is still absent. | Moderate (was major) |
| W2 Peer references include the candidate; weakest HF variant deployed | Fully remedied *if* Concession 8's leave-candidate-out HF, real-frames-only relocation and no-HY-World rows are reported, with a sentence on why the family-balanced HF was chosen | Minor once done (was major) |
| W3 No human or standard check on generated video | Stands. The human direction check is the central gap for the central claim. Paired fidelity is disclosed by wording 5 but remains absent. | **Major** |
| W4 Motion confound; instrument dependence | Leave-one-instrument-out and near-static-separate rows (Concession 8) address the instrument part. Motion: per-model realised magnitude plus the forward-speed clause. | Minor (was major for the cross-model part) |
| W5 Significance vs pose-based recovery | Narrowed claim (D2) and wording 1 make it honest; the limitation itself remains | Moderate (significance, not correctness) |
| W6 Single seed; budget-bound critic ablation | The anti-stasis reading is refuted (already in the paper). The FLIP figure helps if all eight panels are shown honestly. Seeds remain absent but do not threaten the headline. | Minor |
| W7 Sign-only criterion; pooled Fig. 2 | Concession 11 (magnitude-aware rate, slopes with CIs) and 5(d) address it. Fig. 2 at the single step-5,000 checkpoint is not offered; it is minor and should be added or stated in the caption. | Minor |
| W8 Small eval set; split; calibration contexts | Concession 12 discloses it | Minor |

---

## Would the brief's concessions and wording satisfy me?

- **Proposed wording 1 (pose paragraph): yes.** It is accurate, uses the corrected 130, states that our own variants were fully readable, and says "design choice, not a tested advantage". This is the right wording.
- **Proposed wording 2 (No Critic curves): no, as drafted.** It must not single out the flat panels. Suggested replacement:

  > "No Critic's FLIP agreement stays negative and flat on the four forward-containing and pure-turn rides from step 1,000 to 5,000; on the backward rides it rises, together with falling GT agreement, consistent with a growing forward bias rather than command following (Appendix G, all eight panels)."

  Keep the efficiency-gain sentence as written.
- **Proposed wordings 3, 4, 5: yes.**
- **Concession 8: yes, and it is my "cheap HF fix" and more.** It must arrive as numbers in Tables 2, 3 and 14, not as a promise.
- **Concessions 9, 11, 12: yes.**
- **Not satisfied:** the human direction check is placed "outside the bounds". It is the item I named as most likely to change my score. Per the brief, it needs no training and no generation.

---

## Score if the concessions are made

- **Concessions 1–15 and the wordings, without a human study: 3 (weak reject), at the upper edge.**
  - The brief has persuaded me that the quality half does not carry the central claims, so W1, W2 and W4 no longer weigh much on my score. W5 is now a stated limitation, not a hidden one.
  - The central claim is "the generated videos move in the commanded direction because of the critic". It is still verified only by automatic readouts, two of which measure the same image quantity, and no person has looked.
  - For an evaluation-focused review, a self-designed control criterion that is also the training target needs at least one human check. Without it I cannot go to accept.
- **Concessions plus a small blinded human direction study on existing rollouts: 4 (weak accept).** A study in the shape of App. B (Default, No Critic and two baselines, about 20–30 per command, annotators blinded to model and command, with CIs) would be enough.
  - This is a lower bar than my original Sec. 9, which asked for a human *quality* study or paired fidelity as well. I relax it because D6 convinced me that quality is secondary to the paper's claims.
  - If the humans broadly agree with the automatic verdicts, I would move to 4 even without paired fidelity, which would then remain a disclosed limitation.
- **Confidence: 4** (unchanged).

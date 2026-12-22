# Reviewer C (evaluation): re-review of v22

I read the v22 PDF in full: the main text (pp. 1–9) and the evaluation and statistics appendices (B, F, G, H, I, L). I also diffed its text against v19. I did not rely on the area chair's ruling for what changed; every item below was checked in the PDF itself.

---

## 1. Status of each weakness and question

### Weaknesses

**W1. Quality instruments weakly validated and selected in-sample — still open, but now carries less weight.**
- Table 14 (p. 27) is unchanged. It still gives AUC or F1 only: no sensitivity or specificity at the deployed thresholds, no CIs on the AUCs, and no fresh held-out validation set.
- The defence's Concession 8 promised sensitivity, specificity and AUC CIs. That part was not delivered.
- The in-sample caveat is still stated (Sec. 4.2, p. 7; "κ = 0.40, in-sample").
- The Table 2 caption now says "Our models are trained towards the control readout, not the quality tests".
- The leave-one-instrument-out analysis (below) makes the cross-model conclusions less dependent on any single instrument. I accepted in my reply that the quality half carries no central claim.
- Severity: moderate, confined to Sec. 4.2, Sec. 4.4 and Tables 2–3.

**W2. Peer references include the candidate; weakest HF variant deployed — mostly resolved.**
- **Leave-out HF.** Table 25 (App. L.3, p. 36) recomputes the joint pass rate with each model's own entry removed from its HF median (HF-LSO).
  - Default drops 57.5 → 55.4; minWM drops 58.3 → 57.1.
  - Default − minWM = −1.7 [−16.2, +13.3]; Default − Matrix-Game 3.0 = +1.2 [−10.0, +12.9].
  - The other six remain significantly below Default.
  - I checked every difference in the table against its two columns, and they are consistent.
  - Non-members (Matrix-Game 3.0, LingBot v2, ABot-World-0) are correctly unchanged.
- **HF choice explained.** App. I.5 (p. 33) now says the family-balanced score is deployed "despite its lower AUC … so that no model is scored relative to its own variants". It adds that HF-LSO changes no cross-model conclusion. That is a reason, if not a strong one.
- **Peer-relative marking.** Table 2 and Table 3 mark Reloc. and HF as peer-relative (‡, p. 8). This was requested and is done.
- **Still open.**
  - Relocation against real context frames only was not reported.
  - HY-World 1.5 remains in the panel. H.4 now cites it and says "we … have not measured how much relocation and HF rates depend on it". That is honest, but unmeasured.
  - The per-command vs per-scene endpoint matching rule (my Q9) is still not stated.
- Severity: minor.

**W3. No human or standard check on generated video — still open (disclosed).**
- No human direction study and no paired fidelity are reported.
- Both are now stated plainly as limitations:
  - Sec. 4.1, p. 6: "On generated video, direction is judged by these readouts, not by people".
  - Sec. 4.2, p. 7: "we do not report this paired fidelity, so accuracy against real futures is untested".
  - Sec. 5, p. 8: "not by people, and by sign only. We report no fidelity against real continuations".
- The disclosure is now accurate. The gap itself is unchanged.
- Severity: **major**. It bears directly on the central claim.

**W4. Quality confounded with motion; joint pass rate depends on instrument inclusion — partly resolved.**
- **Instrument dependence: resolved.** Table 26 (p. 36) drops each quality test in turn.
  - Every Default − minWM interval contains zero.
  - Dropping conjuration moves minWM to 67.9 vs 57.5, i.e. −10.4 [−24.6, +4.2].
  - Only dropping relocation makes Default significantly ahead of Matrix-Game 3.0 (+11.7, [+0.4, +22.5]).
  - The six other baselines stay significantly below Default in every row.
  - The main text summarises this accurately (Sec. 4.4, p. 8).
  - This is exactly the analysis I asked for. The cross-model statement "indistinguishable from minWM and Matrix-Game 3.0, significantly above the other six" is now robust to HF self-reference and to any single instrument.
- **Motion confound: partly resolved.** The clause "forward speed is not matched" was added (Sec. 4, pp. 5–6). However:
  - No per-model realised-motion magnitude appears next to Table 2.
  - Quality is still not reported at matched or stratified motion.
- **Near-static: not done.** A joint pass rate with near-static rollouts treated as a separate category was not reported. The near-stasis threshold sweep (39–70% for minWM) still stands as the main sensitivity.
- Severity: minor.

**W5. Significance relative to pose-based action recovery — still open (disclosed, and stated more correctly than before).**
- The Sec. 2 pose paragraph (p. 3) is rewritten:
  - The count is corrected to 130.
  - It says Pi3X read every rollout of the authors' own variants.
  - It calls the reliability argument "design reasoning".
  - It says "what our coordinates buy over pose as an input is unmeasured".
- Importantly, it also says the critic's target is the real chunk's code (Eq. 9), "so the same critic could supervise a pose-conditioned generator". This is correct, and I note that it **contradicts the defence brief's D4**. D4 argued such a design was incoherent without a learned map, and I accepted that argument in my reply. Eq. 9's target is the real chunk's PCA code, which exists regardless of what the generator is conditioned on. So I withdraw that acceptance.
- The consequence: the clean same-data comparison (pose-conditioned generator, identical critic and evaluation) is feasible and is not run. The paper now says so itself.
- The title is narrowed to "Planar Egomotion Bases".
- Severity: moderate. This is a significance limitation, not a correctness one.

**W6. Single seed; critic ablation tied to budget — resolved as far as text and existing data allow.**
- Figure 9 (App. G.1, p. 23) now shows No Critic's GT and FLIP training curves, and says they come from the same run whose step-5,000 checkpoint is scored.
- The caption is honest about all eight panels. It describes the flat negative FLIP on the common motions, FLIP rising on backward "consistent with drift toward forward motion", backward-right turning positive near the end, and left and backward-left swinging.
- This is the presentation I asked for in my reply.
- Sec. 4.1 (p. 6) adds equal compute (862 vs 857 GPU-h) and the "efficiency gain rather than a necessity" sentence.
- Seeds are still absent, and Table 3's caption now calls the ablation differences "indicative". The headline gap is far beyond seed noise.
- Severity: minor.

**W7. Sign-only criterion; pooled Fig. 2 — partly resolved.**
- "In readout units" is added to the abstract (p. 1) and to contribution 3 (p. 3).
- Fig. 2's caption (p. 7) now states the pooling over the last 1,000 steps and that the two branches use different contexts.
- **Not done.**
  - No magnitude-aware or angular-error control rate. This is CPU work on existing readouts, and the defence offered it (Concession 11).
  - No per-axis slopes with CIs.
  - No single-checkpoint Fig. 2.
- Sec. 5 now concedes "by sign only".
- Severity: minor to moderate. Because the central control claim rests on this criterion alone, the missing magnitude-aware rate is a real gap, not a presentational one.

**W8. Small evaluation set, split and calibration contexts — partly resolved.**
- F.2 (p. 19) now says the four turn-calibration contexts "are also evaluation contexts".
- Sec. 5 says no held-out-city results are reported.
- The split policy is still not stated explicitly: whether held-out rides come from training cities, and how the 32 contexts were drawn among eligible windows.
- Severity: minor.

### Questions

| Q | Status | Where checked |
|---|---|---|
| Q1 Blinded human direction and quality study | Open. Disclosed as not done. | Sec. 4.1 p. 6; Sec. 5 p. 8 |
| Q2 Paired fidelity and pose error under GT commands | Open. Disclosed. | Sec. 4.2 p. 7; Sec. 5 |
| Q3 Leave-candidate-out HF; why the family-balanced variant | Answered | Table 25 p. 36; I.5 p. 33 |
| Q4 Leave-one-instrument-out; near-static as a separate category | First part answered (Table 26). Second part open. | L.3 p. 36 |
| Q5 Motion-matched quality | Open; only the forward-speed clause added | Sec. 4 pp. 5–6 |
| Q6 Same-data pose-conditioned run | Open. The paper now states it is feasible with the same critic and unmeasured. | Sec. 2 p. 3 |
| Q7 No Critic with longer training or CFG; per-command moving pass rate | Longer/CFG not run (stated). Training curves added. Per-command moving breakdown not added. | Sec. 4.1 p. 6; Fig. 9 |
| Q8 Threshold provenance; annotator blinding for quality labels; sampling of validation subsets | Open. No new text on how the 0.72, 150, 50, 600 and conjuration constants were chosen, or on blinding for the quality labels. | H, I, Table 14 |
| Q9 Relocation matching rule; own-endpoint exclusion for turn-matched models | Open. HY-World cited, with its dependence unmeasured. | H.4 p. 28 |
| Q10 Data split | Partly answered (no held-out-city results stated) | Sec. 5 |
| Q11 Fig. 2 at the single step-5,000 checkpoint | Open. Pooling now disclosed in the caption. | Fig. 2 p. 7 |

### Clarity items from my review
- Done:
  - Abstract adds "in readout units".
  - 32 → 30 contexts explained in Sec. 4.1.
  - Peer-relative marking in Tables 2 and 3.
  - Eq. 9 now written as in App. E (p. 5).
  - The observed-command-only training statement added (Sec. 3.3).
  - App. J softened ("count against it in the joint pass rate"; hypothesis "without having tested it").
  - CameraCtrl, MotionCtrl and Hirose et al. (2025) added to related work.
- Not done:
  - Table 2 is still ordered by joint pass with Default first.
  - Table 14 still has no operating-point metrics.
  - The reward-fine-tuning literature (DRaFT, AlignProp or VADER, to verify) is still not discussed when positioning the critic.
  - The abstract still does not name the sign-only criterion next to "98.8%".

---

## 2. What got worse, or new problems

No numerical errors in the new material. I recomputed every Default − model entry in Tables 25 and 26 from the table's own columns, and the main-text summary matches them. Some smaller points:

1. **"130" is a lower bound, not an exact count.**
   - Sec. 2 (p. 3) and App. B say Pi3X "returns no pose for 130 of the 1,920 released-model rollouts".
   - Table 7's "Unread." column, which sums to 130, counts only rollouts that are *not* near-static.
   - Per the Table 6 caption, near-static rollouts are retained regardless of pose. Any of them without a valid pose are not in the 130.
   - The text should say "at least 130", or give the full count.
2. **The Sec. 2 pose paragraph strengthens my W5 instead of answering it.** Now that the paper itself says the same critic could supervise a pose-conditioned generator, the comparison that would show what PCA coordinates buy is cheap in design terms: one run of about 860 GPU-h (Table 24). The paper declines to run it. This is honest, but it makes the omission more visible.
3. **The HF choice is justified by a property it does not fully have.** I.5 says the family-balanced score is used "so that no model is scored relative to its own variants". The deployed score still scores panel members partly against themselves, and Table 25 (HF-LSO) exists precisely because of that. The HF-LSO column is the cleaner score. Since it changes no conclusion, I would make it the reported one.
4. **Concessions offered in the defence but not delivered:**
   - sensitivity, specificity and AUC CIs in Table 14;
   - relocation against real frames only, and without HY-World;
   - near-static as a separate category;
   - a magnitude-aware control rate and per-axis slopes;
   - the per-command breakdown of No Critic's moving rollouts.

   All of these are CPU-only rescoring of existing outputs. This does not make the paper worse than v19. But the brief presented them as part of the package, and my reply's score conditions assumed them.

---

## 3. Score for v22

**Score: 3 (weak reject). Confidence: 4.**

The revision improves the paper in real ways:
- The cross-model joint-pass statements are now robust to HF self-reference and to dropping any single instrument (Tables 25–26).
- The No Critic training curves are shown honestly.
- The pose discussion is accurate.
- The limitations section now states exactly what has not been checked.

My W2 and the instrument half of W4 are resolved, and W6 is resolved as far as possible without new runs.

The score stays at 3 because the reasons for it have not changed. The central claim is that the generator moves in the commanded direction because of the critic. On generated video, that claim is still verified only by automatic readouts:
- One of them is the training target, and a second (flow) measures the same image quantity.
- They use a sign-only criterion, with no magnitude floor and no bound on uncommanded axes.
- No person has judged a generated rollout's direction.
- The magnitude-aware rate, which needed no new generation, was not added.

The cross-model quality evaluation is more robust than before, but it still rests on instruments with AUC 0.68–0.78 and no operating-point validation. In my reply I said the concessions alone would leave me at the upper edge of 3. Fewer than all of those concessions were delivered, so I stay at 3.

I am not lowering the score either. Nothing in v22 is less sound than v19, and the disclosures are now accurate.

---

## 4. What would still move me up one point

The same item as in my reply, which needs no training and no new generation:

- **A blinded human direction study on existing rollouts.**
  - Use the App. B protocol.
  - Cover Default, No Critic and two baselines, about 20–30 rollouts per command per model.
  - Blind annotators to model and command, and include the diagonals.
  - Report the human-judged control pass rates with CIs next to Tables 1 and 6.

If humans broadly agree with the readouts, I would move to **4**, even without paired fidelity, which would then stay a disclosed limitation.

To accompany it, and to make the evaluation section sound by my standards, I would also expect the cheap rescoring items the defence already offered:
- a magnitude-aware or angular-error control rate next to the sign-only rate;
- sensitivity and specificity with AUC CIs in Table 14;
- relocation against real frames only.

A same-data pose-conditioned run with the identical critic, which the paper now says is possible, would address the significance concern (W5). It could move me further, but it is not required for +1.

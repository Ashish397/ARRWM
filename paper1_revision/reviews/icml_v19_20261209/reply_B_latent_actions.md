# Reviewer B (latent actions): reply to the defence brief

I read the full brief. I checked its numbers against the PDF and looked at the one new piece of evidence it cites: the No Critic GT/FLIP figure at `/home/ashish/ARRWM/aaai/AuthorKit27_extracted/Figures/following_nocritic_by_REALdir.png`. I take each argument on its merits. The earlier-round precedent (D3) tells me what other reviewers thought, but it does not bind me.

## Factual checks on the brief

- **Pi3X count: the brief is right.** Table 6 "Pose n" gives 240 − n = 38, 30, 8, 12, 0, 7, 3 and 32 for the eight released models. That sums to 130, matching Table 7's "Unread." column. The paper's 127 in Sec. 2 is wrong. The brief is also right that 130 is a lower bound, because near-static rollouts with no pose are not counted.
- **Telemetry lag in Sec. 1: the brief is right and I was wrong.** The Sec. 1 sentence on p. 2 already states the 0.4–1.0 s lag and the 12% missing data. I withdraw that clarity point.
- **"<1% vs about 6%": the brief is right.** The abstract already carries the parenthetical "(approximately 6% of training samples after oversampling)". I withdraw W9's first bullet.
- **The No Critic FLIP figure: the brief's description is incomplete.** The figure has eight panels, not four.
  - Forward, Forward-Right and Right are flat at about −0.4 to −0.6 from step 1,000 to 5,000, as the brief says. Forward-Left is also flat, at about −0.15 to −0.25.
  - Three backward-family panels trend upward:
    - Backward-Right FLIP rises from about −0.78 to +0.25–0.5 by step 4,500–5,000.
    - Backward FLIP rises from about −0.95 to around 0, with peaks near +0.6.
    - Backward-Left FLIP ends near +0.65.
  - Left oscillates over the full range.
  - On the Backward ride, GT agreement falls over the same period, from about 0.95 to about 0.35. That pattern fits a growing forward drift better than command following, since FLIP of a backward context is a forward command.
  - So the figure supports "no learning of the command in the dominant forward and turning directions within 5,000 steps". It does not support "flat, not rising" across the board. Proposed wording 2 ("the backward ride is noisy for both") understates this and should be corrected.
  - Provenance (which run produced the figure) is still unconfirmed, as the brief itself notes.
- **"Hidden" (D7, on B W4): the brief mislabels my point.** I did not say the missing magnitude floor was hidden. My review quotes the paper's own disclosure. My point is that the criterion is weak, and disclosing it does not make it stronger.

## Point-by-point

**D1 (critic result is large, compute-matched and scoped to the budget): partly accept.**
- The compute match (862 vs 857 GPU-h) answers my concern about hidden cost.
- The budget qualifiers in the abstract, Sec. 1 and Sec. 5 are there. I accept that the paper claims an effect within the budget.
- The moving-only split (45.3% vs 99.2%) was already cited in my W5.
- The existing FLIP figure answers most of "may just be under-trained" for the forward and turning directions, which make up most of the data.
- It does not show necessity. The backward panels show slow movement, and no CFG run exists.
- W5 drops from major to **minor**, provided the figure goes in with an accurate caption and wording 2 is fixed. Suggested replacement: "...stays negative on the forward, forward-right, right and forward-left rides; on backward-source rides FLIP rises toward or above zero late in training while GT agreement falls, consistent with a growing forward bias rather than command following".
- I still want the magnitude-floor version of the moving-only split (concession 11).

**D2 (the contribution is the shared conditioning/measurement space plus supervision of realised motion, not existence): partly accept.**
- This is a fairer statement of what the paper shows than the abstract's opening, and I would review the paper on that basis.
- The distinction the paper draws between "label-free" tracking and estimated trajectories is not about labels. CoTracker and Pi3X are both frozen, off-the-shelf estimators of motion from video. The real difference is the representation: 2-D image-space PCA versus 3-D pose.
- The shared-space property is not unique to PCA. A pose-conditioned model with a pose teacher would have it too, as D4 itself notes.
- So the general contribution is the latent critic as a differentiable surrogate of a non-differentiable perception readout, regressed onto the conditioning code. Choosing PCA as that readout is one instance, and it is not shown to matter.
- The brief's own LingBot v2 point (pose-conditioned and reverses) confirms that reversal is not unique to this representation.

**D3 (same-data alternatives cannot falsify a sufficiency claim; the v15 precedent): partly accept.**
- *Telemetry:* accept. Given the lag, the missing data and the yaw AUC of 0.901 vs 0.980 (Table 4), it is not a clean oracle, and my phrase "oracle upper bound" was too strong. I withdraw it as a requirement.
- *LAM with a labelled probe:* accept that it brings labels into the setting. Nikulin et al. (ICML 2025), which I checked, reports that LAPO-style latents degrade under distractors without supervision, which supports the paper's reasoning. I withdraw it as a requirement.
- *Pose:* reject as a full answer. The logic is correct for *correctness*: no alternative run can falsify sufficiency. But my W1 concerned *significance*, and the brief accepts that framing. Under D2's narrower contribution, the pose-conditioned, pose-critic run is the experiment that shows whether the critic idea generalises and whether PCA buys anything. It remains the most informative missing experiment. Given the narrowed claims I no longer treat it as close to fatal, but it stays a major significance issue.

**D4 (Eq. 9 requires the same coordinates; "PCA critic, pose conditioning" is incoherent): accept, with a note.**
- Mixing the two would need a learned map, given throttle magnitude r = 0.08.
- My request was the coherent design, pose as both action and teacher. D4 calls that "a different method", but under D2's framing it is the same method with a different readout.
- I accept Proposed wording 1 ("design choice, not a tested advantage", the correct count of 130, full Pi3X coverage of the authors' own variants and of the real windows, and the scale caveat).
- Add one sentence saying the critic construction applies to any readout that returns a value on one-step estimates, and that a pose teacher is untested.

**D5 (circularity): partly accept.**
- Pi3X is never used in training, and Table 7 shows the Sec. 4.4 conclusions survive under Pi3X verdicts. I accept the correction that App. B uses Pi3X translation, not only sign.
- Two things remain: (a) no human has judged direction on generated video, and (b) the criterion has no magnitude floor and no bound on motion along axes that were not commanded.
- (b) is fixable with CPU work (concession 11).
- (a) is the brief's "outside the bounds" item. It needs only annotator time on existing rollouts, with a protocol that already exists.
- W4 stays **moderate** if concession 11 is done, and **major** if neither is done.

**D6 (quality instruments carry no central claim; GT fidelity is not a control test): accept on the instruments, reject on fidelity.**
- The instruments are hedged and the paper does not rank models. W7 drops to **minor**.
- On fidelity, I agree that agreement under ground-truth commands cannot test control. That is why my W3 framed it as *simulator accuracy*, paired with FLIP. The brief concedes it is absent.
- The brief's statement that it "cannot be produced from existing data" is true but beside the point. It needs inference only, roughly the cost of the existing benchmark generations for three models, which is small next to the 7,250 GPU-h already spent.
- Wording 5 correctly states the limitation but does not resolve it. For a paper titled "Controllable World Models", W3 remains **major**.

**D7 (items already in the paper): partly accept.**
- I accept the telemetry-lag and "<1%/6%" points and withdraw them (see above).
- The moving-only split was already acknowledged in my review. My request was the magnitude-floor version.
- I reject the reading of my W4 as a complaint about disclosure (see above).

**Brief Sec. 2, "Reviewer B, second" (usefulness): partly accept.**
- The claim is command following, and Sec. 5 discloses that there is no planning or policy learning.
- App. B's per-location r (throttle 0.56–0.91, yaw 0.24–0.61) partly meets my W2(i). The low yaw end should be stated, not just cited.
- W2 drops to **moderate**. It is a significance limit, not a correctness problem.

**Generality (R10 / my W6): accept narrowing.**
- Narrowing the abstract and Sec. 5 is needed, and the title should follow. "Underlying Egomotion Bases" without "planar" or "rover" over-reaches.
- With the title, abstract and conclusion narrowed, W6 becomes **minor**.

**Related work (concession 14): accept.**
- CityWalker and Hirose et al. 2025 (MBRA/LogoNav, which uses FrodoBots-2K) both exist; I checked them.
- I asked for these to be discussed, not compared against, so the brief's note about MBRA's non-negative velocity head is not needed to justify leaving them out.
- PPGeo and ACO should also be added; the brief omits them.

**Faces and the 127/130 count.** Neither was raised in my review. I agree both are required fixes.

## Which weaknesses stand

| My weakness | After the brief and the proposed concessions |
|---|---|
| W1: existence not new; no in-domain alternative | **Major (significance)**, down from close to fatal. Telemetry and LAM withdrawn as requirements. The pose-conditioned, pose-critic run remains the decisive missing experiment under D2's own framing. |
| W2: usefulness for control | **Moderate**. Scoped and disclosed. Partial calibration evidence exists. |
| W3: no ground-truth-command fidelity or pose error | **Major**. Conceded as absent. Inference-only cost. |
| W4: weak criterion; no human check | **Moderate** with the magnitude-aware rate (conc. 11). **Major** without it. The human study is still the cheapest decisive item. |
| W5: critic necessity | **Minor**, provided the No Critic FLIP figure is added with an accurate description of the backward panels and wording 2 is corrected. |
| W6: generality | **Minor**, provided the title, abstract and conclusion are narrowed. |
| W7: quality instruments | **Minor**. |
| W8: modest novelty | **Moderate**, unchanged. It is clearer under D2's framing, where the novelty is the critic construction. |
| W9: minor points | Reverse "<1%" point withdrawn. The −0.5 extrapolation and the "forcing" naming remain minor. |

## Would the proposed concessions and wording satisfy me?

- **Wording 1:** yes, plus one sentence that the critic construction would apply with a pose teacher but that this is untested.
- **Wording 2:** not as drafted. It must describe the backward-family panels accurately (see D1).
- **Wordings 3 and 4:** yes.
- **Wording 5:** yes as a statement of a limitation, but it does not remove W3.
- **Concessions 1–15:** yes, especially 3, 4, 9, 11 and 15, plus narrowing the title. Concession 15 (PCA stability across city subsets) answers my Q5 directly.

## Score if the concessions are made

**3 (weak reject), at the upper edge. Confidence 4.**

The concessions make the claims accurate. With the No Critic FLIP figure and correct wording, they settle the critic-necessity question within the budget. But they add no evidence on the two open questions that matter most for a world-model paper:
- Is it an accurate simulator under real commands?
- Do people agree that the generated motion follows the command?

Both are cheap: inference only, or annotation only on existing rollouts.

**Revised path to 4.** Having accepted D2 and D3 on telemetry and LAM, I no longer require the pose run for +1. I would move to **4** with the text concessions plus:
1. the ground-truth-command evaluation (LPIPS or DreamSim and Pi3X ATE/RPE against the real continuation, for Default, No Critic and an action-free continuation), and
2. either the blinded human direction study or the magnitude-aware control rate (concession 11) reported next to the sign-only rate.

The pose-teacher run would be needed for a 5.

# Review C: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

Reviewer expertise: how generative video is evaluated (metrics, human studies, statistics, benchmark design).

## 1. Summary

The paper fine-tunes Wan2.1-1.3B with LoRA into an autoregressive world model for a city rover (FrodoBots, 88 h, 11 cities). It uses no recorded actions, telemetry, calibration or camera trajectories. The action space comes from the video itself. CoTracker tracks a 10x10 grid over 0.6 s chunks, and PCA is taken over the stacked displacements. The first two components are tanh-squashed and used as signed throttle and yaw commands; the first eight serve as a motion code (Sec. 3.2, Fig. 1). The same decoder–tracker–PCA pipeline also measures generated video. During training it acts as a frozen teacher on the one-step clean estimate, and a 59M-parameter latent 3D-CNN critic learns online to reproduce it. The generator is then supervised through the frozen critic towards the real chunk's motion code (Sec. 3.3, Eqs. 6–10).

The evaluation is "action forcing". Thirty low-egomotion held-out contexts, 29 of them from cities absent from training, are each continued for 6 s under eight constant compass commands and one no-op command (Sec. 4, App. F.1). Control is scored with a sign test on the training readout, plus a near-stasis rule. It is cross-checked with Farneback flow, Pi3X pose, rover telemetry on real footage (Table 5), and a blinded study of 235 rollouts across four models (Tables 2, 7). Quality is measured with five custom failure detectors, each validated against human labels (Table 17), and they are combined into a "joint pass rate" (Tables 3, 4).

Main empirical claims:
- At equal compute, removing the critic's gradient drops readout control from 98.8% to 14.2% and human-judged control from 63.4% to 9.4% (Table 2).
- People pass every single-axis rollout of the model (35/35) and never see it move against a command.
- People pass the model about as often as minWM and Yume-1.5.
- The joint pass rate is statistically indistinguishable from minWM and Matrix-Game 3.0 and above six other released models. These are offered as reference points, not a ranking (Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

**S1. The evaluation is counterfactual and recognises why that matters.** The GT/FLIP distinction (Sec. 4.1, App. G.1, Figs. 7–10) shows that agreement with observed commands can come from simply continuing the context. The tokens-only and No Critic variants show high GT agreement with negative FLIP agreement. Many action-conditioned world-model papers report only observed-command metrics, so this is a useful methodological contribution in its own right. Fixing the noise per block across commands (seed 1234+b, Sec. 4) makes the command the only input that varies within a context, which is good design.

**S2. The authors take the circularity of the main metric seriously.** The generator is trained towards the CoTracker–PCA readout, and the paper says so. It brings in readouts the critic never trains against:
- Farneback flow and Pi3X pose on every rollout (Table 9);
- blinded, non-author annotators with qualification clips, an exclusion rule, a re-judgement reliability check (κ = 0.84) and Wilson intervals (App. B, Table 7);
- telemetry and human labels on real footage, where direction AUC is at least 0.95 for every readout (Table 5).

**S3. The critic ablation is clean.** No Critic runs the same teacher and trains the same critic. Only λ_act changes, and the cost is matched (862 vs 857 GPU-h, Table 27). The effect is large under every readout and under people: 63.4% [51.8, 73.6] vs 9.4% [4.4, 19.0]. The human difference is +57.9 points with a context-bootstrap interval of [+43.0, +71.5]. The decomposition of No Critic's failures is also informative: 165 of 240 rollouts are near-static, and only 45% of the moving ones pass (Sec. 4.1, Table 18).

**S4. Near-static rollouts count as control failures.** This closes the usual loophole where a model avoids quality failures by not moving. The rule is validated against people (AUC 0.967, App. B), and the paper discloses that it is stricter than people on minWM.

**S5. The statistical reporting is better than typical for the area.**
- Comparisons use a paired context-level bootstrap (App. L.3).
- A 21-setting threshold sensitivity analysis is reported, including a setting where minWM is significantly ahead.
- Each quality test is dropped in turn (Table 29), and an HF reference that leaves out the scored model is also reported (Table 28).
- The authors say plainly that the intervals treat instrument outputs as correct and that each instrument was chosen on the annotations it is reported on (Sec. 4.2).
- Instrument alternatives that were tried and lost are reported (Tables 20–24), including the drop of the HF detector from AUC 0.85 to 0.68 under the deployed reference.

**S6. Several pieces of evidence support the action representation.** Wheel speed and gyro rate are monotone in the PCA coordinates across 1,258 rides (Fig. 3). The throttle coordinate marks 85.7% of sensor-confirmed reversing windows as negative. Backward control is learned from about 1% reverse footage and confirmed by people, flow and pose (App. B, "Backward turns").

### Weaknesses

**W1 (major). The headline numbers are in the metric the model was trained against, and the independent evidence is weaker than the abstract suggests.**

The 98.8% vs 14.2% contrast in the abstract and Sec. 1 is the CoTracker–PCA readout, which the critic distils. The independent human figure for Default is 63.4%. On the human-study subset the readout passes 100% of Default's rollouts and people pass 63.4%, with Cohen's κ = 0.00 between them (Table 7). Every disagreement is a diagonal that the readout passes and people fail (10/36 diagonals pass). On No Critic and Yume-1.5 the readout agrees with people at κ = 0.40 and 0.91 respectively.

So the readout is not just "lenient in the same way for everyone". It disagrees with people most on the model optimised against it. That is the expected signature of Goodhart pressure, though it does not prove it.

Flow and Pi3X do agree with the readout on Default (98.3% and 97.9%). However, Pi3X passes all 71 study rollouts (Table 7). Flow and pose therefore confirm the sign of the yaw component, not its visibility.

**W2 (major). "Diagonals turn by about the commanded amount" uses the wrong reference, and the data indicate sub-additive, left–right asymmetric composition.**

Sec. 4.1 and App. B compare the diagonal turn (0.310–0.523 in readout units) with the commanded 0.354. But on pure turns Default's readout yaw is 0.674–0.685 for a command of 0.5, so its gain is well above 1.

Composition in the sense of Eq. 13 should be judged against the model's own pure-turn response. Undoing the tanh, a 0.5 command maps to about atanh(0.68) ≈ 0.83 raw. Scaling by 1/√2 gives ≈ 0.59 raw, which is ≈ 0.53 after re-squashing. The right diagonals (0.507, 0.523) match this prediction. The left diagonals (0.354 forward-left, 0.310 backward-left) reach only about 60–67% of it.

Two independent readings agree with this:
- Farneback flow puts the diagonal turn at "a third to a half of its pure-turn rate" (App. B). Linear composition would predict about 0.7.
- People pass 1 of 21 left-diagonal rollouts.

The real-footage argument (Table 8) does show that people rarely mark gentle forward turns. But it does not explain why left and right diagonals differ so much under the same model and command norm. The evidence points to partial and asymmetric throttle–yaw composition. The paper should say this directly rather than frame the human result as an artefact of human strictness.

**W3 (major). Magnitude and "scalable" claims have no independent validation.**
- Humans do not score strength in the generated-rollout study (App. B: "strength is not scored").
- The dose–response curves (Fig. 2, Fig. 6, Fig. 17) use only the trained-against readout.
- On real footage, the readout's magnitude correlates only modestly with human strength ratings (r = 0.38 throttle, 0.56 yaw) and barely with Pi3X translation magnitude (r = 0.08 for throttle; Table 5).
- Fig. 2 pools evaluations over the final 1,000 training steps rather than the evaluated step-5,000 checkpoint. Its forward and backward branches use different context distributions (App. F.3).

The claim that the response "grows with command magnitude" (abstract, Sec. 1 contribution 3, Sec. 4.1) is therefore supported only by the metric being optimised. A Pi3X dose–response curve for the step-5,000 Default model, in degrees and in translation, would close this gap. Pi3X is already run on every rollout, so this needs no new generations.

**W4 (major). The joint-pass parity with minWM depends on two instrument choices that both penalise minWM, and the composite has no external validation.**

On three of the five quality tests Default fails more often than minWM (Table 3):

| Test | Default | minWM |
|---|---|---|
| Geometric corruption | 15.8% | 1.2% |
| Relocation | 20.0% | 2.9% |
| HF degradation | 16.2% | 4.2% |

Parity in the joint pass rate comes from two sources:
- **Control.** minWM fails control on 22.5% of rollouts, mostly near-static (53/240, Table 18). Yet people saw motion in all 10 minWM rollouts that the rule flagged (App. B), and minWM's joint pass rate ranges over 39–70% with the near-stasis threshold (L.3).
- **Conjuration.** minWM is flagged on 14.2% of rollouts. This is a bespoke detector validated on 37 enriched videos with 15 positives (Table 17, App. I.4). Dropping it moves Default − minWM to −10.4 points (Table 29).

The individual detectors have AUC 0.68–0.78. Agreement with people on "any visible error" is κ = 0.40 (Sec. 4.2). The composite joint pass rate itself is never compared with a human judgement of overall rollout acceptability.

Given this, the joint pass comparisons in Sec. 4.4 and the six "significantly below" claims are reported as statistically resolved results, while their construct validity has not been shown. The paper's own caveat, "reference points, not a ranking", fits poorly with significance statements against named baselines.

**W5 (minor–major). Several features of the benchmark design limit what the cross-model numbers mean.**
- Only our model is evaluated in its training domain (acknowledged).
- Command mappings for four baselines were written by the authors (App. F.2).
- Turn-matching increments were chosen on four contexts (1, 7, 16, 23) that are also evaluation contexts (Table 13). This is a small form of tuning on the test set, but it affects only the baselines.
- Forward speed is not matched (Sec. 4).
- Contexts were selected as the 32 lowest-egomotion windows (App. F.1). The benchmark therefore mostly tests commanding motion from rest. The claim that the model "follows commands chosen regardless of the context's motion" (Sec. 1) is tested on moving contexts only through the training-time FLIP probe (App. G.1, Fig. 2), and never for the baselines.
- With 30 contexts concentrated in Wuhan and Manila (App. F.1), context-level intervals are about ±15 points (L.3). That is the actual resolution of the benchmark.

**W6 (minor). Several details of the human study should be tightened.**
- The abstract says people pass the model "as often as" minWM and Yume-1.5. The data are 63.4% vs 64.0% vs 66.0%, with intervals about 24 points wide and no equivalence test. "Not distinguishable at this sample size" is the defensible wording. Sec. 4.4 uses that wording for the joint pass rate but the abstract does not.
- The study subsets differ in command mix: Default's 71 rollouts are 35 single-axis and 36 diagonal, while minWM and Yume have 25 of each. Since diagonals drive nearly all failures, the pooled pass rates are not on equal footing. A command-stratified or reweighted comparison is needed.
- Wilson intervals treat rollouts as independent although they share about 28 contexts. Annotator effects (five annotators, one per window) are not modelled.
- Recruitment, compensation and consent of the annotators are not described.

**W7 (minor). The ablation evidence rests on single runs and a missing comparator.**
- Each variant is one seed (App. L.2), so the pca4/pca2/batch-size conclusions are indicative, as the authors note. The critic effect is large enough that this matters less there.
- Neither Default nor No Critic has a classifier-free-guidance branch (Sec. 4.1). It therefore remains open whether the critic is needed specifically, or whether any mechanism that strengthens weak LoRA conditioning would do. Examples are action dropout with CFG, or a larger λ on the AdaLN path.

**W8 (minor). Presentation.** The main text is extremely dense and hedged, and the reader has to track many denominators: 240 vs 71/64/50/50 rollouts, 256 vs 240, 30 vs 32 contexts. Parenthetical clauses such as "(computed; per-diagonal values: Appendix B)" carry key claims. The abstract has more than a dozen numbers. Sec. 4.1's paragraph on human results would read better as a short table of per-command human pass rates for each model. As a result it is hard to tell which claims rest on independent evidence and which rest on the trained-against readout (W1–W3). This is why I rate Presentation as fair.

### Assessment against the criteria

- **Soundness: good.** The core claims hold under independent evidence: label-free control is learnable, backward motion is learned from scarce data, and the critic is necessary. These are human passes on single-axis commands, the human-judged critic effect, and flow/pose checks. The magnitude, composition and joint-quality claims lean on the trained-against readout or on weakly validated instruments.
- **Presentation: fair.** See W8.
- **Significance: good.** Label-free action spaces for real-world world models, plus a counterfactual evaluation protocol, are useful to the field. The scope is one rover domain, two planar axes and 6 s rollouts.
- **Originality: good.** PCA over tracks and reward-style critics both have precedents (Roberts et al. 2009; ControlNet++). Using one pipeline as conditioning input, online latent critic and evaluation readout is a new combination, and the GT/FLIP evaluation framing is a good idea.

## 3. Scores

- Soundness: 3 (good)
- Presentation: 2 (fair)
- Significance: 3 (good)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **Composition relative to the model's own gain (W2).** Can you report Default's diagonal yaw response as a fraction of its own pure-turn response, separately for left and right, under the readout, Farneback flow and Pi3X? Please also comment on the left–right asymmetry (0.31/0.35 vs 0.51/0.52).
   - If all three readouts show left diagonals at roughly 0.6 of the linear prediction, I would want the composition claim restated as partial and asymmetric. That would not change my score by itself.
   - If they show close to linear composition and the shortfall exists only in the readout, my concern would be resolved.

2. **Independent dose–response (W3).** Pi3X already runs on every rollout. Can you show Default's step-5,000 response in Pi3X yaw (degrees) and translation across the five protocol levels, and ideally a sweep of intermediate magnitudes?
   - A monotone Pi3X response would let me accept the "scalable" claim.
   - Without it I would treat magnitude control as unverified and weigh contribution 3 lower.

3. **Validity of the composite (W4).** Has any human judgement of overall rollout acceptability (pass/fail on "a plausible, on-command continuation of this scene") been collected for the joint-pass populations, even on a small subset?
   - If people's overall verdicts track the joint pass rate, the cross-model significance statements become credible.
   - If no such check exists, I would ask that Sec. 4.4 drop significance language against named baselines and keep only the descriptive profile. That change would not lower my score.

4. **Readout leniency on Default (W1).** The control rule scores only sign. What fraction of Default's readout passes, and of each baseline's, survive a minimum-magnitude threshold on every commanded axis (for example 0.1, the no-op threshold, or one calibrated to people's "turning" judgements on real footage)?
   - If Default stays near 99% while baselines drop, the readout and human gap is about human strictness on gentle turns.
   - If Default's diagonal passes collapse, the 98.8% figure overstates control and should not lead the abstract.

5. **Comparator for the critic claim (W7).** Did you train, or can you report, an equal-compute variant with action dropout and classifier-free guidance at sampling and no critic?
   - If it also fails, "the critic is the switch" is well supported.
   - If it recovers much of the control, the contribution becomes "some form of conditioning strengthening is needed", and the critic is one option among several. That would lower my significance rating.

## 5. Limitations

Mostly adequate. Sec. 5 lists the untested axes, platforms, backbones, horizons and same-data pose or latent-action conditioning. The appendix discloses instrument limits, in-sample validation and single seeds. The Impact Statement addresses faces and misuse. Suggestions:
- State explicitly in Sec. 5 that magnitude and composition are validated only by the trained-against readout (W2, W3).
- State that the benchmark contexts are near-static starts (W5).
- Describe annotator recruitment, compensation and consent.

## 6. Overall Recommendation

**4: Weak accept.** The central claims are supported by evidence that does not depend on the training readout: a controllable real-world world model can be trained from unlabelled video, backward control can be learned from about 1% reverse footage, and the critic is what makes control work at equal compute. The evaluation design is more careful and more candid than is typical. The impact is limited by:
- weak independent evidence for magnitude and composition, with signs of asymmetric under-turning on left diagonals;
- a cross-model quality composite of weakly validated detectors whose parity with minWM depends on contested instrument choices;
- a single domain and single seeds.

## 7. Confidence

4: confident, but not absolutely certain. I read the full main text and appendix. I did not check the training code or the videos.

## 8. Ethical Concerns

No ethics flag is warranted. Faces are excluded by manual review and the licence is respected (Impact Statement). The human annotation study should briefly report recruitment, compensation and consent (W6).

## 9. Three Main Reasons for the Recommendation

1. **The core result holds under independent checks.** Blinded people confirm all 35 single-axis rollouts, including backward, and see no motion against the command in 0/321 windows. The critic's effect at matched compute is +57.9 points [+43.0, +71.5] under people and is confirmed by flow and pose (Tables 2, 7, 27).
2. **Magnitude and composition rest mainly on the trained-against readout.** People agree with the readout at κ = 0.00 on Default. Left diagonals under-turn relative to the model's own pure-turn gain, and no independent dose–response is shown (Tables 5, 7; App. B, F.3).
3. **The cross-model joint-pass comparison is weakly grounded.** It combines detectors with AUC 0.68–0.78 that were validated in-sample, has no human validation of the composite, and its parity with minWM moves with the near-stasis and conjuration choices (Tables 17, 29; App. L.3). This limits the evaluation's impact more than its correctness.

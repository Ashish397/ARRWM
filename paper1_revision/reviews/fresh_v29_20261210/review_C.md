# Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

Reviewer expertise: evaluation methodology for generative video (metrics, human studies, statistics, benchmark design).

## 1. Summary

The paper asks whether a video world model can be given usable egomotion control when it is trained only on unlabelled real-world video. The setting is FrodoBots city-rover footage, about 88 hours from eleven cities. Recorded commands and telemetry exist but are held out of training and used only for validation.

The action space comes from the data. CoTracker follows a fixed 10x10 grid over 12-frame chunks, and PCA is applied to the stacked displacement vectors. The first two components, squashed with tanh, act as a throttle and yaw interface (58.2% and 20.2% of variance; Sec. 3.2, Fig. 1). These coordinates are checked against wheel speed, gyro yaw rate and blinded human direction labels on real footage (Fig. 1c,d, Fig. 3, Tables 4-5).

Wan2.1-1.3B with LoRA is trained by flow matching and conditioned on the two coordinates through AdaLN and action tokens. The second idea concerns supervision. The same decoder-tracker-PCA pipeline is a frozen "teacher" that reads the motion in one-step clean estimates of the generator's own samples. A 3D-CNN latent critic is distilled online from that teacher. The generator is then pushed, through the frozen critic, toward the real chunk's 8-D motion code (Eqs. 6-10). This avoids backpropagating through the decoder or tracker.

Evaluation uses "action forcing". Thirty held-out low-egomotion contexts, 29 of them from cities unseen in training, are each continued under eight constant compass commands and one no-op. The rollouts are scored as follows:
- a sign-based control criterion from the same readout, with near-stasis counted as failure;
- cross-checks with Farneback flow, Pi3X pose and a blinded human study of 235 rollouts;
- five quality instruments, each validated against human labels, combined into a "joint pass rate";
- eight released world models as reference points under one protocol.

The main findings:
- Removing the critic's gradient, at matched compute, drops readout control from 98.8% to 14.2%, and the human pass rate from 63.4% to 9.4% (Table 1, Table 6).
- People confirm all 35 judged single-axis rollouts of Default.
- Default's joint pass rate (57.5%) cannot be told apart from minWM's (58.3%) or Matrix-Game 3.0's (54.2%) and is significantly above the other six (Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

**S1. The central causal claim is cleanly isolated and confirmed outside the training loop.** The No Critic ablation differs from Default only in λ_act. No Critic still runs the teacher and trains the critic, so compute is matched (862 vs 857 GPU-h, Table 26).
- The effect is very large under the training readout (98.8% vs 14.2%, Table 8).
- Two readouts the generator never trains against agree: Farneback flow (98.3% vs 16.7%) and Pi3X (97.9% vs 16.2%).
- Blinded humans agree too: 63.4% vs 9.4%, difference +57.9 points, context-bootstrap CI [+43.0, +71.5] (Table 6, App. B).
- The paper separates "the critic induces motion" from "the critic induces correct direction": among No Critic's 75 moving rollouts, only 45.3% pass, against 99.2% for Default's 239 (Sec. 4.1).

This is the strongest result in the paper, and from a measurement standpoint it is convincing.

**S2. Counterfactual evaluation is the right design, and the paper shows why.** The GT-vs-FLIP training-time probe (Sec. 4.1, App. G.1, Figs. 7-12) shows that agreement with observed-motion commands can come from simply continuing the context. No Act Tok and No Critic score well on GT but fail FLIP (Figs. 9, 10). This lesson generalises to evaluating action-conditioned video models, and the benchmark (fixed constant commands that ignore context motion, Sec. 4) builds it in.

**S3. The readout is validated against independent signals before it is used to score generated video.** Table 4 compares the readout, flow, pose, telemetry and three blinded human annotators on 56 one-minute clips. Direction AUCs are at least 0.95, and inter-annotator agreement is reported (Table 5). The reverse-detection rate against wheel speed is reported (85.7%, n = 3,027), and so is per-region consistency.

The paper also identifies a known failure mode of image-space readouts: rotation read as translation during sharp or backward turns (App. B, "Backward turns"). It checks those cases with pose.

**S4. The paper reports results that do not favour it.**
- The human-readout κ for Default is 0.00, and the reason is explained (Table 6).
- Humans see the turn in only 10/36 of Default's diagonal rollouts.
- Default is not distinguishable from minWM or Matrix-Game 3.0 on joint pass rate. The CI is reported and the paper explicitly says this is "not evidence of equivalence" (Sec. 4.4).
- minWM's joint score is shown to be highly sensitive to the near-stasis threshold, 39-70% (App. L.3).
- Instrument AUCs are said to be in-sample (Sec. 4.2).
- Leave-self-out HF references (Table 27) and drop-one-test analyses (Table 28) are provided.

This candour is uncommon and makes the paper easier to trust.

**S5. Each quality instrument is chosen by comparing several candidates against human labels.** Examples are geometry (Table 19), style (Table 20), relocation (Table 21), conjuration backbones (Table 22) and HF (Table 23). This is better practice than adopting a VLM judge or FVD without checking it. The conjuration instrument also has a real-footage negative control (0/32 flagged; App. I.4).

**S6. Test contexts largely come from unseen cities, and the protocol is specified in detail.** The context-selection rule is in App. F.1. Baseline interface mappings, turn-matching calibration and prompt neutralisation are in App. F.2 and Tables 12-14. Resolution and rescoring checks are also in App. F.1. A reader could reproduce the benchmark.

### Weaknesses

**W1 (major). The headline control metric is the training target, and the one fully independent check gives a much weaker picture.**

Default is trained toward the CoTracker-PCA code through the critic (Eq. 9). The headline 98.8% is scored with that same readout under a sign-only rule. The authors know this and add flow and Pi3X, but these do not fully break the circularity:
- Farneback flow measures the same image-space quantity as point tracking. Pixel-level motion patterns optimised to move tracker points would plausibly also move flow.
- Pi3X is a learned geometry model whose response to generated artefacts is itself unvalidated on generated video.

The only check that is fully external is the human study, and there Default passes 63.4% [51.8, 73.6]. This is statistically the same as minWM (64.0%) and Yume-1.5 (66.0%), neither of which trains against the readout (Table 6). Readout-human agreement for Default is 63.4% with κ = 0.00, against κ = 0.91 for Yume-1.5. One reading is that the readout is well calibrated for models it does not supervise and over-credits the one it does: a Goodhart signature.

The authors attribute the whole gap to gentle diagonal turns that people under-mark. The supporting evidence is:
- Pi3X passes all 71;
- flow shows turning at 1/3-1/2 of the pure-turn rate;
- in real footage, labellers mark only 23% of forward chunks with PCA turn 0.35-0.50 (Table 7).

This is plausible, but it is argued rather than measured. The real-footage comparison uses a different task: whole one-minute clips, not 1-s windows (App. B). The per-diagonal human pass rates are also very uneven: back-left 0/12, fwd-left 1/9, fwd-right 3/8, back-right 6/7. That pattern looks more like a direction-specific deficit than a uniform detection floor.

The abstract and Sec. 1 lead with 98.8% vs 14.2% and with "confirm all 35 single-axis rollouts". The composition claim ("combines throttle with steering") is supported in readout units only. The paper does say "in readout units", but a reader skimming the abstract will not see that people confirm the turn component of a diagonal in fewer than a third of cases.

**W2 (major). The control criterion is sign-only, and its magnitude floor is crude and unvalidated.**

A rollout passes if each commanded axis has the right sign and the rollout is not near-static (Sec. 4.1). The criterion has no minimum magnitude and no bound on uncommanded axes (acknowledged). The near-static rule (more than 600 RANSAC-verified ORB matches between the first and 6-s frames, App. H.1/H.4) carries a great deal of weight:
- it decides 165/240 No Critic failures and 53 minWM failures (Table 17);
- minWM's joint pass rate swings from 39% to 70% across ±25% of this threshold (App. L.3).

Yet unlike the five quality instruments, this rule is never checked against human labels, as far as I can find. ORB match counts are also scene-texture dependent; the paper itself excludes two wet-lens contexts because of feature scarcity (App. H.1). The human study already collected "not moving" and "not turning" answers per window (App. B), so the data for this validation appear to exist.

The magnitude claims also rest on readout units alone:
- "response grows with command magnitude" (Fig. 2, Fig. 6, App. F.3);
- the backward gain is weak: in Fig. 2 Default's realised throttle is roughly -0.15 to -0.2 for commands of -0.3 to -0.5.

Table 4 shows the readout's magnitude is only weakly tied to physical magnitude on real footage. Throttle magnitude r = 0.39 against telemetry, 0.38 against human strength and 0.08 against pose. The "scalable" property claimed in Contribution 1 and Sec. 5 is therefore weakly grounded as physical scaling. No flow- or pose-based dose-response curve is given for generated rollouts.

**W3 (major). Every result is conditional on a single noise realisation, and one training seed.**

"One fixed noise sequence (seed(b) = 1234 + b) is reused for every context and command" (Sec. 4; App. F.1). This controls nuisance variation across commands within a context, which is good for paired comparisons. However:
- sampling variance is never estimated;
- all 240 rollouts per model share the same eight noise blocks, so a favourable or unfavourable draw affects every number for that model in a correlated way;
- the context bootstrap (App. L.3) resamples contexts but cannot capture this.

On top of that, each configuration is a single training run (App. L.2). For the No Critic effect, which is enormous, this hardly matters. It does matter for:
- the ablation orderings in Table 3 (e.g. pca4 42.1% vs Batch64 54.6% vs Default 57.5%), which the authors rightly call "indicative";
- the Default-vs-baseline joint comparisons. Baselines use their own released seed handling (App. F.1), so noise is not held fixed across models either.

A modest re-run, say 3-5 noise seeds on the 30 contexts for Default, No Critic, minWM and Matrix-Game 3.0, would show how stable the headline numbers are.

**W4 (minor-major). The quality instruments are weak measures, and the joint pass rate inherits their error without propagating it.**

- Agreement with humans is modest. AUCs are 0.68-0.78 on 97-112 videos with only 13-36 positives, and conjuration F1 is 0.89 on an enriched set of 37 (Table 16).
- The overall any-failure agreement is κ = 0.40 (Sec. 4.2).
- All agreements are in-sample (acknowledged).

Three of the five instruments raise specific concerns:
- **HF.** The deployed family-balanced HF score has the lowest AUC (0.68) of the variants examined. The original analysis reached 0.85 (Table 23). HF is validated only on ablation rollouts and then applied to eight external models with different resolutions and samplers (App. I.5, Table 10).
- **Conjuration.** This instrument decides the Default-vs-minWM comparison: dropping it moves the difference by about 10 points (Table 28). It has three hand-set thresholds (onset ratio 5.0, zoom re-detection 0.50, back-match 0.65; App. H.5). Its design history is described ("only reaches 0.84 AUC at 0.59 precision") and it was refined on a 37-video set whose positives are "drawn from several models". The paper should state whether minWM rollouts were in the development set, and whether thresholds were fixed before the full-fleet run.
- **Relocation and HF are peer-relative.** Scores depend on the panel, which includes HY-World 1.5, a model that is never evaluated (App. H.4). Ablations sit in their own HF reference median, which is why "many of its scores are exactly zero" (Fig. 21).

The bootstrap CIs treat instrument outputs as ground truth (Sec. 4.2). Given these agreement levels, the true uncertainty on joint pass rate differences is materially larger than reported. Table 28 partly addresses this, but it is a robustness check, not an error model. In fairness, no cross-model conclusion rests on a single instrument, and the paper uses the joint rate only for reference-point comparisons. That is why I rate this minor-major rather than major.

**W5 (minor). Cross-model comparisons are confounded, but the paper's language still sometimes reads as a ranking.**

The paper repeatedly says the eight released models are "reference points, not a ranking" (Sec. 4, Table 2 caption). Yet Sec. 4.4 and App. L.3 report that "the other six [are] significantly below" Default, with bootstrap intervals, which in practice is a ranking. The confounds are substantial:
- only Default is scored in its training domain, and style, HF and relocation reward rover appearance (Sec. 4);
- native resolutions differ, from 640x352 to 1280x704 (Table 10);
- context lengths differ, with first generated frame index ranging from 1 to 65 (App. H.2);
- some interface extensions are authored by the paper, such as backward motion for Astra and eight-direction generators for WorldCam and LingBot (App. F.2);
- turn magnitudes for three baselines were calibrated on four contexts that are also evaluation contexts (Table 12).

I would either drop the significance statements against baselines or present them only alongside a statement of what they do and do not license. The human study covers only two of the eight baselines (minWM, Yume-1.5), so six baselines have readout-only control verdicts.

**W6 (minor). The benchmark tests commands from rest, not counterfactual redirection at test time.**

The 30 contexts are selected as the lowest-egomotion windows (App. F.1). The main benchmark therefore asks the model to start moving from near-standstill; it does not ask it to contradict ongoing motion. The stronger test, FLIP against moving contexts, appears only as a training-time probe on held-out windows (Figs. 7-12), with smoothed curves and no per-rollout pass rates or human checks.

The claim that "the model follows commands chosen regardless of the context's motion, which it never sees in training" (Sec. 1) would be better supported by a held-out FLIP benchmark on moving contexts, scored with the same pass rule and a human subset. Horizon is also limited to 6 s (8 chunks), and the commands are constant within a rollout. Command switching mid-rollout, which the autoregressive design is meant to support (Sec. 3.3), is not evaluated.

**W7 (minor). "Critic is necessary" is established only at fixed compute.**

The paper concedes that "if longer training or action guidance closed the gap, the critic would be an efficiency gain rather than a necessity" (Sec. 4.1). The abstract nonetheless says "The critic is the switch". Fig. 9 shows No Critic's FLIP agreement flat or negative through 5k steps, which is suggestive but not conclusive. A cheap test would be classifier-free guidance on the action at inference for No Critic, which needs no retraining.

**W8 (minor). The argument against pose as the teacher is not supported for the paper's own models.**

Sec. 2 argues that pose cannot serve as the critic's teacher because the teacher "must return a result for every clip". But Pi3X returned valid poses for every rollout of all eight of the paper's variants (App. B, Table 9). The unreadable cases are external models. The argument may well hold for early checkpoints, but no early-checkpoint evidence is shown. The paper calls this "design reasoning", which is honest, but the claim should be stated as untested.

**W9 (minor). Stationarity calibration is asymmetric.**

Default receives a calibrated null command a_null (Eq. 5), and baselines receive their untuned zero or identity inputs (App. F.2). Motion words are removed from some baseline prompts but not others (the rule is explained). Also, Default is flagged on 0/32 contexts while real continuations are flagged on 6%. This suggests the no-op threshold of 0.1 squashed units sits near the noise floor. A model that is "stiller than reality" passes trivially, and the Still column of Table 25 (88% for Default) suggests near-frozen scenes. The paper says a correct no-op "holds the viewpoint without freezing independent scene dynamics" (App. K.1), but nothing measures whether scene dynamics persist.

**W10 (minor, presentation).** The paper is very dense:
- The abstract is long and packed with numbers. It mixes readout and human rates, so the relation between 98.8% and 63.4% is hard to follow.
- Many key results exist only in the appendix and are reached through long chains of cross-references.
- Fig. 2 is hard to read at print size.
- Terminology varies between sections, e.g. "readout", "teacher", "CoTracker-PCA" and "T8" for related objects.

The writing is careful and precise, but the main text would benefit from one clear table that puts readout, flow, pose and human pass rates side by side for Default and No Critic, single-axis and diagonal separately.

### Ratings justification

- **Soundness.** The central existence claim and the critic ablation are well supported with external checks. W1-W3 limit how far the readout-based composition and scaling claims, and the cross-model statistics, can be trusted.
- **Presentation.** Precise and honest, but dense.
- **Significance.** A label-free route to controllable real-world world models, and a reusable evaluation practice (counterfactual forcing plus multi-readout checks). It is limited to planar egomotion on one rover dataset, a 1.3B backbone and 6-s rollouts (Sec. 5).
- **Originality.** Flow-subspace egomotion (Roberts et al., 2009) and perception-consistency rewards (ControlNet++) are known. Using the recovered basis both as the action interface and as the target of an online distilled latent critic is a new and coherent combination.

## 3. Ratings

- **Soundness:** 3 (good)
- **Presentation:** 3 (good)
- **Significance:** 3 (good)
- **Originality:** 3 (good)

## 4. Key Questions for Authors

1. **Human detectability of gentle diagonal turns (W1).** Could you run the exact 1-s-window human protocol of App. B on real FrodoBots footage with PCA turn 0.30-0.52 during forward or backward travel, matched to Default's diagonal readout values? Please also give per-diagonal results for back-left vs back-right.
   - If people mark such real turns at rates similar to their 10/36 for Default, I would accept the "gentle, not missing" explanation and raise soundness.
   - If people mark real turns of that size much more often than Default's, or if the back-left 0/12 persists while real back-left turns are detected, the composition claim should be restricted to "in readout units" throughout, including the abstract.

2. **Validating the near-stasis rule (W2).** The human study recorded "not moving / not turning" answers. How well does the 600-ORB-inlier near-static rule agree with those answers, e.g. AUC on the 235 rollouts? Is there a human-validated magnitude floor that could replace sign-only passing?
   - Good agreement would substantially strengthen the control metric and the minWM comparison.
   - Poor agreement would make me discount the joint pass rates further, since minWM's ranges over 39-70% with this threshold.

3. **Sampling-noise variance (W3).** How much do Default's control failure (1.2%), No Critic's (85.8%) and Default's joint pass rate (57.5%) change across, say, 3-5 alternative noise sequences on the same 30 contexts?
   - Small variation would confirm the headline numbers.
   - Large variation in the joint rate would mean the Default-vs-baseline intervals in Sec. 4.4/L.3 are too narrow and should be widened or dropped.

4. **Conjuration instrument development (W4).** Were minWM rollouts in the set used to design and tune the conjuration rule and its three thresholds (App. H.5, Table 22)? Were the thresholds frozen before the 3,840-rollout deployment?
   - If minWM data informed the design, the 14.2% vs 0.2% contrast needs a held-out validation on fresh minWM rollouts.
   - That matters because conjuration is the test that moves Default-vs-minWM by about 10 points (Table 28).

5. **Test-time counterfactual redirection (W6/W7).** Can you report a held-out FLIP benchmark on moving contexts, with per-rollout pass rates and a small human subset, and also No Critic with action classifier-free guidance at inference?
   - Strong FLIP passes for Default would directly support "follows commands chosen regardless of the context's motion".
   - If No Critic plus guidance recovers much of the gap, the critic claim should be reframed as an efficiency result. I would view that as a narrower but still valuable contribution.

## 5. Limitations

Mostly adequate. Sec. 5 is commendably explicit about what is untested: lateral motion and pitch, other platforms and backbones, scenes dominated by independently moving objects, horizons beyond 6 s, fidelity against real continuations, same-data pose or latent-action conditioning, a reverse-oversampling ablation, single training runs and sign-only scoring. The Impact Statement addresses consent and visibility of people in the footage, with faces excluded by manual review, and misuse.

Constructive additions:
- State in Sec. 5 that the headline control rate is measured by the training target. Also state that the fully external (human) pass rate is about 63% and matches non-readout-trained baselines.
- Note that all results are conditional on one fixed noise sequence.
- Note that the near-stasis rule is unvalidated against people.
- Note that the bootstrap intervals exclude both instrument error and sampling-noise variance.

## 6. Overall Recommendation

**4: Weak accept.** The paper is technically solid for its scoped claim: label-free planar egomotion control is achievable, and the measurement-critic is what makes it work at fixed compute. Its impact is limited by a single domain, and some secondary claims (composition, scaling) are mainly supported by a readout the model was trained against.

## 7. Confidence

**4.** I am confident in my assessment of the evaluation methodology and statistics. I am less certain about how the training details compare with the very latest world-model work.

## 8. Ethical concerns

No flag needed. The data are public CC BY-SA street footage containing members of the public, and the paper says faces were excluded from figures and evaluation material by manual review (Impact Statement). Annotators were non-authors. The paper does not mention compensation or consent procedures, and a brief note on these would be good practice, but I see nothing that warrants an ethics review.

## 9. Three main reasons for the recommendation

1. **The critic ablation is convincing.** At matched compute, removing the critic's gradient drops sign-correct control from 98.8% to 14.2%. Flow and pose readouts and blinded humans (63.4% vs 9.4%, CI [+43.0, +71.5]) confirm the drop, and counterfactual FLIP probes show the critic gives direction, not just motion. This establishes the paper's central claim.
2. **The evaluation is careful and honest.** The readout is validated against telemetry and humans, the quality instruments are chosen against human labels, and unfavourable results are reported openly: indistinguishable from minWM, κ = 0.00 on diagonals, threshold sensitivity. This makes the work trustworthy and its methodology reusable.
3. **Three measurement weaknesses keep it from a clear accept.** First, the headline metric is the training target, and the only fully external check gives Default a 63.4% human pass rate, no better than baselines that do not train against the readout; diagonal turns are mostly not seen by people. Second, the sign-only criterion depends on an unvalidated near-stasis rule. Third, every number rests on one noise draw and one training seed, and the quality instruments are only modestly reliable (AUC 0.68-0.78). The composition, scaling and cross-model claims are therefore less secure than the existence claim.

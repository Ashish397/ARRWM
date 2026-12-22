# Review C: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

Reviewer expertise: evaluation methodology for generative video (metrics, human studies, statistics, benchmark design).

## 1. Summary

The paper trains an action-conditioned video world model (Wan2.1-T2V-1.3B with LoRA, AdaLN and action-token conditioning) on about 88 hours of FrodoBots city-rover video. It uses no recorded actions, telemetry, calibration or camera trajectories. The action space comes from the data itself. CoTracker tracks a fixed 10x10 grid over 0.6 s chunks, PCA is fitted on the stacked displacements, and the two leading components (58.2% and 20.2% of variance) are tanh-squashed into signed "throttle" and "yaw" coordinates (Sec. 3.2, Fig. 1). The same frozen decoder-tracker-PCA pipeline is applied to the generator's one-step clean estimate during training. A 59M-parameter 3D-CNN critic is trained online to predict that measurement from the latent, and the generator is then supervised through the frozen critic toward the chunk's own PCA code (Eqs. 6-10). No gradient passes through the decoder or tracker, and nothing runs at inference.

The central argument is that under teacher forcing a conditional generator can lower its loss by copying the context's motion, and the critic is what turns copying into control. The main evidence is an ablation at equal compute (No Critic, lambda_act = 0; Table 28). The evaluation protocol, "action forcing", starts 30 low-egomotion, mostly unseen-city contexts from rest and continues each under eight fixed compass commands plus a no-op. A rollout passes control if every commanded axis has the right sign and the rollout is not near-static (ORB-RANSAC rule). Generation quality is scored with five automatic instruments: DINOv2 style drift, a Qwen3-VL geometry probe, ORB relocation, RT-DETR conjuration and Laplacian HF loss (Table 18). A "joint pass rate" combines control with all five. The model is compared against eight released world models through authored interface mappings (App. F.2). Control is cross-checked with Farneback flow, Pi3X pose and a blinded five-annotator human study (App. B, Tables 3, 8, 10, 11).

Contributions as I read them: (i) an online latent critic that supervises rendered motion in the units of the command; (ii) a training-free, signed, interpretable egomotion action space from tracked-pixel PCA; (iii) a counterfactual evaluation protocol plus an instrument suite for label-free scoring of controllability and quality.

## 2. Strengths and Weaknesses

### Strengths

S1. **The critic ablation is clean and the effect is large.** Default and No Critic run the same teacher and critic at matching GPU-hours (862 vs 857, Table 28). The only change is lambda_act. Control failure goes from 1.2% to 85.8% (Table 2). Every readout agrees: PCA 98.8 vs 14.2, flow 98.3 vs 16.7, pose 97.9 vs 16.2 (Table 3). People agree as well: 35/35 vs 5/32 single-axis, +57.9 points [43.0, 71.5] under a context bootstrap (Sec. 4.1, App. B). The training-time GT vs FLIP curves (Figs. 7-9) show the mechanism directly. Under No Critic, observed-command agreement stays positive while sign-flipped agreement stays negative. The model continues the context. This is the right diagnostic for the copycat claim, and it is more convincing than any end metric alone.

S2. **The benchmark is designed to separate control from copying.** Starting from rest means a copier stays still and fails (Sec. 4, p. 6). One fixed noise sequence per context makes the command the only input that varies across a context's eight rollouts. 29 of 30 scored contexts come from cities absent from training (App. F.1). Two wet-lens contexts are excluded uniformly for every model, with a stated reason (App. H.1).

S3. **The control readout is validated on real footage before it is used on generated video.** CoTracker-PCA is compared with blinded human labels and telemetry on 56 one-minute clips. Direction AUCs are at least 0.95 on both axes (Table 6). Signed telemetry correlations are reported across nine location groups, with inter-annotator agreement in Table 7. The paper also measures the limits of recorded commands (0.4-1.0 s lag, about 12% missing; p. 1, App. B), which motivates the label-free readout.

S4. **The reporting is unusually candid.** Each limitation below is stated somewhere in the paper:
- Default is not separable from minWM or Matrix-Game 3.0 on the joint pass rate (Sec. 4.4, Tables 29-30).
- Human pass rates are indistinguishable across Default, minWM and Yume (63.4/64.0/66.0, Table 3).
- The quality instruments were chosen on the labels they are reported on (p. 8, "in-sample").
- Bootstrap intervals exclude seed variation and multiplicity (App. L.2-L.3).
- The no-op comparison gives baselines an authored zero input (App. F.2).
- Baselines are "reference points, not a ranking" (Table 4 caption).

The threshold-sensitivity sweep (21 settings), the leave-self-out HF reference (Table 29) and the drop-one-test analysis (Table 30) are good practice for composite metrics.

S5. **The failure-mode decomposition is useful to the community.** Tables 4, 27 and 31 and Figs. 18-20 show that baselines fail in different ways. Matrix-Game 2.0 fails on geometry, Astra and WorldCam on relocation plus control, and minWM on near-stasis plus conjuration. Every instrument has visual examples of both hits and misses (Figs. 23-30). The released per-input HF tables and ORB descriptors (App. H) make the quality reference reproducible.

S6. **Originality.** Supervising the generator in its own command space through an online latent critic sits between ControlNet++/differentiable-reward fine-tuning and latent-action models (Sec. 2). Using a non-differentiable tracker as the teacher, plus a signed PCA action space with a calibrated null (Eq. 5), is a simple and well-motivated combination that I have not seen before.

### Weaknesses

W1 (major). **The headline control numbers come from the training signal, and the independent checks do not confirm the cross-model advantage.** The benchmark readout is the same frozen CoTracker-PCA teacher the generator was optimised against (Eq. 6, Sec. 4.1). This invites Goodhart effects. Flow and Pi3X agreeing (Table 10) reduces the concern for sign. Flow, however, is another image-motion measurement close to point tracking, and pose is the only geometric check. The decisive independent check is the human study, which shows the following (Table 8):

- **Default:** readout passes 100% of the study rollouts; people pass 63.4% [51.8, 73.6]. Agreement is 63.4%, kappa 0.00.
- **Diagonals:** people pass 10 of 36. On left diagonals people pass 1 of 21 (p. 7, App. B).
- **minWM:** readout 80.0%, people 64.0%.
- **Yume-1.5:** readout 66%, people 66.0%.

So the readout gap between Default and minWM (control failure 1.2% vs 22.5%, Table 2) does not appear in human judgement at the available sample size. The paper explains the diagonal disagreement as small turns being hard to see during travel (Table 9). That is plausible. But it means the claim "steering combines with throttle" rests on Pi3X alone, and Pi3X shows left diagonals turning only 0.34 as far as a pure left turn against a commanded 0.71 (Table 1). The abstract's "97.9% of rollouts under camera pose" and "blinded annotators confirm 35 of 35 single-axis rollouts" are both accurate. Together, however, they give a stronger impression of human-validated control than the diagonal results (10/36) support.

W2 (major). **The control criterion is sign-only, so magnitude failures pass.** A rollout passes if each commanded axis moves with the right sign and the rollout is not near-static (Sec. 4.1). Under-responsive diagonals pass, and so does any small yaw of the right sign. Under-steering of the left diagonals (17-18 degrees over six seconds vs 53 for a pure left turn, Table 1) counts as full success. This lenience helps all models, but not equally. Baselines whose interfaces expose different magnitudes are only partly matched: turn-matching covers three of them, forward speed is never matched (Sec. 4, App. F.2), and native resolutions differ (Table 12). The response curves (Fig. 17, App. F.3) show magnitude but are explicitly "not compared across models". The paper needs a magnitude-aware criterion to support its compositional claims. Examples: a minimum realised turn per command under pose, or the realised-to-commanded ratio with an interval.

W3 (major). **The quality instruments are weakly validated, and their errors do not enter the reported uncertainty.** Instrument AUCs range from 0.68 (HF) to 0.78 (geometry), with conjuration at F1 0.89 on an enriched set (Table 18). Positive counts are small: 13 (HF), 15 (conjuration), 18 (relocation), 20 (style) and 36 (geometry). Agreement is in-sample (p. 8), and the any-error agreement is kappa 0.40. Three further problems:

- The HF instrument was re-referenced. The "original analysis" had AUC 0.85, but the deployed family-balanced reference has 0.68 (Table 25). The deployed version is the least validated, and the rationale for the switch (fairness across panel members) is a design choice made after seeing labels.
- The conjuration F1 of 0.89 is measured at roughly 40% prevalence (15/37). Deployed prevalence is about 1.1% (App. I.4), so precision at deployment is unknown. The paper itself notes that low specificity dominates at low base rates.
- The context bootstrap treats each instrument verdict as ground truth (p. 8, App. L.3).

With per-instrument error rates this large, the stated Default-minus-baseline differences ignore measurement error. That includes the six "significant" gaps behind the abstract's claim, although their size (+25 to +55 points, App. L.3) probably survives. A misclassification-aware estimate is needed, for example a Rogan-Gladen style correction using the validation confusion matrices, or a bootstrap over the validation labels as well as over contexts.

W4 (major). **There is no direct human quality judgement, and the composite lacks a standard anchor.** People judge only control (App. B). Quality is entirely instrument-based. A blinded human quality rating or pairwise preference on a subset of the 240 rollouts per model would be far more persuasive than a composite of five modest-AUC detectors. It would take few annotations: Default vs minWM vs Matrix-Game 3.0, 30 contexts, paired. I accept the argument that FVD cannot score counterfactual rollouts (Sec. 4.2). But at least one standard distributional metric could be reported in a setting with ground truth: observed-command continuation of held-out moving windows. This would place the model relative to its own backbone and relative to No Critic on conventional fidelity, and readers would then have a familiar point of comparison.

W5 (minor). **The human study is underpowered and its statistics ignore clustering.**
- n is 50-71 rollouts per model (Table 8), so the intervals are about +/-11 points. The paper concedes that Default, minWM and Yume are indistinguishable.
- Wilson intervals treat rollouts as independent, but rollouts are clustered within 30 contexts, so a cluster bootstrap would be appropriate (it is used for Default minus No Critic only).
- Matrix-Game 3.0, the other model statistically tied with Default on the joint rate, is not in the human study.
- The window protocol drives the diagonal result. Each annotator saw three 1-s windows, each judged by a different person. A small turn spread over six seconds is, by design, hard to see in 1 s of forward travel. Judging the whole 6-s clip, or showing first and last frames, would test composition more fairly.

W6 (minor). **Sampling variance is not measured, and the threshold choices interact with the closest comparisons.**
- Each context-command pair is sampled with a single noise seed (App. F.1), and each model is a single training run (App. L.2). Intervals therefore capture context variation only. This is fine for Default vs No Critic. For the 0.8-3.3-point comparisons with minWM and Matrix-Game 3.0, and for the ablations (Table 5, e.g. pca4 at 42.1 vs Default at 57.5), sampling-seed variance could dominate.
- minWM's joint rate swings from 39% to 70% under +/-25% changes of the near-stasis threshold (App. L.3). The 600-inlier rule was not chosen on held-out data. AUC 0.967 against people is reported, but it was measured on the study rollouts.

W7 (minor). **The baseline protocol leaves residual confounds.**
- The interface mappings are authored by the authors (App. F.2), including backward and diagonal sequences that some releases never exercised.
- Turn-matching increments were calibrated on four contexts that are also evaluation contexts (App. F.2, "Turn matching").
- Text-prompt neutralisation is applied to no-op rollouts only (p. 23).
- Baselines are out of domain on FrodoBots footage while ours is in domain (Table 4 caption).

The paper discloses all of this. Even so, the abstract's "places six other released world models significantly below it" reads as a ranking, which Table 4 explicitly disclaims. The abstract should carry the in-domain caveat.

W8 (minor). **Presentation.** The main text is very dense, with heavy forward referencing into a 40-page appendix. Several central facts live only in the appendix: the sign-only pass rule's consequences, the human-readout disagreement, and the in-sample validation. Some phrasing is opaque on first read, for example "supervises the motion a generator renders, in the units of its command" (abstract). Table 4 mixes peer-relative (HF, relocation) and absolute columns. Figures 31 and 32 are very small. A compact "evaluation card" in the main text would help: per instrument, the validation n, positives, AUC, whether it is in-sample, and the threshold source.

### Ratings justification

- **Soundness (3):** the core causal claim (critic vs no critic) is strongly supported by four independent measurements. The cross-model and compositional claims rest mainly on the training readout and on modestly validated quality instruments (W1-W3).
- **Presentation (2):** the text is accurate and honest but compressed to the point that a reader must assemble key caveats from the appendix (W8).
- **Significance (3):** label-free control from unlabelled real-world video is useful, and the evaluation suite is a contribution in itself. Scope is one rover dataset, two planar axes, 6-s horizons and low-egomotion starts (Sec. 5).
- **Originality (3):** see S6.

## 3. Ratings

- Soundness: 3 (good)
- Presentation: 2 (fair)
- Significance: 3 (good)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **Can a powered, paired human comparison confirm the control advantage over minWM and Matrix-Game 3.0?** I mean the same contexts and commands across models, whole-clip viewing, single-axis and diagonal commands reported separately, and a cluster bootstrap over contexts. If people find Default significantly better than minWM on single-axis and/or diagonal control, my concern in W1 is resolved and I would raise Soundness. If people still cannot separate them, the cross-model control claims should be restricted to "readout-measured" throughout, abstract included.

2. **Does Default still pass when a minimum realised magnitude is required?** For example, require Pi3X yaw of at least 15 degrees on turn commands and at least half of the pure-turn yaw on diagonals, or report realised-to-commanded ratios with intervals. Strong results would make the composition claim credible. A collapse of left-diagonal passes would show that "steering combines with throttle" needs qualification (W2).

3. **How large are the joint-pass differences once instrument error is accounted for?** Please re-estimate Default minus each baseline using the validation confusion matrices, or a bootstrap over validation labels. Please also report AUC on a held-out labelled set not used to choose instruments or thresholds, and show results under the original HF reference (AUC 0.85, Table 25). If the six "significant" gaps survive, the abstract claim is fine. If some do not, it should be softened (W3).

4. **Can you add a small blinded human quality rating (or pairwise preference) for Default, minWM and Matrix-Game 3.0?** Also, how does Default compare with No Critic and the base Wan2.1 model on a standard fidelity metric for observed-command continuations of held-out moving windows? Agreement with the joint pass rate would substantially strengthen Sec. 4.2. Disagreement would mean the composite is not measuring what people care about (W4).

5. **How much does sampling-seed variance move the close comparisons?** For example, 3 noise seeds per context-command for Default, minWM and Matrix-Game 3.0, and for the ablations in Table 5. If sampling variance is comparable to the 1-15-point gaps, those rows should be presented as ties (W6).

## 5. Limitations

Mostly adequate. Sec. 5 states the domain scope (planar egomotion, one rover dataset, one backbone, six-second horizon), and the Impact Statement addresses faces (excluded by manual review) and misuse. I suggest stating the evaluation limitations in the main-text Limitations paragraph rather than only in the appendix:
- The control readout is the training teacher.
- The control criterion is sign-only.
- People and the readout disagree on diagonals (10/36 human pass).
- The quality instruments have AUC 0.68-0.78 and were validated in-sample.
- Contexts are restricted to low-egomotion starts.
- Baselines are scored out of domain through authored interface mappings.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4.** I am confident in the evaluation and statistics assessment. I am less certain about the training details of the baselines.

## 8. Ethical Concerns

None warranting a flag. The data is CC BY-SA street video, and windows with visible faces were excluded by manual review (Impact Statement).

## 9. Three main reasons for the recommendation

1. **For:** the critic ablation is clean, compute-matched and confirmed by four independent measurements: readout, flow, pose and blinded people (Tables 2, 3, 10; Figs. 7-9). It convincingly shows that a pixel-measured command alone does not yield control, and that supervising the rendered motion does.
2. **Against:** the cross-model and compositional control claims rest on the training readout with a sign-only criterion. People cannot separate Default from minWM or Yume, and they pass only 10/36 of Default's diagonals (Tables 1, 8).
3. **Against:** quality is scored only by five modest-AUC (0.68-0.78), in-sample-validated instruments whose errors are not propagated into the reported intervals, and there is no direct human quality judgement (Tables 18, 25; Sec. 4.2-4.4). The joint-pass conclusions are therefore weaker than the clean statistical presentation suggests, although the paper reports these caveats candidly.

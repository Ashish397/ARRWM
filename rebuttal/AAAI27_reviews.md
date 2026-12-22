# AAAI-27 Submission 40129 — Action Forcing: reviews (saved 2026-10-24)

Under-review main paper: `~/Downloads/40129_Action_Forcing_Training_under_review.pdf`
(29 Jul; source `~/Documents/ActForcing/AnonymousSubmission2027.tex`).
Supplementary the reviewers cite (I.3 / Table 16, No-Critic 77.3% / 17.2%): appendices of
`~/ARRWM/aaai/ActForcing_extracted/AnonymousSubmission2027.tex` (15 Aug) — inferred from the
citations; confirm with the uploaded supplementary PDF.
Post-submission revision (NOT what reviewers saw): `~/Downloads/ActionForcing.tex` (24 Sep),
`~/Downloads/ActionForcing.pdf` (18 Oct, 36 pp), `~/Downloads/ActionForcing_updated.zip`.
Rebuttal analyses: `~/ARRWM/rebuttal/analysis/` (A_summary.md, *_results.json).

| Reviewer | Rating | Confidence | Posted |
|---|---|---|---|
| ruK1 | 5 (marginally below) | 4 | 20 Oct 2026 |
| cUmd | 4 (reject) | 5 | 19 Oct 2026 |
| 6tm1 | 5 (marginally below) | 3 | 14 Oct 2026 |
| GnTf | 5 (marginally below) | 3 | 31 Aug 2026 |
| bxvi | 6 (marginally above) | 5 | 28 Aug 2026 |

Note: some math symbols were lost when the reviews were copied from OpenReview
(e.g. in GnTf's critic-input point, the symbols for the critic, the action, and the
oversampling factor are blank). Text below is otherwise verbatim.

---

## Reviewer ruK1 — Rating 5, Confidence 4

**Title:** The recovered action space and critic ablation are useful, but independent validation and downstream-task evidence are missing

**Paper Summary:**
The paper tracks a 10x10 grid in FrodoBots videos and uses the first two PCA components of the resulting displacement fields as longitudinal and yaw actions. An online critic distills motion targets from the frozen decoder-CoTracker-PCA pipeline into a Wan2.1-based generator. The model is fine-tuned on about 88 hours of video without using recorded action labels. The proposed action-forcing evaluation tests eight directions and a no-op over six-second rollouts, together with several video-quality failures.

**Strengths:**
Recovering a signed, scalable, and composable action space from ordinary video is a clear and interesting idea. The sign-reversed FLIP test asks the model to move opposite to the motion in the context, which helps distinguish natural continuation from a response to the requested action (Figure 2).
The critic ablation is strong. Removing the critic raises the control-failure rate from 0.4% to 77.3% and lowers the legitimate-rollout rate from 73.0% to 17.2% (supplementary Section I.3/Table 16). This directly supports the claim that the critic is needed to connect the requested action to the generated motion. The quality evaluation also checks several distinct failure modes.

**Weaknesses:**
The connection between PCA actions and physical motion lacks an independent check. CoTracker-PCA produces the training actions and critic targets, and the same method later measures the motion in generated videos (Section 4.1). Comparing commands and outputs in one coordinate system is reasonable, but it directly establishes only that the generated visual motion follows the PCA command. It does not show that the same command consistently corresponds to the rover's physical motion. Visual odometry, another tracker, or blinded human judgments would provide a useful cross-check.

The reported model comparison has limited control over experimental conditions. The paper selects an approximately 88-hour FrodoBots-2K subset, 32 test contexts, commands, and evaluation measures. There is no independent leaderboard or third-party result under the same setup. The external models also differ in training data, resolution, and control interface, and the commands must be translated separately for each model (supplementary Sections D.1-D.2). The reported 73% result therefore shows that this model performs best under the paper's test setup, but it does not establish a general SOTA result. A stronger comparison would hold Wan2.1, FrodoBots data, and training compute fixed while comparing recorded-action and latent-action supervision. Testing the method on another backbone would separately examine portability.

The real action interface and downstream value are not demonstrated. The experiments show that PCA commands alter CoTracker motion in six-second videos while preserving generation quality. They do not provide a mapping to rover control values or results for navigation, planning, policy learning, or closed-loop control. Equation (7) in Section 3.3 states that image displacement for the same egomotion depends on depth, perspective, camera pose, and occlusion. The evidence therefore supports short-horizon controllable generation in the FrodoBots domain, but not yet a generally executable world-model action. Lateral motion, pitch, other cameras, and other robots are also untested.

**Justification of Recommendation:**
The FLIP test and No-Critic ablation provide strong evidence that the model follows PCA commands in FrodoBots videos. However, the relation to real control, the advantage over other action-supervision methods under matched conditions, and usefulness for navigation or closed-loop control are not established. These gaps limit the paper's broader application claim. I therefore rate it at the boundary, leaning weak reject.

**Specific Points of Feedback for Rebuttal:**
1. Do PCA direction, magnitude, and model rankings remain consistent under visual odometry, another tracker, or blinded human evaluation?
2. With Wan2.1, FrodoBots data, and training compute fixed, how does the method compare with recorded-action and latent-action baselines? Does it remain effective with another backbone?
3. How are PCA actions mapped to real rover controls? Are navigation, planning, or closed-loop results available, and how do control and geometry behave beyond six seconds?

---

## Reviewer cUmd — Rating 4, Confidence 5

**Title:** Official Review of Action Forcing

**Paper Summary:**
Training without action annotations can make it easier to scale up controllable world models. The paper trains a controllable video world model on 88 hours of FrodoBots rover footage without using the recorded control commands. It tracks points with CoTracker3 and applies principal component analysis (PCA) to their displacements. The first two components provide forward/backward and turning commands. A small motion predictor, called the latent critic, learns to estimate these movements from the model's internal video representation and supplies a training loss for Wan2.1-1.3B. The experiments test eight movement directions and a stop command. Under the proposed evaluation, 73% of the default model's videos pass both control and quality checks, compared with 59% for minWM, the strongest baseline on this combined measure.

**Strengths:**
A simple and useful action representation. The method uses a pretrained point tracker and a fitted PCA basis, without learning a separate action encoder. The resulting commands have understandable directions and strengths. Section 3.3 also explains how to calculate the command for zero camera motion, since the PCA origin itself represents average motion rather than rest.

The critic ablation supports the training method. Removing the critic raises the control-failure rate from 0.4% to 77.3% and reduces the proportion passing all checks from 73.0% to 17.2% (Table 16). The sign-reversed command test, called FLIP, also helps distinguish following a command from simply continuing the motion in the input video (Figs. 7, 9 and 29). Together, these results support the critic's role in learning control under this training setup.

The evaluation tests meaningful failure cases. The paper tests reverse motion, combinations of translation and turning, and a stationary camera with moving scene content. These tests reveal problems that video appearance alone would miss. Appendix D documents the baseline command mappings, and Appendix G compares the five quality detectors with human annotations.

**Weaknesses:**
W1. The action-following evaluation needs independent validation. The paper lists a reference-free action-forcing evaluation as its third contribution, but Section 4.1 measures control with the same CoTracker–PCA readout used for training supervision. Applying a fixed, shared readout is useful, yet does not establish its validity across models. Appendix G validates five quality detectors, not this action-following readout. Relevant alternatives include WorldRoamBench's action-recovery accuracy (§3.2) and WBench's trajectory-based NavScore (Appendix C.4.1); neither requires a paired ground-truth video. The paper does not compare with these approaches or report independent validation of its cross-model action judgments. Section 4.1 argues that camera estimators struggle with deformed scenes and compound motion, but does not quantify that limitation or establish the reliability of its own readout in those cases. The released SIFT measurements make this concern concrete: for Yume's backward-right command, 21 of 32 videos show image contraction, while only 1 has a negative PCA throttle value. Contraction is an imperfect proxy, especially during turns, so this disagreement does not establish which measurement is correct. Comparing the methods on a small sample of existing rollouts, with blinded human judgments where needed, would strengthen both the backward-control comparison and the evaluation contribution.

W2. The scene-change score depends on which models are included. Appendix F.4 judges a video as remaining in the original scene if its last frame matches either a real reference frame or another model's generated frame. The comparison set includes six external models and seven variants of the proposed model. This allows a generated frame to pass without matching the real scene; similar errors across related variants could therefore go undetected. The supplied results do not show how often this happens or whether it changes the ranking. Since this score contributes to the 73% versus 59% combined result, a check using the existing frames, with the additional variants removed, would help assess how much that comparison depends on this choice.

W3. The related work does not clearly establish what is new. Section 2 contrasts the proposed method with prior systems that use supplied control labels, without discussing how some of those labels are estimated from video. Yume (2025), Sections 4.1–4.2 converts camera trajectories estimated with MegaSaM into discrete commands; Yume-1.5, Section 3.1 uses this procedure for its real-world data. GEM (CVPR 2025), Section 4 estimates trajectories using depth and visual SLAM. The paper should explain the specific benefit of its PCA commands and critic relative to these approaches. Its baselines differ in training data and architecture, so their results cannot isolate the benefit of PCA. Sections 4.2 and 4.4 already acknowledge the data difference; the abstract and discussion should be equally careful.

W4. Recent action-conditioned world models are missing from the comparison. The six baselines include Matrix-Game 2.0 but omit LingBot-World and Matrix-Game 3.0, whose public releases preceded the submission deadline by several months. LingBot-World explicitly covers backward navigation and stationary observation, making it particularly relevant to the central claims. ABot-World-0 and LingBot-World v2 are also relevant, although their July releases were close to the deadline. The paper should explain baseline selection and assess representative available checkpoints under the same protocol, or narrow its comparative claims. Comparisons should account for training domains and interfaces; the public Matrix-Game 3.0 5B release, for example, targets Unreal first-person scenes.

**Justification of Recommendation:**
The critic ablation supports the method's ability to learn control. However, the action metric lacks reported independent cross-model validation, the scene-change score has not been checked for sensitivity to the reference set, and recent relevant baselines are missing. The distinction from prior video-derived action methods is also unclear. These gaps leave the evaluation contribution and comparative advantages insufficiently established, so I recommend rejection.

**Specific Points of Feedback for Rebuttal:**
1. On a small sample of existing rollouts, how do CoTracker–PCA action judgments agree with an independent assessment, such as the relevant WorldRoamBench/WBench measures or blinded human annotations? Please cover backward turns and explain the Yume backward-right disagreement in W1, including failures of the alternative estimator where applicable.
2. Using the existing frames, how do scene-change rates and the combined pass rate change when the additional variants are removed from the reference set? Please use the same revised set for every model.
3. Which advantages over pose-based action estimates are demonstrated by the current experiments, and which remain hypotheses? Please also identify the existing experiment behind the statement that recorded commands destabilise training, or revise that statement if it was only a preliminary observation.
4. What motivated the omission of LingBot-World and Matrix-Game 3.0, and were the July releases of ABot-World-0 and LingBot-World v2 available when the experiments were finalized? Please identify any checkpoint or interface constraints and explain how they limit the comparative claims; a targeted comparison with a representative available model would be useful.

---

## Reviewer 6tm1 — Rating 5, Confidence 3

**Title:** Review of Action Forcing

**Paper Summary:**
This paper proposes Action Forcing, a method for training controllable world models from videos without action labels. The authors use point tracking and PCA to extract low-dimensional motion representations from videos and use them as action conditions for video generation. An online latent critic is also introduced to provide motion supervision. Experiments show that the method supports forward, backward, steering, and compositional control, achieving competitive results compared to several existing world models.

**Strengths:**
1. Learning controllable world models from unlabeled videos is a practically meaningful problem that can reduce dependence on action-annotated data.
2. Constructing a continuous action space through point tracking and PCA is relatively simple to implement and has good scalability.
3. The experiments cover several existing world models and include evaluations of backward motion, stationary control, and generation quality, providing useful insights.

**Weaknesses:**
1. The method relies on videos with noticeable camera egomotion and assumes that the dominant motion patterns can be captured by the leading PCA components. However, it remains unclear whether these components consistently correspond to the same physical actions in scenes with many moving objects, complex camera motions, or significant scene variations. The experiments mainly focus on FrodoBots, with limited evaluation across datasets and motion patterns.
2. The authors use CoTracker-PCA to construct training labels and the same motion representation to evaluate the controllability of generated videos. Although the same evaluation procedure is applied to all models, this metric may inherently favor the proposed action space and does not fully demonstrate more accurate physical motion control.
3. The baselines use different action interfaces, training datasets, and model architectures, while the proposed model is trained on FrodoBots. Although the authors acknowledge these differences, they may still affect performance comparisons on the current evaluation scenarios.

**Justification of Recommendation:**
The paper presents an interesting approach with promising results. However, concerns about PCA generalization, evaluation independence, and baseline fairness limit my confidence. Stronger evidence addressing these issues would increase my rating.

**Specific Points of Feedback for Rebuttal:**
1. Can the authors clarify how well the PCA-based action representation generalizes across different scenes?
2. How do the authors address potential evaluation bias from using CoTracker-PCA for both training and evaluation?
3. Can the authors clarify the fairness of comparisons across different baseline action interfaces and training data?

---

## Reviewer GnTf — Rating 5, Confidence 3

**Title:** Official Review of Submission40129

**Paper Summary:**
This paper derives a low-dimensional action interface from unlabeled egocentric video. It tracks fixed image points with CoTracker, projects displacements onto PCA, and interprets the first two FrodoBots components as signed throttle and yaw. A Wan2.1 video model is conditioned on these coordinates. An online latent critic distills a frozen decoder–tracker–PCA teacher, avoiding gradients through the pixel pipeline.

**Strengths:**
Simple and interpretable construction. The PCA action space in Section 3.3 is considerably lighter than a learned latent-action model or a dense motion interface. Centering, bounded scaling, a physical no-motion offset, and composable signed coordinates are clearly motivated.

A useful training mechanism. The online critic is an interesting way to transfer a non-differentiable pixel-space motion signal to a latent video model without carrying decoder and tracker gradients through training.

**Weaknesses:**
Grounding is measured with the instrument that defines the target. The frozen CoTracker–PCA pipeline supplies the teacher signal in Eq. 11 and the main controllability readout in Section 4.1. A held-out ride prevents memorization, not circular measurement: shared tracker errors or scene-dependent PCA biases can be learned and rewarded. Explained variance and coherent flow show recurring image motion, not throttle and yaw. Since grounded action is the central claim, add independent validation using odometry/pose, recorded commands on a suitable subset, or blinded human judgments of direction and magnitude. Also state how the axes and arbitrary PCA signs were chosen, including manual inspection.

The experiments do not isolate component contributions. External systems differ in data, backbone, control interface, frame rate, and FrodoBots exposure (Section 4). Internal variants change several factors, with no same-backbone, same-data tests of recorded commands, PCA conditioning without the critic, or a learned/dense motion representation. The Introduction says recorded commands destabilize training without showing a controlled result. Reverse-control evidence is also confounded by [symbol lost] oversampling of 632 rare windows: "less than 1%" describes the raw corpus, not optimizer exposure. Thus the gains cannot be attributed to the signed basis and critic rather than adaptation or sampling. Provide controlled ablations and the effective post-sampling reverse fraction.

The critic path and evaluation protocol are insufficiently specified. Equation 12 trains [critic] with [action input], whereas Eq. 14 applies it without [action input]. If the action enters prediction, the critic could copy the command; otherwise, the equations disagree. State the exact signatures and provide an action/latent-shuffling diagnostic. Separately, Sections 4.1–4.4 defer mappings, active-population construction, thresholds, human validation, and drift analyses to Appendices D–I, absent from the PDF. Tables use 32 contexts with eight correlated commands each and report no confidence intervals or seed variation, so the robustness of the 73% versus 59% legitimacy gap is unclear. Include essential definitions, agreement statistics, context-level bootstrap intervals, and run-to-run variation.

**Justification of Recommendation:**
The paper offers a clean idea, a difficult real-world dataset, and thoughtful control-oriented evaluation, placing it near the acceptance boundary. I lean weak reject because the central grounding evidence is not independent: CoTracker–PCA supplies both supervision and the main control readout, while the comparisons do not separate data and interface effects from the proposed components. The unresolved critic-input inconsistency and missing evaluation appendices further limit confidence in the reported gains. I would reconsider the score if the rebuttal provides independent grounding evidence, clarifies the critic inputs, and shows controlled same-data comparisons with context-level uncertainty.

**Specific Points of Feedback for Rebuttal:**
1. How are PC1/PC2 assigned to throttle/yaw and oriented in sign? Please report any existing quantitative validation of these coordinates against odometry, recorded commands, or human direction judgments, distinct from the CoTracker–PCA readout used for training.
2. Does the critic receive [the action] in the critic update, the generator update, both, or neither? If it receives [the action], what existing evidence rules out copying the requested action instead of reading motion from [the latent]?
3. Are Appendices D–I part of the submission package? Please provide the key human-agreement statistics and thresholds for the five quality probes, and any existing context-level confidence intervals or same-backbone results for recorded-action/no-critic baselines. These numbers could materially change my assessment.
4. What fraction of optimizer samples is reverse after the stated [6×] oversampling? If a no-oversampling run already exists, does it retain signed backward control?

---

## Reviewer bxvi — Rating 6, Confidence 5

**Title:** Good Idea

**Paper Summary:**
The paper turns unlabelled real-world video into action-supervised data by recovering a data-derived egomotion basis without training, removing the need for synchronised action annotations. It targets low-speed rover footage whose recorded commands, affected by network latency, the authors say actively destabilise training, so control is recovered from pixel motion.
The action space comes from an off-the-shelf point tracker on a fixed grid, with net displacements over short chunks reduced by principal components over a large corpus. The two leading components reportedly capture forward-backward motion and yaw, explaining roughly 60% and 20% of tracked-motion variance, and squashed scores give a signed, scalable, composable throttle-yaw interface.
The generator is a pretrained video diffusion transformer whose velocity field the low-dimensional action redirects, under a hypothesis that the action-induced change is locally affine in the command. An online latent critic distils a frozen decoder, tracker, and PCA teacher, so rendered motion supervises the generator without gradients through the decoder or tracker and without inference-time cost.
The authors argue reference-based metrics are inadequate for action-forced rollouts with no paired ground truth, and introduce a reference-free evaluation measuring controllability plus five quality signals, style shift, geometric corruption, scene relocation, conjuration, and high-frequency degradation, and a stationarity test penalising last-frame repetition. A legitimacy criterion requires following the command without freezing and passing all five checks.
On a subset of the rover data, and despite genuine reverse motion being under 1% of it, the model reportedly learns backward control, scales its response, and composes throttle with steering, reaching higher legitimacy under the authors' own evaluation than recent world models, most of which fail to reverse or remain stationary.

**Strengths:**
The problem is real and clearly motivated. Removing the dependence on instrumented sensors, manual labels, or ungrounded latent-action codes would broaden the data for world-model training, and grounding the choice in the unreliable recorded commands makes treating the video as unlabelled justified.
The action-recovery recipe is simple, interpretable, and training-free. I find the control-affine account a reasonable explanation for why scaling, composition, and sign reversal might transfer to the generator, presented as a hypothesis rather than an assumption.
The latent critic is a sensible design. The frozen, forward-only teacher avoids differentiating through the full pixel pipeline and its memory cost, and the auxiliary components enrich the motion target without widening the control interface.
The reference-free evaluation is a useful contribution in its own right. The stationarity test and joint legitimacy criterion expose the degenerate copy-last-frame solution that reference-based metrics reward, and the sign-reversed counterfactual reasonably separates genuine command response from continuation of context motion.

**Weaknesses — Major:**
1. My main concern is that the evaluation instruments cannot be assessed from the submitted PDF. The five quality signals and the controllability readout are named but not defined, and their thresholds, feature-valid populations, and human validation are deferred to absent appendices. Because the Table 3 legitimacy ranking is a function of these binary pass-or-fail decisions, I cannot judge whether it is well founded or how threshold-sensitive it is. Reporting each instrument's definition, threshold, and human agreement in the main body would let the legitimacy score stand on its own.
2. The CoTracker-PCA readout is both the training signal and the controllability metric, so the comparison is hard to read as neutral. The paper argues the advantage is bounded because the pipeline is fixed, non-parametric, and available to all systems, but only the proposed model is trained to render motion as this readout measures it, so the agreement in Figures 2 to 4 may reflect alignment rather than better control. This is a property of the measurement, not merely a missing baseline. One independent measurement, such as a second tracker or a classical egomotion estimator where reliable, would show the advantage does not depend on training on the metric.
3. I am not convinced the cross-model conclusions separate capability from confounds. Baselines are evaluated outside their training domain while the proposed model is in domain, and because interfaces differ in units and command strengths the compass commands are mapped heuristically. The paper is candid that Tables 1 to 3 measure robustness on the rover deployment distribution rather than a domain-neutral ranking, yet the abstract still describes baselines as failing to reverse and struggling to remain still, which reads as a capability claim. I cannot tell whether poor reversal reflects a baseline's ability or an unfavourable mapping and domain shift. Aligning the capability language with this deployment scope, and reporting how each baseline command was calibrated, would let a reader gauge the mapping's fairness.
4. The evidence for the central claim rests on a narrow base, a single dataset, a single backbone, 5,000 optimiser steps, and a six-second horizon. The paper concedes extrapolation outside the training support is lacking, with throttle saturating and the reverse response bending toward zero as batch size or critic supervision is reduced (Figure 3), so reversal and composition are established only for interpolation within support in one configuration. Reporting whether the recovery holds for a second dataset or backbone, or the command range over which reverse motion stays reliable, would clarify the reversal claim's generality.

**Weaknesses — Minor:**
- Several details needed to reproduce the method are absent from the main text. The critic architecture, the loss weighting terms, the action loss weight lambda_act, the reason for predicting eight motion components, and the squashing scaling constants appear only in symbolic form or an appendix. Stating them in the main body would make the method reproducible on its own.
- The claim that the recorded rover commands actively destabilise training is asserted but not quantified. Because discarding the labels is a central premise, a single comparison of training with and without them would make it evidence-based rather than assumed.
- A few reported numbers need clarification. The Default model is said to reach legitimacy 13 points above the strongest baseline, whereas Table 3 shows a larger gap over minWM at 59%, and Batch64 shows higher geometric corruption than Default in Table 1 despite a larger training batch. Clarifying the intended comparison and the geometry trend across batch sizes would remove these small inconsistencies.

**Justification of Recommendation:**
Strengths 2 and 4 carry the paper to the acceptance side for me, since the simple action-recovery idea and the reference-free evaluation are the contributions I value most, and Strengths 1 and 3 reinforce this through the strong motivation and the clean training-only critic.
Weakness 1 and Weakness 2 are my main reservations, since the instruments and the controllability metric are what the headline claims rest on, but I read them as clarifications the authors can supply rather than flaws in the idea.
Weaknesses 3 and 4 concern scope and generality and temper my enthusiasm without changing the recommendation.
On balance the contribution outweighs these open points, so I lean accept, and resolving Weaknesses 1 and 2 in the rebuttal would make the case decisive.

**Specific Points of Feedback for Rebuttal:**
1. Are the thresholds and human-agreement results for the five quality signals available, and can you give the agreement rate for the legitimacy score?
2. At evaluation, does any part of the CoTracker-PCA readout differ from the training-label pipeline, and if not, do you have a controllability measurement from an independent estimator?
3. How were the compass commands calibrated for each baseline, and were any baselines evaluated in their own training domain?
4. Should the abstract claims that baselines fail to reverse and struggle to remain still be read as capability claims or as results specific to the rover distribution?
5. Is the legitimacy gap over the strongest baseline 13 or 14 points, and do Table 1 and Table 3 report the same Default checkpoint?

---

## Program Chairs — Phase 1 update (24 Sept 2026)
This paper remains in the AAAI-27 review process. Reviews for this paper will be provided at the conclusion of the Phase 2 reviewing period, before opening for Rebuttal.

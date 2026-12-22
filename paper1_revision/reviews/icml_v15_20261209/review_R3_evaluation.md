# ICML 2026 Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer R3 (methods and evaluation focus: generative-model evaluation, metric validity, experimental statistics)

---

## 1. Summary

The paper asks whether a controllable video world model can be trained from real-world video alone, with no recorded actions, telemetry, calibration or camera trajectories. Using FrodoBots-2K rover footage (about 88 h, 11 cities), the authors:

- run CoTracker on a fixed 10x10 grid over 12-frame (0.6 s) chunks, stack the mean per-frame displacements into a 200-d vector, and run PCA over the corpus. The first two components (58.2% and 20.2% of variance) read as throttle and yaw. The scores are scaled and tanh-squashed, and the two leading coordinates become the control input `a`, while eight coordinates `y` serve as a motion descriptor (Sec. 3.2, Fig. 1, App. D);
- adapt Wan2.1-T2V-1.3B with LoRA and condition it on `a` through AdaLN and action tokens;
- add an online "latent egomotion critic" (a 59.3M-parameter 3D CNN). The critic is trained to predict what the frozen decoder-tracker-PCA pipeline (`T_8`) reads from the one-step clean estimate. The generator is then pushed so that the critic's prediction matches the real chunk's code `y` (Eqs. 6-10). No gradient passes through the decoder or tracker;
- oversample the roughly 55 minutes of reverse motion 6x (5.9% of training windows).

Evaluation uses 32 low-egomotion held-out contexts x 8 compass commands, 6-second autoregressive rollouts, and 240 rollouts per model after two wet-lens contexts are excluded. Control is checked with the same frozen CoTracker-PCA readout (correct sign on each commanded axis, and not near-static by an ORB/RANSAC test). Quality is checked with five authored instruments: DINOv2 drift for style, a Qwen3-VL probe for geometry, ORB-RANSAC against a peer panel for relocation, an RT-DETR tracker for conjuration, and peer-relative Laplacian variance for high-frequency loss. The headline numbers are 98.8% directional control for the default model against 14.2% without the critic (Table 1), and a "joint pass rate" of 57.5% that the authors call statistically indistinguishable from minWM (58.3%) and Matrix-Game 3.0 (54.2%) under a context-level paired bootstrap (Table 3, App. L.3). The readout itself is validated on real footage against blinded human labels, rover telemetry, Farneback flow and Pi3X pose (App. B, Table 5). Generated rollouts are rescored with flow and pose (Table 7).

## 2. Strengths

- **S1. A simple, sensible idea.** A PCA basis of tracked displacement gives a signed, low-dimensional, composable control space that can both condition the generator and measure its output. Fig. 1c,d and Table 5 show the components follow telemetry and human direction labels on real footage (direction AUC 0.98-1.00).
- **S2. Reverse control from scarce data is a real, visible effect.** The FLIP (sign-reversed counterfactual) training curves (Figs. 8-12) are a good diagnostic: they separate "continues the context motion" from "follows the command". The tokens-only failure (Fig. 10) shows this well.
- **S3. Unusually candid reporting.** The authors state that instrument selection is in-sample (p.7 l.355-363), that Cohen's kappa is only 0.40, that each configuration is trained once (L.2), that there is no correction for multiple comparisons (L.3), and that generation diverges across hardware (L.2). They also report threshold sweeps (L.3) and per-rollout failure profiles (Fig. 30). Most submissions in this area do none of this.
- **S4. Careful baseline-interface work.** The interface mappings, turn matching, prompt neutralisation and native resolutions are documented in detail (App. F.2, Tables 8-12). Tables 1 and 9 show mirror-asymmetric failures in several released models, which is useful to the community in its own right.
- **S5. Paired, context-level bootstrap.** The bootstrap keeps the eight commands of a context together and pairs models on the same contexts. This is the right resampling unit for these comparisons.

## 3. Weaknesses (most serious first)

### W1. The main control metric is the training target, and the one human check is on real footage only (major, close to fatal for the control claims)

The generator is trained to make `T_8(x̂_clean) ≈ y` through a critic that distils `T_8` (Eqs. 6-9). Directional control is then scored with that same `T_8` (Sec. 4.1, Table 1). This is a textbook Goodhart setting: an optimised generator can learn image changes that the tracker-PCA pipeline reads as egomotion without being geometrically faithful egomotion, for example texture sliding, global warps, or roll that projects onto the yaw component.

The authors offer three mitigations, and none of them closes the gap:

- **Human validation is on real video only.** The blinded annotations (56 clips, App. B) validate the readout on real footage. No human ever judged command following in generated rollouts, for the proposed model or for any baseline. Real-footage validity does not carry over to the output of a generator optimised against the readout. That distribution shift is exactly where the readout could fail.
- **Farneback is not independent.** Farneback flow is another image-motion estimator. The authors themselves say "close agreement is expected" (p.15 l.810-812).
- **Pi3X, the most independent readout, leans towards the baselines.** In Table 7, the pose-based pass rate exceeds the CoTracker-PCA rate for 6 of 8 external baselines: Matrix-Game 2.0 +9.2, ABot-World-0 +12.8, Yume-1.5 +9.5, LingBot v2 +2.2, Matrix-Game 3.0 +1.2, minWM +0.4. It falls slightly for Default (-0.9), WorldCam (-2.1) and Astra (-1.5). This is the pattern one would expect if the training readout mildly favours the model trained on it. It contradicts the statement on p.15 (l.821-822) that readout differences do "not systematically favour our model". Pose coverage also differs across models (n = 202-240), which complicates the comparison.
- **The headline ablation is not cross-checked.** The No Critic model is absent from Table 7, so the 98.8% vs 14.2% claim rests only on the training readout.
- **Readouts disagree on baselines.** On backward turns for Yume-1.5 (p.15), CoTracker-PCA detects reverse motion in 5% of rollouts, while Pi3X detects it in 45%. When two readouts differ by 40 points on a baseline, only humans can say which one is right.

*What would resolve it:* a blinded human study of command following on generated rollouts. A stratified random sample of about 40 rollouts per model across all commands, covering Default, No Critic and every baseline, would be enough. Raters should see context plus continuation and answer "which direction did the camera move?", without seeing the command or the model. Report per-model human pass rates with CIs and agreement with each automatic readout. The authors should also report Table 1 and the joint pass rate with Pi3X as the control readout, with missing poses handled explicitly (for example as failures, or with bounds).

### W2. The quality instruments are authored, selected in-sample on small label sets, and only moderately valid; their uncertainty never reaches the headline (major)

All five quality instruments, their thresholds and their reference panels were designed by the authors. Each was chosen among candidates on the same annotations used to report its agreement (p.7 l.355-358; Tables 16-20). The validation sets are small. My approximate Hanley-McNeil 95% intervals, computed from the reported AUCs and class counts, are:

- HF degradation: AUC 0.68 with 13 positives out of 112, roughly [0.51, 0.85], so the lower end is near chance;
- relocation: AUC 0.70 with 18 positives out of 97, roughly [0.55, 0.85];
- style: AUC 0.72 with 20 positives out of 100, roughly [0.58, 0.86];
- geometry: AUC 0.78 with 36 positives out of 100, roughly [0.68, 0.88].

Further problems with the instrument validation:

- **The headline HF version is the weakest of the variants shown.** In Table 20 it scores 0.68, against 0.85 and 0.78 for earlier variants of the same quantity. This shows how much the validity estimate depends on analysis choices.
- **HF was validated on one model family and applied to others.** It was validated only on the authors' own ablation rollouts (16 scenes, App. I.5) and then applied to nine external models with different codecs, resolutions and bitrates (K.1 notes 7.5 vs 1.6 Mbps).
- **No per-model validity is reported.** The paper gives neither the source composition of the labelled sets nor per-model false-positive and false-negative rates. If an instrument's errors differ by model, for example DINOv2 drift reacting to a baseline's colour or resolution signature, the comparisons in Table 3 are biased in unknown directions.
- **The bootstrap ignores instrument error.** The context bootstrap (L.3) treats each instrument's output as ground truth. With AUCs near 0.7, misclassification is probably comparable in size to the 0.8-3.3-point gaps that the paper discusses between Default, minWM and Matrix-Game 3.0.
- **Overall agreement is moderate, and its sample is unclear.** The composite agrees with "any visible error" at kappa = 0.40 (in-sample). It is not stated which models' rollouts make up those 97.

*What would resolve it:* (a) a fresh, held-out, blinded annotation set stratified by model, with labels collected after the instruments were frozen; (b) per-instrument and per-model sensitivity, specificity and AUC with CIs; (c) a human-judged joint pass rate on a stratified sample per model, to check whether the ranking in Table 3 survives; (d) propagation of instrument uncertainty into the joint-pass CIs, for example by bootstrapping the validation set or with a simple misclassification model.

### W3. The joint pass rate is a composite of author-chosen thresholds whose biases do not cancel across models (major)

Several design choices interact with how much each model moves:

- **Relocation penalises legitimate motion.** Relocation is "fewer than 50 ORB-RANSAC inliers" between the 6-second frame and the context or peer endpoints. Any model that genuinely travels or turns far loses correspondences. The authors note that relocation "fails for almost every model" above 90 degrees of turn (App. F.2).
- **Near-stasis penalises the other extreme.** It uses a fixed 600-inlier cut, so slow or conservative motion is penalised.
- **Matching is anchored on the authors' model.** Turns were matched to the authors' own model (about 37 degrees) for only three baselines. Translation magnitude was never matched. Calibration used four of the evaluation contexts (1, 7, 16, 23), apparently from the 32 scored ones; please confirm.

The authors therefore define an operating band, anchored on their own model's motion, between "too static" and "relocated". The threshold study confirms this: minWM's joint pass moves from 39% to 70% when only the near-stasis threshold is varied (L.3), a 31-point swing that is larger than any reported gap among the top three models.

The peer-referenced instruments add asymmetries:

- **Panel membership differs by baseline.** HF uses the median of a frozen 7-member panel that includes the candidate when it is a member. Minwm, WorldCam, Astra, Matrix-Game 2.0 and Yume are panel members, while LingBot v2, Matrix-Game 3.0 and ABot-World-0 are scored against the panel but are not in it. Being in the median pulls one's own score towards zero. It is notable that LingBot v2 has the worst HF rate (37.1%).
- **An unreported model still sets the reference.** HY-World 1.5 WorldPlay remains in the frozen reference although it is "no longer evaluated" (H.4), and the paper gives no reason for dropping it.
- **Rescue depends on other models.** Relocation can be avoided by matching other models' endpoints, and Default fills that panel seat whenever a baseline is scored.
- **The conjuration rule was not varied.** It stays fixed in the 21-setting sweep. Yet conjuration is the instrument that most separates minWM, the closest competitor (14.2% vs 0.0%), and 42 rollouts lie within 0.10 of its decision boundary (I.4).

*What would resolve it:* report results with translation magnitude matched as well as turns, or as curves over command magnitude. Report a version of relocation that is normalised for expected motion. Include the conjuration rule in the sensitivity sweep. Recompute HF with a panel that treats every evaluated model the same way, either all in or all out, with HY-World removed or justified.

### W4. "Statistically indistinguishable" is used as if it meant "comparable", but the study is underpowered (major for the framing)

With 30 contexts, the 95% interval for Default minus minWM is [-15.4, +13.8] points (L.3). Failing to reject a difference is not evidence of equivalence. An interval this wide is compatible with Default being about 15 points worse. The abstract and Sec. 4.4 present this result as parity with the strongest released models. An equivalence claim needs a pre-specified margin and a TOST-style test, which these data could not pass at any useful margin.

Other statistical gaps:

- **No multiple-comparison correction**, although the paper makes 8 baseline comparisons and 21 x 8 threshold-setting comparisons.
- **Sampling noise is barely sampled.** Each context-command cell has a single noise draw (seed 1234+b), and the paper reports that generation diverges across hardware by chunk 8 (L.2).
- **Training-seed variance is unquantified.** Each configuration is trained once.

The ablation conclusions are the ones most exposed to this. Examples are "pca2, Batch16 and No Act Tok fail 20-30% of pure backward commands vs 0%" (p.6) and the ordering of geometric corruption among ablations (Table 4). These are single-run differences on the same 30 contexts.

*What would resolve it:* more evaluation contexts. Generation is cheap relative to training: about 86 s per rollout against roughly 850 GPU-h per training run, so 100+ contexts is feasible. A few sampling-noise replicates per cell would also help. Either add an equivalence analysis with a stated margin or soften the wording to "we cannot distinguish". Apply Holm correction across the baseline family. Retrain the key ablations (Default, No Critic, pca2, Batch16) with at least one extra seed. That costs about 3,400 GPU-h, well below the 22,000 GPU-h cost of full replication that L.2 quotes.

### W5. No same-data comparison isolates the method (major)

The external baselines differ in training data, domain, resolution and interface. The evaluation contexts are held-out FrodoBots rides, so the proposed model is evaluated in-domain while every baseline is out-of-domain. This alone could explain much of the quality gap: style, HF and relocation all reward staying close to the rover's look. The paper acknowledges that the comparison "does not isolate the effect of action supervision" (L.3).

Several natural controls are missing, even though the data needed for them exist:

1. **Telemetry or command conditioning.** The same backbone and data, conditioned on the recorded FrodoBots commands or wheel-speed/gyro telemetry, which the paper uses for validation. This is the obvious reference point for a "label-free" claim.
2. **Estimated-pose conditioning.** The same backbone conditioned on camera poses estimated by Pi3X or MegaSaM from the training video, which is the Yume-style alternative argued against in Sec. 2.
3. **A latent-action-model baseline** of the Genie or LAPO type, trained on the same footage.
4. **Telemetry-labelled supervision through the critic**, which would show whether the gain comes from the critic or from the PCA action space.

Without these, readers cannot tell whether PCA-of-tracks is a better label-free action space than the alternatives, or simply one that works.

### W6. The critic ablation confounds "control" with "motion", and No Critic may simply be under-trained (minor to major)

Table 14 shows that 165 of 240 No Critic rollouts are near-static. Most of its 85.8% control failure is therefore "did not move" rather than "moved the wrong way". The abstract's 98.8% vs 14.2% is better described as "without the critic the model mostly does not move under the command within 5k steps".

Since all variants share a fixed budget of 5,000 steps and LoRA, it is unclear whether flow matching alone would learn control with more steps or a stronger conditioning pathway. Please show No Critic FLIP curves, the No Critic row in Table 7, and ideally a longer No Critic run, or state the budget dependence in the abstract.

### W7. The pass criterion is coarse and lets cross-talk through (minor)

A rollout passes control if each commanded axis has the right sign and the rollout is not near-static. The paper does not say whether a dead zone is applied, so it may be that any positive value counts. Non-commanded axes are not checked, so a forward command that produces a strong turn still passes. Magnitude is not checked either.

A stricter criterion would make "98.8%" more informative. It should require a minimum realised magnitude on commanded axes, bound the leakage onto non-commanded axes, and include roll (g_6, Fig. 19). Report it alongside the current one.

### W8. The benchmark covers a narrow slice of the use case (minor)

The benchmark covers only low-egomotion contexts (the bottom quartile, F.1), constant commands for 6 s, a single dataset and a single backbone. It does not test command switching within a rollout, although the method is said to support it, nor moving start contexts. The limitations section acknowledges most of this.

## 4. Claims and evidence

| # | Claim | Where | Verdict |
|---|---|---|---|
| C1 | PCA of tracked displacement recovers interpretable, signed throttle and yaw axes from unlabelled video | Fig. 1, Fig. 4, Table 5, App. D | **Supported** on real footage: direction AUC ≥ 0.98 against humans and telemetry. Magnitude agreement is weak (throttle magnitude r = 0.38). Yaw vs gyro r = 0.24-0.61 across groups. |
| C2 | The critic raises directional control from 14.2% to 98.8% under a fixed budget | Abstract, Sec. 4.1, Table 1 | **Partly supported.** Measured only with the training readout. No Critic is missing from Table 7, and 165/240 of its rollouts are near-static (Table 14), so the claim is about "moves at all" more than direction. Single seed. |
| C3 | The model learns to reverse despite <1% reverse footage | Abstract, Fig. 2, Table 1 | **Supported by the readout** (0% failure on ↓) and visually plausible in Fig. 5. There is no human check on generated rollouts, and the 6x oversampling (5.9%) is not ablated, so "<1%" overstates the scarcity seen in training. |
| C4 | Response scales with command magnitude within the training support | Fig. 2, Fig. 7 | **Supported only under the training readout.** No independent readout, no human check, and no CIs beyond SEM. |
| C5 | Throttle and steering compose | Table 1 diagonals, Figs. 3, 15-16 | **Supported by the sign criterion.** Leakage and magnitude are not assessed (W7). |
| C6 | The readout is independently validated | Sec. 4.1, App. B, Table 7 | **Partly.** It is validated on real footage. On generated video only automatic readouts are used, and the most independent one (Pi3X) favours most baselines relative to CoTracker-PCA (W1). |
| C7 | The joint pass rate (57.5%) is statistically indistinguishable from minWM (58.3%) and Matrix-Game 3.0 (54.2%) | Abstract, Sec. 4.4, Table 3, L.3 | **Technically true but over-interpreted.** The CI is ±15 points, which supports neither equivalence nor superiority (W4). Instrument validity is moderate and in-sample (W2). The thresholds favour an operating band anchored on the authors' model (W3). |
| C8 | Default leads six baselines significantly in every threshold setting | L.3 | **Supported as stated**, uncorrected. The margins (25-55 points) would probably survive Holm correction. The in-domain advantage is not separated out (W5). |
| C9 | Stationary no-op holds the viewpoint without freezing the world | Sec. 4.3, Table 21 | **Mostly supported.** The authors' model gets a calibrated `a_null` while baselines get the raw zero, which is defensible but asymmetric. The Animation measure is confounded by bitrate, as the authors say, and is not robust to hardware (L.2). |
| C10 | The quality instruments agree with human judgement | Table 2, App. I | **Weakly supported.** AUC 0.68-0.78 with small positive counts and wide intervals. Selection is in-sample. No held-out or per-model validation (W2). |

## 5. Relation to prior work

Coverage of action-conditioned video world models and latent-action models is reasonable: Genie, LAPO ("Learning to act without actions"), LAPA, AdaWorld, VPT, Yume, GEM, Matrix-Game, minWM and others. Gaps:

- **Unsupervised egomotion from monocular video.** SfMLearner (Zhou et al., CVPR 2017) and its successors learn camera egomotion without labels. They are the closest classical precedent for "recover egomotion from unlabelled video" and should be discussed. The flow-subspace line (Roberts et al. 2009) is cited, which is good.
- **Controllable driving world models evaluated on real ego-video**, for example Vista (Gao et al., NeurIPS 2024), and GAIA-1/2 (GAIA-2 is cited). Vista in particular reports action-controllability evaluation on real driving footage (details to verify) and is a natural comparison point for the protocol.
- **Camera-control evaluation conventions.** MotionCtrl and CameraCtrl (v1) report rotation and translation errors from estimated poses on generated video. This is the standard protocol the Pi3X check resembles and should be cited.
- **World-model and video-generation benchmarks.** VBench (Huang et al., CVPR 2024), WorldScore (Duan et al., 2025, which to my knowledge includes camera-controllability metrics; to verify) and WorldModelBench (to verify). The paper argues for narrow instruments over general benchmarks (Sec. 2). It should say how its control metric relates to these, and ideally report at least one standard metric for continuity.
- **FVD** (Unterthiner et al., 2018) is mentioned on p.6 without a citation.
- **Statistical practice.** Stratified bootstrap CIs for few-run comparisons (Agarwal et al., NeurIPS 2021, "Deep RL at the Edge of the Statistical Precipice") and equivalence testing (Schuirmann's TOST) bear directly on the "indistinguishable" claim.
- **VLM-as-judge reliability** (several 2024-2025 papers) is relevant to the Qwen3-VL geometry probe and its prompt sensitivity.
- **Motion-conditioned generation from tracks or flow.** Motion Prompting, FloVD and OnlyFlow are cited; Go-with-the-Flow (Burgert et al., CVPR 2025; to verify) is also relevant.

## 6. Questions for the authors (those that could change my score first)

1. **Human control check.** Is there any human judgement of command following on generated rollouts, for Default, No Critic and the baselines? If not, can you provide a blinded, stratified study (W1)? What are the per-model human pass rates, and how well does each automatic readout agree with them?
2. **Pi3X as the control readout.** In Table 7, Pi3X raises the pass rate for 6 of 8 baselines and lowers it for Default. What are Table 1 and the joint pass rate if Pi3X is the control readout, with missing poses counted as failures and also excluded, as two bounds?
3. **Same-data labelled baseline.** Did you train the same backbone and data with recorded FrodoBots commands or telemetry as conditioning, or with Pi3X or MegaSaM pose as conditioning? How does it compare on control and joint pass? This is the comparison that would show whether the recovered action space is competitive with labels.
4. **Equivalence or "cannot distinguish".** Do you intend "statistically indistinguishable" as an equivalence claim? If so, what margin, and what does a TOST give? If not, would you rephrase the abstract?
5. **Label-set composition.** Which models' rollouts make up each human-labelled validation set (Tables 2, 16-20)? Were annotators blind to model identity? What are per-model false-positive rates, especially for DINOv2 style drift and HF on external models with different bitrates and resolutions?
6. **Calibration leakage.** Are calibration contexts 1, 7, 16 and 23 (turn matching) part of the 30 scored contexts? Were any instrument thresholds (0.72, 150, 50, 600) chosen after looking at benchmark rollouts?
7. **Joint-pass sensitivity.** Why is the conjuration rule excluded from the sensitivity sweep, given that it mainly affects minWM? What range of minWM's joint pass does varying it produce?
8. **The dropped baseline.** Why was HY-World 1.5 WorldPlay dropped from evaluation while kept in the frozen reference panel? What would its scores have been?
9. **Exact control pass rule.** Is a non-zero dead zone applied to the "correct sign" test? Are non-commanded axes constrained? What is the pass rate under a criterion that requires a minimum magnitude and bounds cross-axis leakage?
10. **No Critic under a longer budget.** With 2-3x more steps, does No Critic still fail? Please add No Critic to Table 7 and show its FLIP curves.
11. **Panel asymmetry.** How do HF and relocation rates change if all nine baselines are treated symmetrically with respect to panel membership?

## 7. Clarity and presentation issues

- **p.19, Table 10:** the "Median turn" column overlaps the right-hand text column (l.1005-1015). This is a layout bug.
- **p.33, Tables 22/23:** the tables collide. The header reads "Still %Variant", and the "0" cell of Matrix-Game 2.0 runs into "2.10.0 with CUDA 12.8" (l.1760-1775).
- **Figs. 2, 7 and 17:** axis labels and legends are illegible at print size. Fig. 3's per-panel 95th-percentile rims make visual comparison across models misleading. The authors warn about this, but the figure still invites radius comparison.
- **Figs. 30 and 31:** too small to read. Fig. 30's priority ordering hides co-occurring failures. A per-instrument marginal view would be clearer.
- **Notation:** `p`, `a`, `g_k` and `y` all denote closely related quantities (Sec. 3.2-3.3, App. E). `g_k` is introduced as the (k+1)th squashed coordinate, then `a = (g_0, g_1) = y_{1:2}`. One symbol per object would help.
- **p.7, l.383:** "Appendices L.3, J" is cited for threshold sensitivity, but App. J is per-rollout failure profiles.
- **Abstract:** "less than 1% of the original footage" should be stated together with the 6x oversampling to 5.9% of training windows. The ablated readout should be named ("measured by the training readout").
- **Sec. 4.1:** "We report all directional results over 240 rollouts per model" would be clearer if it said up front that near-static rollouts count as control failures. This drives the No Critic number.
- **Table 3:** the quality columns include near-static rollouts, which flatters models that move little (for example minWM's 1.2% geometry). Please add rates conditional on non-static rollouts.
- **App. H.1:** the first generated frame differs by model (index 65 for WorldCam vs 12 for ours). Please discuss whether this changes the effective window over which style, HF and relocation are measured.
- **App. L.2 (reproducibility):** the frame-mean difference between GPUs grows about 30x by chunk 8, and quality-instrument robustness to hardware "was not measured". This should be mentioned in the main text next to the headline joint-pass numbers.

## 8. Overall recommendation

**Score: 3 (weak reject). Confidence: 4.**

The idea is simple and appealing, and the reverse-control and FLIP evidence is interesting. The paper is also unusually honest about its own evaluation limits. However, the main control results are measured with the very readout the generator is trained to satisfy, with no human check on generated video and with the most independent readout leaning towards the baselines. The comparative headline rests on authored, in-sample-selected instruments with wide uncertainty and an underpowered ±15-point interval, so the evidence does not yet support the paper's framing of controllability and parity.

## 9. What would move my score up by one point

The most important addition is a **blinded human evaluation of command following and of overall pass/fail on a stratified random sample of generated rollouts for every model**. About 40 rollouts per model, rated without knowledge of command or model, would do. It should come with (i) agreement statistics against the CoTracker-PCA, Pi3X and joint-pass instruments, and (ii) the abstract's "statistically indistinguishable" rephrased, or backed by an equivalence test with a stated margin. If human judgement confirms the ranking in Tables 1 and 3, my main circularity and validity concerns (W1, W2) would be largely resolved. A same-data telemetry-conditioned baseline (W5) would then be what moves the score further.

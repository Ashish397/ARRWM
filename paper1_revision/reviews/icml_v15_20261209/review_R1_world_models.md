# ICML 2026 Review — "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer expertise: video world models, action-conditioned video generation (diffusion transformers, interactive/game world models, camera-controlled generation).

---

## 1. Summary

The paper asks whether an action-conditioned video world model can be trained on real-world video that has no recorded actions, telemetry, camera calibration or pose. The recipe has three parts:

1. **Action space from tracked motion (Sec. 3.2).** CoTracker follows a fixed 10x10 grid through each 12-frame chunk (0.6 s at 20 FPS). The mean per-frame displacements are stacked into a 200-d vector `m`. PCA over the training set gives 8 components. Each projection is scaled and tanh-squashed. On FrodoBots, PC0 (58.2% of variance) reads as forward/backward "throttle" and PC1 (20.2%) as "yaw" (Fig. 1a,b, Fig. 6). Only `a = (g0, g1)` conditions the DiT, through AdaLN and action tokens.
2. **Latent egomotion critic (Sec. 3.3).** A 59M-parameter 3D CNN `D_phi` is trained online to predict the frozen decoder→CoTracker→PCA readout `T8` of the generator's one-step clean estimate `x̂_clean`, taking the commanded code `y` and the flow time `tau` as inputs (Eqs. 6-8). The generator is then trained so the frozen critic's prediction matches the real chunk's 8-d code `y` (Eq. 9), with `L_gen = L_flow + 0.3 L_act` (Eq. 10). No gradients pass through the VAE decoder or the tracker.
3. **Evaluation (Sec. 4).** Wan2.1-T2V-1.3B with LoRA is trained for 5,000 steps on about 88 h of FrodoBots-2K. Of the 63,792 training windows, 3,792 are reverse windows oversampled 6x. Evaluation uses 32 low-egomotion held-out contexts x 8 constant compass commands over a 6 s horizon. Control is scored with the same CoTracker-PCA readout plus an ORB-RANSAC near-stasis test. Quality is scored with five in-house instruments: DINOv2 style drift, a Qwen3-VL geometry probe, ORB-RANSAC relocation, an RT-DETR conjuration tracker and Laplacian-variance high-frequency loss. These combine into a "joint pass rate".

Headline results:
- Removing the critic drops directional control from 98.8% to 14.2% (Table 1).
- The recovered axes agree with telemetry, human labels, Farneback flow and Pi3X pose on real footage, with direction AUCs ≥ 0.95 (Table 5).
- Default's joint pass rate (57.5%) is not significantly different from minWM (58.3%) or turn-matched Matrix-Game 3.0 (54.2%), and is significantly above six other released models (Table 3, App. L.3).

## 2. Strengths

- **S1. A simple, interpretable, label-free control interface.** Using PCA of point-track displacements as a signed, low-dimensional action basis is cheap and needs no camera calibration or SLAM. The basis is directly interpretable (Fig. 1a,b; Fig. 6). The same coordinates both condition the model and measure its output, which is an elegant design choice.
- **S2. The action space is grounded on real footage.** On 1,258 rides, PCA throttle and yaw track wheel speed and gyro rate monotonically (Fig. 1c,d; Fig. 4). Direction AUCs against blinded human labels are 0.996 for throttle and 0.980 for yaw (Table 5). The authors are candid that magnitude agreement is weak (throttle magnitude r = 0.38 vs. humans) and do not over-claim physical calibration (App. B).
- **S3. The critic has a large, clear effect.** No Critic fails control in 85.8% of rollouts, against 1.2% for Default (Table 1). The training-time GT-vs-FLIP curves (Figs. 8-12) separate "continuing context motion" from "following the command". This counterfactual diagnostic is useful well beyond this paper. The tokens-only ablation (Fig. 10: high GT agreement, negative FLIP agreement) shows why observed-motion agreement alone is a misleading metric for action-conditioned world models.
- **S4. Control is cross-checked with other readouts.** Default's directional pass rates under Farneback flow (98.3%) and Pi3X pose (97.9%) match CoTracker-PCA (98.8%). Baseline rankings under the alternative readouts are not systematically more favourable to the authors (Table 7).
- **S5. The baseline comparison is broad and carefully documented.** It covers eight released world models, with documented interface mappings (App. F.2, Tables 10-12), turn matching, prompt neutralisation for the no-op test, and per-command failure tables showing interpretable asymmetries in baselines (Table 1, Table 9).
- **S6. Statistics and limitations are reported honestly.** The paper gives paired context bootstrap CIs and a 21-setting threshold-sensitivity sweep. It openly reports that minWM is significantly ahead under one setting (App. L.3). It states that the instruments were chosen in-sample (Sec. 4.2), that there is one seed per configuration (App. L.2), and that Animation is not hardware-robust. The paper also releases reference artefacts for the peer-referenced instruments.

## 3. Weaknesses (most serious first)

**W1. No controlled comparison against other label-free (or labelled) action sources on the same data and backbone — Major (the main reason for my score).**
The paper's distinctive contribution is the *choice* of action representation: a PCA basis of point tracks plus a critic. But every comparison that varies the action source also changes the backbone, training data, domain, resolution and interface (Sec. 4, "Comparisons"; App. L.3 admits this "does not isolate the effect of action supervision"). The ablations (Table 4) vary only the internals of the proposed method. Several natural alternatives are cheap to compute on the same 88 h:
- (a) Recorded FrodoBots commands or telemetry as actions. This is the obvious upper or reference bound, and the data are already in hand (they are used for validation in App. B).
- (b) Camera trajectories estimated with an off-the-shelf pose or SfM model (Pi3X or MegaSaM, as in Yume or GEM), compressed to (forward, yaw).
- (c) A latent-action model (LAPO/Genie-style) trained on the same windows, possibly with a small labelled set for grounding.
- (d) Raw low-dimensional flow statistics without PCA, e.g. mean horizontal flow and divergence.

Without at least (a) and (b), the reader cannot tell whether the PCA basis is better than, equal to, or worse than the much more standard "estimate camera pose from unlabelled video" route that prior work already uses. Sec. 2 argues that pose estimation "breaks on some videos" (Pi3X has no pose for 127/1,920 baseline rollouts), but that is a statement about generated rollouts, not about training data. Its impact on training a world model is never measured. The critic is also orthogonal to the action source and could be paired with (a) or (b).
*Resolution:* train the Default recipe, with the same critic, under (a) and (b). Report Table 1/3-style numbers. A single seed each is acceptable given the cost disclosed in Table 23.

**W2. Training target and evaluation metric share the same readout, and the critic visibly trades scene fidelity for readout agreement — Major.**
The generator is optimised, through a distilled critic, to make CoTracker-PCA read out the commanded code. Control is then scored with CoTracker-PCA. The Farneback and Pi3X cross-checks (Table 7) help, but Farneback measures the same 2D image motion. Pi3X agreement is also consistent with outputs that warp or slide textures in the right direction while not rendering a 3D-consistent scene. The quality numbers suggest this is happening to some degree (Table 4):
- Adding the critic raises geometric corruption from 2.5% to 15.8% and relocation from 1.7% to 20.0%.
- Default has much more geometric corruption (15.8%) and relocation (20.0%) than minWM (1.2% and 2.9%) (Table 3).
- Fig. 23 (row 1) and Fig. 27 (row 3) show ablation rollouts with severe warping.

The authors may reply that No Critic is mostly near-static (165/240, Table 14), so it trivially passes the quality tests. That reply is exactly the problem; see W3.
*Resolution:*
- Blinded human direction labels (and a "plausible 3D egomotion vs. image warping" judgement) on a sample of *generated* rollouts. The human labels in App. B cover only real footage.
- A 3D-consistency measure for moving rollouts, e.g. Pi3X/MegaSaM reprojection error or epipolar consistency of tracks, compared against minWM and Matrix-Game 3.0 at matched motion magnitude.

**W3. Quality and the joint pass rate are confounded with how much each model moves; the headline "statistically indistinguishable" claim is weaker than it reads — Major.**
- Relocation, HF loss and style drift all increase mechanically with the amount of realised camera motion over 6 s. Models that stay near-static are counted as control failures but score well on quality. Models that move a lot are penalised on quality. Turn matching (App. F.2) only partially equalises motion, and only for three baselines and only for turns.
- The joint pass rate therefore mixes a control/quality trade-off in a way that depends on the near-stasis threshold. App. L.3 already shows that minWM's joint pass rate ranges over 39-70% with that one threshold.
- "Statistically indistinguishable" (Abstract; Sec. 4.4) is a failure to reject, with a 95% CI of [-15.4, +13.8] points. That is not evidence of equivalence and should not be worded as parity.
- The five instruments were selected in-sample, have modest human agreement (AUC 0.68-0.78; Cohen's kappa = 0.40 for "any failure", Sec. 4.2) and are partly peer-referenced. The HF and relocation reference panels include a member of the authors' own family (App. H.4, H.6).
*Resolution:*
- Report quality conditioned on, or regressed against, realised motion magnitude, e.g. quality failure rates in bins of realised |g0| and |g1|, or for rollouts matched on realised motion across models.
- Replace "statistically indistinguishable" with an explicit CI statement, or run an equivalence test with a pre-declared margin.
- Report standard full-reference metrics on observed-motion (GT-command) continuations, where paired ground truth *does* exist: PSNR/LPIPS/FVD vs. the real continuation under its own recovered action. This would give a fidelity measure that is not in-house.

**W4. Limited novelty relative to prior ingredients — Major/Minor.**
- Low-dimensional optical-flow subspaces for egomotion are classical (Roberts et al., 2009, cited).
- Pseudo-labelling actions from unlabelled video via flow, pose or inverse dynamics is well established: VPT, Yume, GEM, latent-action models, and driving-policy pretraining from video (ACO, PPGeo; to verify).
- A frozen perception model used as a consistency reward on one-step clean estimates is close to ControlNet++ (cited). Reward-gradient fine-tuning of video diffusion models is also close (DRaFT, VADER, latent reward models; to verify).

The new piece is distilling the decoder-tracker-PCA readout into an online latent critic and using the same basis for control and measurement. This is a reasonable engineering contribution, but the paper should state the delta more precisely and test the critic's design choices, as asked in Q5.

**W5. Narrow empirical scope relative to the generality of the title and conclusion — Major/Minor.**
- One dataset (FrodoBots), one platform (a ground rover with a fixed camera mount and essentially planar 2-DoF motion), one backbone, one seed per configuration, and 5,000 steps.
- Evaluation covers 32 contexts selected to be in the *lowest-egomotion quartile* (App. F.1). Commands are a single magnitude (0.5), held constant for 6 s. Commands are never switched within a rollout, although interactive world models are usually judged on responsiveness to changing input (App. E says actions can change between chunks, but this is never evaluated).
- Generation runs at 1.1 FPS (App. E).

The conclusion "Controllable world models can be trained from video without recorded action labels" (Sec. 5) and the title's "Recovering Underlying Egomotion Bases" imply generality. The paper only shows that this holds for planar rover footage. Whether PCA still yields clean, separable axes for handheld, car, drone or game footage (6-DoF, strafing, pitch, rolling-shutter, large independent motion) is the central open question for the method's value.
*Resolution:* even one additional domain, e.g. a driving dataset or a walking/egocentric dataset, showing the recovered components and a control result. Alternatively, narrow the claims in the title and conclusion.

**W6. Reverse-motion handling relies on a curation step that is under-specified and not ablated — Minor/Major.**
- The reverse windows were found using "an earlier version of our unsupervised action encoder" (App. E). They appear to come from the *full* 2,000 h corpus, not the 88 h training subset (Sec. 4 "Setup"), and are oversampled 6x.
- The abstract's "less than 1% of the original footage" therefore describes the corpus, not what the model sees (5.9%). It also depends on a mining step that uses the method itself.
- Oversampling is not ablated (acknowledged in Sec. 5).
- Realised backward throttle is weak: about -0.2 squashed at a -0.5 command, weakening beyond about -0.5 (Fig. 2, Fig. 17a). "Learns to reverse" is supported only in sign, not magnitude.
*Resolution:*
- Define the earlier encoder.
- State exactly which hours the reverse windows come from and whether they overlap evaluation rides or cities.
- Add a no-oversampling run, or at least a 3x run.

**W7. The critic's design is not isolated — Minor.**
- The critic is conditioned on `y` (the commanded code). Input shuffling shows the code accounts for 2-6% of prediction variance (App. E), but a critic that sees the target can still bias its predictions toward it in ambiguous, high-noise regions. That bias would make `L_act` partly self-satisfying.
- Missing ablations: a critic without `y`; restricting `L_act` to low `tau`, where `x̂_clean` is informative; and an *offline* frozen latent motion regressor trained on real latents only, instead of the online critic. The last one tests whether online adaptation to generator samples is needed, or whether it mainly lets the critic co-adapt to generator artefacts.

**W8. Asymmetric no-op protocol — Minor.**
Default receives a calibrated `a_null` (Eq. 5), while baselines receive raw zero or identity inputs (App. F.2). The 0-78% no-op failure differences in Table 3 are large enough that this probably does not matter. Still, the symmetric comparison (Default with `a = 0`) should be reported.

## 4. Claims and evidence

| # | Claim (location) | Evidence | Verdict |
|---|---|---|---|
| C1 | PCA of tracked motion recovers interpretable, signed throttle/yaw axes from unlabelled video (Abstract; Contribution 1; Sec. 3.2) | Fig. 1a-d, Fig. 4, Fig. 6, Table 5 (direction AUC ≥ 0.95 vs. telemetry, humans, flow, pose) | **Supported** for FrodoBots rover footage. Magnitude correspondence is weak (Table 5, magnitude r 0.08-0.39 for throttle). Generality beyond this platform is untested (W5). |
| C2 | The critic is necessary for reliable control: 14.2% → 98.8% (Abstract; Sec. 4.1; Table 1) | Table 1, Table 4, Table 13, Figs. 8-12 | **Supported** under a fixed 5k-step budget and one seed. It comes with a quality cost (geometric corruption 2.5 → 15.8%, relocation 1.7 → 20.0%; Table 4) that the text does not discuss (W2). |
| C3 | The readout is independently validated (Contribution 3; Sec. 4.1 "Independent checks") | Human, telemetry, flow and pose agreement on *real* footage (Table 5); flow and pose agreement on generated rollouts (Table 7) | **Partially supported.** No human validation of direction on *generated* rollouts. Farneback is not independent of the image-motion objective (W2). |
| C4 | The model learns to reverse despite scarce reverse data (Abstract; Sec. 4.1) | Table 1 (0% failure on ↓), Fig. 2, Fig. 15 | **Supported in sign.** Magnitude is weak and saturates. The "<1%" framing omits the 6x oversampling and the method-based mining step (W6). |
| C5 | Response scales with command magnitude within the training support (Abstract; Sec. 4.1 "Response follows the data support") | Fig. 2, Fig. 7, Fig. 17 | **Supported for steering and forward throttle.** Backward throttle is non-monotone beyond about -0.5. Only the ablation curves on held-out windows are shown at multiple magnitudes; the cross-model benchmark uses a single magnitude. |
| C6 | Throttle and steering compose (Abstract; Sec. 4.1 "compound commands") | Table 1 diagonals; Fig. 3; Figs. 15-16 | **Supported in sign** for diagonals. The additivity implied in App. A (Eq. 13) is not tested quantitatively (e.g. response(a + a') vs. response(a) + response(a')). |
| C7 | The model holds still under a no-op (Abstract; Sec. 4.3) | Table 3 no-op column, Table 21, Table 22 | **Supported** (0% flagged; Movement 2.3 vs. real 0.0). Uses a calibrated `a_null` not given to baselines (W8). |
| C8 | Joint pass rate (57.5%) is statistically indistinguishable from the two best released models (Abstract; Sec. 4.4; Table 3; App. L.3) | Paired bootstrap CI [-15.4, +13.8] vs. minWM | **Over-stated.** This is non-significance with wide CIs, on in-house, in-sample-selected instruments, without control for motion magnitude. Baselines are evaluated zero-shot out of domain, while the authors' model is in domain (W1, W3). |
| C9 | Label-free egomotion control works without a learned latent-action model (Contribution 1; Sec. 2) | The whole paper | **Supported as an existence result.** Its advantage over LAM or estimated-pose alternatives is **not tested** (W1). |

## 5. Relation to prior work

The related-work section covers recent released interactive world models (minWM, WorldCam, Astra, Matrix-Game 2.0/3.0, LingBot, ABot-World, Yume), latent-action models (Genie, LAPO, LAPA, AdaWorld, Olaf-World) and motion-conditioned generators (Motion Prompting, FloVD, OnlyFlow). The positioning against Yume (MegaSaM-estimated trajectories) and GEM (estimated ego-trajectories) is the most relevant. That is exactly why the same-data comparison in W1 is needed.

Missing or under-discussed references, with uncertain items marked "to verify":
- **Pseudo-action / ego-motion pretraining from unlabelled driving or walking video:**
  - ACO, "Learning to Drive by Watching YouTube Videos: Action-Conditioned Contrastive Policy Pretraining" (Zhang et al., ECCV 2022; to verify): pseudo-labels steering from unlabelled video with an inverse-dynamics model.
  - PPGeo, "Policy Pre-training for Autonomous Driving via Self-supervised Geometric Modeling" (Wu et al., ICLR 2023; to verify): learns ego-motion from unlabelled driving video.
  - CityWalker (Liu et al., CVPR 2025; to verify): learns urban navigation from web walking videos with visual-odometry pseudo-actions.
  - SfMLearner (Zhou et al., CVPR 2017): unsupervised ego-motion from video.
  These are the closest "recover actions from video motion" precedents outside the generative-model literature.
- **Actionless video → actions via flow:** AVDC, "Learning to Act from Actionless Videos through Dense Correspondences" (Ko et al., ICLR 2024; to verify).
- **Driving world models with ego-action control:** GAIA-1 (Hu et al., 2023), Vista (Gao et al., NeurIPS 2024), DriveDreamer (to verify).
- **Camera control with low-dimensional parameters:** MotionCtrl (Wang et al., SIGGRAPH 2024), CameraCtrl (He et al., 2024; only CameraCtrl II is cited), Direct-a-Video (Yang et al., SIGGRAPH 2024; to verify, which I recall learns pan/zoom camera parameters without camera labels via augmentation), AC3D (to verify).
- **Reward or perception feedback on diffusion samples:** DRaFT (Clark et al., ICLR 2024), AlignProp, VADER (Prabhudesai et al., 2024), InstructVideo. Also latent reward models that score noisy latents directly, e.g. "Diffusion Model as a Noise-Aware Latent Reward Model" (to verify). The proposed latent critic is a close cousin of these and should be positioned against them.
- **Vision-based world-model evaluation:** WorldScore and the physical-consistency benchmarks (to verify) would help situate the five in-house instruments.

## 6. Questions for the authors (ordered by potential effect on my score)

1. **Same-data alternatives (W1).** Can you report Default's recipe, critic included, trained on the same 88 h with (a) recorded FrodoBots commands or telemetry and (b) Pi3X/MegaSaM-estimated (forward, yaw) as the action source, evaluated with Tables 1, 3 and 7? If the PCA basis matches (a) and beats (b), that would substantially strengthen the paper. If it does not, the contribution reduces to the critic.
2. **Human validation on generated video (W2).** Do you have blinded human direction labels (and a "real egomotion vs. warping or texture sliding" judgement) on generated rollouts from Default, No Critic and minWM? How often does a CoTracker-PCA pass coincide with a human-perceived correct egomotion?
3. **Motion-matched quality (W3).** What are the quality failure rates (relocation, HF, geometry) for Default and minWM in bins of realised motion magnitude? Is the critic's increase in geometric corruption (2.5 → 15.8%) explained by No Critic being near-static, or does it persist at matched motion?
4. **Held-out split and reverse mining (W6).** Are the 32 evaluation contexts from cities seen in training? Do any of the 632 mined reverse windows come from evaluation rides or their cities? What exactly is the "earlier version of our unsupervised action encoder"?
5. **Critic design (W7).** What happens with (i) a critic that does not receive `y`, (ii) `L_act` applied only for low `tau`, and (iii) an offline frozen latent motion regressor trained on real latents only?
6. **Paired fidelity.** For GT-command continuations of held-out windows, can you report PSNR/LPIPS/FVD vs. the real continuation for Default, No Critic and minWM? This gives a fidelity measure that is not in-house.
7. **Interactivity.** How does the model respond to command *switches* mid-rollout (e.g. forward → backward at chunk 4)? What is the latency in chunks, and how large is the transient App. F.3 mentions?
8. **Other domains.** Have you computed the PCA basis on any non-rover footage, such as dashcam, handheld walking or drone? Do the top components still separate into interpretable controls?
9. **Additivity (App. A, Eq. 13).** Can you quantify how far the realised response to a diagonal command departs from the sum of its cardinal responses?

## 7. Clarity and presentation issues

- **Fig. 2 and Fig. 7 (p. 6, p. 21):** axis labels, legends and annotations are unreadable at print size, and the No-AdaLN curve dominates the scale. Please enlarge them and consider a separate panel for No AdaLN.
- **Fig. 3 (p. 7):** the 3x3 polar wedge plots are too small to read. Panel-specific rims make visual comparison misleading, as the caption admits. A bar chart of signed median response per command would communicate the same information more clearly.
- **Table 10 (p. 19):** the "Median turn" column overlaps the right-hand column's body text.
- **Tables 22/23 (p. 33):** these two tables collide. Table 22's "Still %" column runs into Table 23's "Variant" column, and Table 23 overlaps the text "2.10.0 with CUDA 12.8...".
- **Fig. 30 (p. 45) and Fig. 31 (p. 46):** labels are illegible at print size.
- **Abstract:** "less than 1% of the original footage (approximately 6% of training samples after oversampling)" is confusing because the 1% refers to the 2,000 h corpus while training uses 88 h. State both denominators explicitly.
- **Sec. 4 "Setup" vs. Sec. 1:** generated video is played at 16 FPS while training chunks are 20 FPS. The 0.6 s vs. 0.75 s chunk durations, and how "six seconds" is defined, should be stated once, clearly.
- **Eq. 9 / `W_g`:** the text says the auxiliary group has weight 0.33 with "a separate mean over each group". App. E gives `MSE(ŷ_{1:2}) + 0.3333 MSE(ŷ_{3:8})`. Put the explicit form in the main text, since `W_c` and `W_g` differ (sqrt 2 vs. group means), which is confusing.
- **Sec. 3.2:** "throttle" is PCA's sign choice. Say explicitly whether the sign was flipped to make forward positive, or whether it came out that way.
- **Sec. 4.2 and Table 2:** say in the main text that the HF and relocation references include one model of the authors' family. Currently this is only in App. H.4/H.6.
- **Sec. 4.4:** "statistically indistinguishable" → "not significantly different (95% CI [-15.4, +13.8])".
- **Contribution 3:** "demonstrating ... stationarity" — stationarity uses a calibrated null command not available to baselines; mention this where the claim is made.
- **Impact statement:** fine. Excluding faces by manual review is appropriate.

## 8. Overall recommendation

**Score: 3 (Weak reject). Confidence: 4.**

The paper is a careful, honest and well-instrumented existence demonstration. A tracked-motion PCA basis plus a distilled latent critic yields reliable signed throttle and yaw control from unlabelled rover video, and the critic and FLIP analyses are genuinely useful. However, the paper never compares its action source against the obvious alternatives (recorded telemetry, estimated camera pose, latent actions) on the same data and backbone. Its control metric shares a readout with the training signal while the critic measurably increases geometric corruption and relocation. The parity claim with released models rests on wide CIs, motion-confounded in-house quality tests and an out-of-domain comparison. Together these leave the method's advantage over existing label-free routes unestablished.

## 9. What would move my score up by one point

- **One same-data, same-backbone comparison** in which only the action source changes, at minimum estimated-pose (forward, yaw) and recorded telemetry, both with the same critic. Report it in Tables 1/3/7 format.
- **Evidence that the control gains are not readout exploitation.** Either blinded human direction and egomotion-plausibility labels on a sample of generated rollouts, or quality failure rates at matched realised motion magnitude showing that the critic's geometry and relocation cost is not intrinsic.
- **Rewording** of the "statistically indistinguishable" headline as a CI statement.

With the first two items, I would move to 4 (weak accept).

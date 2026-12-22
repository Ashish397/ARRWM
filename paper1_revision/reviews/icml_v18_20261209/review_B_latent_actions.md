# ICML 2026 Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer background: latent action models, learning control from unlabelled video (latent-action pretraining, inverse dynamics, video world models for robots and driving), model-based RL.

---

## 1. Summary

The paper asks whether a video world model with planar egomotion control can be trained when only raw video is available: no recorded commands, telemetry, camera calibration or estimated camera trajectories are used in training. The recipe has three parts.

1. **Data-derived action space (Sec. 3.2).** CoTracker tracks a fixed 10x10 grid over each 12-frame (0.6 s) chunk. The 11 per-step displacements of the 100 points are stacked into a 200-d vector. PCA is fit over the training set, and the leading 8 scores are divided by fixed scales and passed through tanh. The first two components (PC0, 58.2% of variance, read as forward/backward "throttle"; PC1, 20.2%, read as "yaw") are the 2-d control input. A calibrated no-op command `a_null` is obtained by encoding an all-zero displacement field (Eq. 5).
2. **Conditioning plus an online latent egomotion critic (Sec. 3.1, 3.3).** Wan2.1-T2V-1.3B is adapted with LoRA and conditioned through AdaLN and action tokens. A 3D-CNN critic (59.3M parameters) is trained online to predict the frozen decoder-tracker-PCA readout of the generator's one-step clean estimate, so the decoder and tracker are never backpropagated through. The generator is then trained to make the frozen critic output the real chunk's 8-d PCA code (Eqs. 6-10).
3. **Evaluation by "action forcing" (Sec. 4).** 32 held-out low-egomotion contexts are each continued for 6 s under 8 fixed compass commands, plus a no-op. Rollouts are scored for direction sign (CoTracker-PCA readout plus an ORB/RANSAC near-static test), five quality "instruments" (DINOv2 style drift, a Qwen3-VL geometry probe, ORB relocation, RT-DETR conjuration, Laplacian HF loss) and a joint pass rate. Eight released world models (minWM, WorldCam, Astra, Matrix-Game 2.0/3.0, LingBot v2, ABot-World-0, Yume-1.5) are reported as out-of-domain "reference points, not a ranking".

The headline results:
- With the same readout, direction pass rate is 98.8% with the critic and 14.2% without it, at a fixed 5,000-step budget (Table 6, Table 1).
- The model reverses despite less than 1% reverse footage (about 6% after 6x oversampling).
- Steering and throttle compose on the diagonals (Table 1, Figs. 14-15).
- The no-op holds still (Table 22).
- The readout agrees with blinded human labels and telemetry on real footage (Table 4, AUC 0.98-0.996).
- Farneback flow and Pi3X pose give nearly the same verdicts as the readout on generated rollouts (Table 6).
- The joint pass rate (57.5%) cannot be told apart from minWM (58.3%) or Matrix-Game 3.0 (54.2%) (Sec. 4.4).

The authors state the claim as existence: "this representation suffices, not that it is preferable."

## 2. Strengths

- **A clear, minimal and signed action interface.** PCA on tracked displacement is simple, reproducible and needs no training. Unlike discrete or unanchored latent-action codes, it gives a defined origin, sign reversal and composable axes. The visualised bases (Fig. 1a,b; Fig. 5) are clean, and the agreement with telemetry is monotonic and substantial (Fig. 3; 85.7% negative throttle among windows with reverse wheel speed above 20 rpm).
- **The critic idea is sound and well engineered.** Distilling a non-differentiable perception pipeline (decoder, point tracker, projection) into an online latent critic, conditioned on flow time, is a practical way to get differentiable "did you render the motion I asked for" supervision without decoder gradients. The input-shuffling check, where the latent explains 91-96% of the critic's throttle variance (Sec. 3.3, App. E), addresses the obvious worry that the critic just reads back its conditioning code y.
- **The GT-vs-FLIP training diagnostic is genuinely useful** (Figs. 7-11). Showing that the tokens-only variant reaches high agreement on observed motion while being anti-aligned under sign-flipped commands is the right way to separate "continues context motion" from "follows the command". Latent-action and world-model papers rarely do this, and it should become standard.
- **Counterfactual evaluation is designed carefully.** Contexts are low-egomotion, so the context motion does not decide the result. Diagonals are normalised, so composition is tested at the same total command magnitude. Near-static rollouts count as failures instead of being dropped. The no-op is tested separately. The text-neutrality handling for baselines is scrupulous (App. F.2).
- **Independent checks of the readout and honest reporting.** The authors check the readout against blinded human labels (56 clips, 7,567 annotations), telemetry, Farneback flow and Pi3X. Each quality instrument is validated against human labels (Table 14). The paper reports unfavourable facts: the readout gives the model a small advantage (Table 6), the joint pass rate is not separable from minWM, the result depends on the near-static threshold (App. L.3), there is a single seed, and the run is not bit-reproducible. The per-variant compute (Table 24) is reported. The calibration is unusually honest.
- **Hard, real-world data.** FrodoBots footage includes occlusion, wet lenses, pedestrians and heavy forward bias. Learning reverse control from about 55 minutes of reverse footage is a non-trivial result.

## 3. Weaknesses (most serious first)

### W1. There is no in-domain comparison with the obvious alternative action sources, so the claimed contribution is hard to place. **Major.**

The paper frames its claim as existence: a controllable world model can be trained from unlabelled video. But existence, in the broad sense, is already established. Camera-controlled and world-model work routinely trains on trajectories estimated from unlabelled video, including SLAM/SfM poses (CameraCtrl-style training on RealEstate10K poses), MegaSaM (Yume) and estimated ego-trajectories (GEM). The paper cites these itself (Sec. 2). Latent-action models (Genie, LAPA, AdaWorld) also train action-conditioned generators from video alone. So the distinctive claim must be about *this* representation and *this* critic. That needs controlled comparisons on the same data, backbone and budget, which the paper explicitly declines to run (Sec. 1 "Scope", Sec. 5).

All eight external models differ in training data, domain, backbone and interface, and only the authors' model is evaluated in its training domain (Sec. 4, Table 2 caption). Table 1 and Table 2 therefore cannot say whether CoTracker-PCA is a better, equal or worse action source than:
- (a) Pi3X/MegaSaM pose conditioning on the same 88 h;
- (b) a latent-action model (e.g. a Genie/LAPA-style VQ or continuous LAM) trained on the same clips and grounded with a few labelled windows;
- (c) the recorded FrodoBots commands or telemetry, which exist and which the authors use for validation.

Option (c) matters most. The authors argue that commands lag by 0.4-1.0 s and are missing 12% of the time (Sec. 1). That is a reason to expect a telemetry-conditioned model to be *worse*, which is a testable and interesting claim. As written, a reader cannot tell how much of the 98.8% comes from the representation and how much from the critic, which could supervise any of (a)-(c). For example, the critic could regress Pi3X pose or a LAM code just as well.

*What would resolve it:* at minimum, one same-backbone, same-budget model conditioned on telemetry/commands, and one conditioned on estimated pose, scored under the same action-forcing protocol, each with and without the critic where applicable. A LAM baseline would be a strong addition. Without these, the contribution reduces to "this particular pipeline works on one dataset".

### W2. The critic optimises the same quantity that the main control metric measures, and the only fully independent check (humans) is missing on generated video. **Major.**

The training labels, the critic's teacher and the evaluation readout are all the CoTracker-PCA pipeline (Sec. 4.1 "Checks of the readout"). This is a Goodhart setting: the generator is explicitly pushed to produce pixels that make the tracker plus PCA report the commanded sign.

The authors mitigate this with Farneback flow (98.3%) and Pi3X (97.9%) (Table 6, Table 7). That is reassuring, but both are automatic image-motion or geometry estimators that a warped or "sliding texture" rollout could also fool. The paper states plainly that "No human has judged command direction on generated rollouts" (p. 6).

There is quality evidence consistent with readout gaming. With the critic, geometric corruption rises from 2.5% to 15.8% and relocation from 1.7% to 20.0% (Table 3, No Critic vs Default). minWM, which has no such critic, has 1.2% geometry and 2.9% relocation failures (Table 2). The authors attribute this to the fact that models which move more fail more. That is plausible, but they say they cannot separate it (Sec. 4.2).

*What would resolve it:* blinded human direction labels (throttle sign, turn sign) on a random sample of generated rollouts from Default, minWM and a couple of baselines; even 200-300 rollouts would do. Add an analysis of quality failures at *matched realised motion*, for example by binning rollouts by realised CoTracker magnitude or comparing against the real continuations of the same contexts. This would show whether the critic introduces warping beyond what motion itself causes.

### W3. Usefulness for control is untested. The "action" is an image-space motion code, not a physical or robot command. **Major.**

As a world model for robotics or model-based RL, what matters is whether the interface supports planning or policy learning, or at least maps consistently onto the robot's actuation. The paper evaluates only open-loop sign-following over 6 s.

The representation is a scene-dependent image displacement. The authors acknowledge that magnitude agreement with telemetry is weak (magnitude r = 0.38 for throttle vs human, 0.39 vs telemetry; Table 4) and that response magnitudes are "relative image-space motion" (Sec. 4.1). So the command "throttle 0.5" means different physical speeds in different scenes, through depth and the J(c) of Eq. 14. That is a real problem for planning in metric terms or for transferring a planner to a robot.

There is also no:
- inverse mapping from PCA coordinates to FrodoBots wheel and steering commands;
- closed-loop or replanning test;
- goal-reaching or trajectory-following evaluation (in the style of the NWM evaluations, Bar et al. 2025).

Generation runs at 1.1 FPS on a GH200 (App. E).

*What would resolve it:* a simple downstream test. For example, fit a small regression from (PCA throttle, yaw) to telemetry and show that following a recorded command sequence in the world model reproduces the real ride's trajectory, judged by pose error against the real continuation from Pi3X. Or run a short-horizon goal-image planning test with CEM over PCA actions. Either would turn "controllable" into "useful for control".

### W4. Generality of the recovered basis is asserted but shown on only one camera and embodiment. **Major.**

The approach depends on egomotion dominating tracked-motion variance and on PC0/PC1 lining up with throttle and yaw (Sec. 3.2, App. A, Sec. 5). On FrodoBots this holds: a single low-mounted, forward-facing camera on a slow ground robot, where forward motion shows mostly in the bottom rows of the grid (Fig. 1a). It is unclear what happens with:
- driving video with many independently moving vehicles;
- head-mounted egocentric video with pitch and roll;
- drone footage;
- manipulation video, where the "egomotion" assumption does not apply.

The paper motivates itself with "scaling world models beyond costly instrumented datasets" (Sec. 5) but demonstrates on one dataset.

*What would resolve it:* show the PCA bases and the telemetry/pose agreement (Fig. 1c,d-style) on at least one other public corpus with independent motion, such as a driving dataset with CAN/IMU or egocentric walking video with IMU. Ideally train a second model there too. Even without training, the basis-recovery analysis on a second domain would substantially strengthen the claim of scalability.

### W5. The critic is claimed to be necessary, but the ablation shows only that it helps within a short, fixed budget. **Moderate.**

All variants train for 5,000 steps (about 2.5 epochs) with no classifier-free guidance on the action (Sec. 4.1, App. E). The No Critic model is mostly near-static (165/240; Table 15). The authors word this carefully: "the critic makes control emerge within this budget, not that flow matching alone cannot learn it". But the abstract and contributions use the stronger "removing it lowers directional control from 98.8% to 14.2%" without the budget caveat in the same sentence. For a reader the key question is whether the critic is a *necessity* or an *accelerator*.

*What would resolve it:* train No Critic for 2-4x longer, or add action-CFG at inference (cheap: action dropout during training). Report the FLIP curves (Fig. 7 style) for No Critic, which are currently shown only for the conditioning-pathway ablations.

### W6. The evaluation's statistical power is limited and the quality instruments are weak. **Moderate.**

- One training seed per variant (App. L.2). The ablation conclusions ("Batch16 and No Act Tok weaken reversal", Sec. 4.1) rest on single runs, as the authors acknowledge.
- 30 contexts give bootstrap intervals about 30 points wide (Sec. 4.4). Most cross-model joint-pass comparisons are therefore uninformative.
- The quality instruments have human-agreement AUCs of 0.68-0.78 (Table 14). Cohen's kappa against humans is 0.40, and the thresholds and instruments were selected on the same annotations ("these agreements are in-sample", p. 7).
- HF and relocation are peer-relative to a panel that includes a representative of the authors' family (App. H).

Taken together, the quality and joint-pass columns of Tables 2-3 carry limited weight. This matters less if the paper's claim is control, but then the joint-pass headline in Sec. 4.4 should be de-emphasised.

*What would resolve it:* more contexts (e.g. 100 or more), a held-out human validation split for the instruments, and, if any comparative claim is kept, at least two seeds for Default and No Critic.

### W7. The framing against latent-action models is overstated. **Minor to moderate.**

Sec. 2 says latent-action codes "must be grounded with labels or inspection and do not measure realised motion, so they cannot supply the critic target". There are two issues.
- A LAM's inverse-dynamics encoder *is* a readout of realised motion from video. It can be applied to generated frames and used as a critic target in exactly the same way. Cycle-style objectives of this kind appear in some latent-action work (to verify the specific works).
- The PCA interface also needs inspection: the semantic naming of PC0/PC1 as throttle/yaw and their signs were fixed by looking at the displacement fields (Sec. 3.2, "their interpretation ... follows from the spatial structure"), and the ordering is a property of this dataset's variance.

The fair statement is that PCA gives a *continuous, signed, origin-anchored* code with a *fixed, training-free* readout. That is a real advantage, but it is not categorically different from a LAM. Recent work also shows that LAMs degrade with distractors (to verify: Nikulin et al., 2025, "Latent action learning requires supervision in the presence of distractors"). That would support the authors' motivation better than the current argument.

### W8. Limits of the reverse-motion result. **Minor.**

Reverse windows were selected with "an earlier version of our recovered throttle coordinate" (App. E) and oversampled 6x, and the oversampling is not ablated (Sec. 5). Realised reverse motion stays weaker than forward and saturates at about -0.5 (Fig. 2). The No AdaLN result shows that oversampling alone is insufficient, but it does not show oversampling is unnecessary. A Default-without-oversampling run would clarify how much of "learns to reverse from <1% footage" is due to curation.

## 4. Claims and evidence

| # | Claim | Where | Supported? |
|---|---|---|---|
| C1 | PCA of tracked displacement recovers signed throttle/yaw axes from unlabelled video | Fig. 1, Fig. 3, Fig. 5, Table 4 | **Supported on FrodoBots.** Direction AUCs of 0.98-0.996 against blinded humans, comparable to telemetry. Magnitude correspondence is weak (r of about 0.3-0.4 for throttle). Generality beyond this camera and robot is not shown (W4). |
| C2 | The online latent critic is what makes control emerge (98.8% vs 14.2%) | Table 1, Table 3, Table 6, Table 15, p. 6 | **Supported within the 5k-step, no-CFG budget**, single seed. Not shown to be necessary in general (W5). |
| C3 | The model follows commands in generated video (direction pass 98.8%) | Table 6, Table 7 | **Largely supported** by three automatic readouts, two of which are independent of training (flow, Pi3X). **No human check on generated rollouts** (W2). Only the sign criterion is tested; no magnitude requirement. |
| C4 | Learns reverse despite <1% reverse footage | Table 1 (Default ↓ 0% failure), Fig. 2, Fig. 14, App. B "Backward turns" | **Supported for sign**, with weaker magnitude. Pi3X confirms reverse in 95% of backward-turn rollouts. Depends on 6x oversampling, which is not ablated (W8). |
| C5 | Response grows with command magnitude within the training support | Fig. 2, Fig. 6, Fig. 16 | **Partially supported.** Steering is roughly monotone. Throttle is non-monotone on the reverse branch (weakens beyond -0.5). Magnitudes are in readout units, not physical units. |
| C6 | Throttle and yaw compose | Table 1 diagonals, Figs. 14-15, Table 9 | **Supported** under the sign criterion. |
| C7 | Stable no-op under a calibrated null command | Sec. 4.3, Table 22, Table 23 | **Supported** (0/32 flagged; Movement 2.3 vs real). Baselines receive uncalibrated zero inputs, so the comparison is asymmetric (acknowledged, App. F.2). |
| C8 | Quality comparable to the best released model (joint pass 57.5 vs minWM 58.3) | Table 2, Sec. 4.4, App. L.3 | **The claim is only "not separable"**, which the evidence supports. It is not evidence of equivalence (stated). Domain mismatch makes any ranking uninformative. |
| C9 | The readout is not unduly favourable to the authors' model | Table 6, Table 7, App. F.1 | **Mostly supported.** Pi3X rates Default slightly lower while most baselines rate higher, so there is a small advantage, which is acknowledged. The near-static threshold strongly affects minWM (39-70%). |
| C10 | "Controllable world models can be trained from video without recorded action labels" (Sec. 5) | Whole paper | **True for this setting**, but not new in general given pose-from-video conditioning in prior work (W1). The new part is the specific representation and critic, and that has no in-domain comparison. |

## 5. Relation to prior work

The related-work section covers recent video world models and camera-controlled generation well. Points to add or sharpen:

- **Actions or flow read back from generated video.** "Learning to Act from Actionless Videos through Dense Correspondences" (Ko et al., ICLR 2024, AVDC) infers actions from optical flow on generated videos. It is closely related to using a flow-based readout of realised motion and should be discussed.
- **Point tracks or flow as an action or policy interface:** Any-point Trajectory Modeling (Wen et al., RSS 2024), Track2Act (Bharadhwaj et al., 2024), Im2Flow2Act (Xu et al., CoRL 2024). These use tracked motion as a control-relevant intermediate representation learned from video.
- **Latent action models under distractors and continuous LAMs.** Nikulin et al. 2025 (to verify title/venue) argues LAMs fail with distractors, which directly motivates a structure-based representation like PCA. Continuous latent action models (e.g. "CLAM", Liang et al. 2025, to verify) offer signed, continuous codes and should be contrasted. Genie 2 / AdaWorld (cited) and LAPA (cited) should be compared on the readout and grounding question, not only dismissed (W7).
- **Unsupervised egomotion from video.** SfMLearner (Zhou et al., CVPR 2017) and successors recover egomotion from unlabelled monocular video. This is an alternative label-free action source of the same kind, and is more metric.
- **Camera-motion-controlled video generation.** MotionCtrl (Wang et al., SIGGRAPH 2024) and CameraCtrl v1 (He et al., 2024) train on poses estimated from unlabelled video. This is relevant to the claim that training without recorded actions is new.
- **Driving world models with ego-action control:** GAIA-1 (Hu et al., 2023), Vista (Gao et al., NeurIPS 2024). Relevant to "planar egomotion control" and to W4.
- **Reward or perception-model fine-tuning for controllability.** ControlNet++ is cited. Reward-feedback fine-tuning of video diffusion with differentiable perception rewards could also be cited (e.g. "VADER", Prabhudesai et al., 2024, to verify), since the latent critic is in effect a learned, distilled reward model.
- Roberts et al. 2009 is correctly cited as the classic flow-subspace precedent. The paper should state more explicitly that the PCA step itself is that classical idea, and that the novelty is using it as a generator's control space plus critic.

## 6. Questions for the authors

(Ordered by how much the answer could change my score.)

1. **Same-data alternatives.** Can you train, with the same backbone, data, 5k-step budget and critic machinery, (a) a telemetry/command-conditioned model and (b) a Pi3X- or MegaSaM-pose-conditioned model, and score them under action forcing? If PCA matches or beats them, the paper's case becomes much stronger. If it does not, the paper should say so. Is there a reason beyond compute that this was not done?
2. **Human direction judgments on generated rollouts.** Can you provide blinded human throttle/turn sign labels on a random sample of generated rollouts (Default, No Critic, minWM, one or two baselines)? Given that the critic directly optimises the readout, this is the one check I consider essential.
3. **Critic as accelerator vs necessity.** What happens to No Critic with 2-4x more steps, or with action CFG (with action dropout in training)? Does it eventually follow commands?
4. **Quality at matched motion.** Default's geometry and relocation failures are 6-12x those of No Critic and minWM (Tables 2-3). Can you compare quality on subsets matched by realised motion magnitude, or against the real continuations' readout, to show the critic is not inducing warps that satisfy the tracker?
5. **Downstream use.** Can the model be used for any control task, even a simple one? For example, replay recorded command sequences, mapped into PCA space by a small regression, and compare the generated trajectory against the real one by Pi3X pose error. Or plan to a goal image with CEM over PCA actions.
6. **Second domain.** Does the PCA basis recover interpretable throttle/yaw on another dataset with more independent motion (driving, egocentric walking)? How sensitive is the component ordering and sign to the camera mount and intrinsics?
7. **Held-out split.** Are the 32 evaluation contexts from rides, robots or cities seen in training? Is there any city-level hold-out?
8. **Auxiliary critic targets.** The generator is trained to match the real chunk's PC2-7 (Eq. 9), which are not given as input at test time. Does this act as a teacher-forcing leak that improves training-time agreement but not counterfactual control? What does pca2 (no auxiliaries) do at a matched budget? Table 3 suggests it hurts quality. Why?
9. **Oversampling.** What is Default's reverse failure rate without the 6x reverse oversampling?
10. What is the 1/16 factor in Eq. 8? Is the critic loss scale tuned relative to λ_act?

## 7. Clarity and presentation

- **Naming:** The title calls the method "Action Forcing", but in the body "action forcing" is the *evaluation protocol* (Sec. 4 "We evaluate by action forcing"). The training method is the PCA interface plus the latent critic. This is confusing; consider renaming one of them.
- **Abstract (p. 1):** dense and long. The 98.8% vs 14.2% figure should carry the "within a fixed 5,000-step budget, no CFG" caveat in the same sentence, as the body does.
- **Fig. 2 (p. 7) and Fig. 6 (p. 21):** axis labels, legend and tick labels are unreadable at print size. Fig. 17 (p. 36) is very small. Figs. 14, 15, 17-19 (polar wedge plots) are hard to read and to compare across models; a compact table of median g0/g1 per command (like Table 9, for all models) would convey more.
- **Table 1 vs Table 6:** the same control result appears as failure rate in one and pass rate in the other. Choose one convention.
- **Sec. 4.2 and Table 2:** the instruments are described before their definitions appear, and their weak validation (AUC 0.68-0.78, in-sample thresholds) appears only in the running text on p. 7. Put validation numbers in the Table 2 caption or a column.
- **"Squashed units", "readout units", "raw PCA-projection units"** are all used (Sec. 4.3, App. K). Define them once in Sec. 3.2 and say which is used in each figure.
- **Sec. 3.3:** that y (the conditioning code) is fed to the critic while the critic is trained on y^teach should be stated before Eq. 7, not after. Explain the role of τ more briefly.
- **Lines 289-299 / 300-301 (p. 6):** a large white gap in the left column.
- **Fig. 4 (p. 17):** command labels in the leftmost panel are illegible; consider larger text. Video links (anonymous) would help a reviewer judge control more than any instrument.
- **App. H.4 ("One original baseline, HY-World 1.5 WorldPlay, remains in the frozen reference although it is no longer evaluated"):** this is surprising and should be explained or removed from the reference panel.
- The no-op calibration (Eq. 5) is applied to the authors' model only. Say this in the main text where Table 2's No-op column is introduced, not only in App. F.2.

## 8. Overall recommendation

**Score: 3 (weak reject).** **Confidence: 4.**

The paper is careful, honest and technically sound in what it measures. The PCA-of-tracks interface plus a distilled latent critic is a neat, practical idea, and the GT-vs-FLIP diagnostic and readout validations are better than most work in this area. However, the central contribution cannot be placed without same-data comparisons to estimated-pose, telemetry or latent-action conditioning. Direction following on generated video is verified only by automatic readouts, while the generator is trained against one of them. Usefulness for control and generality beyond one rover camera are untested. As it stands, it shows that this pipeline works on FrodoBots, not why it should be preferred or that it transfers.

## 9. What would move my score up by one point

Two additions would each move me to 4, and both together would be decisive:
- **(i)** one same-backbone, same-budget, same-protocol comparison against a model conditioned on estimated camera pose (Pi3X or MegaSaM) or on the recorded FrodoBots commands, ideally with and without the critic;
- **(ii)** blinded human direction judgments on a random sample of generated rollouts from Default and minWM, showing agreement with the CoTracker-PCA verdicts.

A short downstream control test or a basis-recovery analysis on a second dataset would further strengthen the case.

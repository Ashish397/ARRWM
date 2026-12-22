# Independent controllability metrics for the Action Forcing rebuttal (AAAI-27 #40129)

Compiled 2026-10-24 from web research only. No jobs were run. Numbers come from the cited papers.
Where a page was truncated or a detail could not be confirmed, the text says so.

Local context used: `~/ARRWM/rebuttal/AAAI27_reviews.md` (cUmd W1/Q1 and the other reviewers' points) and
`~/ARRWM/rebuttal/analysis/A_summary.md` (sensor rates: gyro about 0.87 Hz as single instantaneous samples; wheel/control
data at 7.7 Hz; front camera 20 Hz; reverse is about 0.8% of 0.6 s windows; the wheel differential is unreliable for yaw while driving).

---

## 0. Bottom line

* **Both metrics cUmd names rely on a monocular SfM pose estimator (MegaSaM or ViPE) plus rule-based decoding.** Neither has a
  turnkey release that accepts arbitrary clips and arbitrary commands. Both are fully specified in their appendices,
  so either can be reimplemented in about 100–200 lines on top of MegaSaM poses.
* **WorldRoamBench uses the command to choose its thresholds.** Its threshold for each video is picked by maximising strict accuracy against
  that video's ground-truth commands (v5, App. D, Eq. 24). As a cross-check, a rebuttal should keep the
  decoding rule and fix the thresholds on **real FrodoBots clips with sensor ground truth**. That fixed-threshold version is
  actually stronger than the benchmark.
* **Recommended evidence package**, in priority order:
  1. Validate MegaSaM (fixed focal, decoding rule as in WorldRoamBench) on held-out real FrodoBots clips against wheel-RPM
     sign and gyro yaw. Report the CoTracker-PCA readout on the same clips.
  2. Run MegaSaM on the existing rollouts. Report per-model direction accuracy, abstain/failure rate, agreement (Cohen's κ) with
     the CoTracker-PCA judgment, and model-ranking agreement (Kendall τ).
  3. Run a blinded human study (about 240 clips, 5 raters) with Fleiss' κ and human-vs-instrument κ, including a targeted block on
     the Yume backward-right clips.
  4. Optionally, add WBench-style NavScore as a continuous secondary score, plus a second estimator (π³ or VGGT) to flag
     pose-estimator failures.
* All of this fits comfortably inside a few days on 4 GH200s. MegaSaM on about 2,000 clips takes roughly 1–2 GPU-days.

---

## 1. WorldRoamBench (Xu et al., AMAP CV Lab / Alibaba; arXiv **2606.31672**, v1 30 Jun 2026, v5 18 Sep 2026)

**What it is.** A benchmark for the long-horizon stability of interactive world models. It covers action following, visual stability,
physical plausibility, and memory. It has over 1,000 cases (v5; v1 said 600+) in Nature, Urban, and Indoor scenes, first and third person, with
10–60 s of continuous WASD interaction, and evaluates 10+ open and closed models. The authors also built ABot-World-0 (arXiv 2607.19191),
which they evaluate on the same benchmark. That is a conflict of interest, though not relevant to us.
Project page: worldroam.amap.com (did not resolve from here). The arXiv pages list no separate code URL, so **code release
is unconfirmed**.

**Action-following metric (§3.2 + App. C/D, v5).** This is the "action-recovery accuracy" cUmd refers to.
* **Estimator.** In v5 it is **MegaSaM with a Depth-Anything-v3 Giant depth prior**, assembled by the authors. v1 used **ViPE**. They chose it
  because it had the highest "action-decoding ceiling" of six pose pipelines (App. C, 12 models × 351 cases):
  megasam_dav3 0.795, upstream MegaSaM 0.770, ViPE (UniDepth) 0.760, ViPE+DA3 0.759, ViPE+Pi3X/MoGe-2 0.752,
  DA3 feed-forward with no bundle adjustment (BA) 0.689. The "ceiling" is the maximum strict accuracy over a grid of 31 translation × 8
  rotation thresholds. In the authors' words, it measures *recoverability*, not pose error against geometric ground truth.
  There is **no validation against ground-truth poses and no human-correlation study for the action metric** (human studies exist only
  for the physics and memory VLM judges).
* **Windowing.** One action is decoded per non-overlapping window of K = 4 frames. The relative pose is ΔP_c = P̂_{cK}⁻¹ P̂_{(c+1)K}, with
  translation expressed in the camera frame at the window start. The label is broadcast to all 4 frames. The ablation over K ∈ {1,2,4,8} found that K=4
  is enough, with diminishing gains beyond it.
* **Decoding rules.** A translation primitive fires if ‖Δt‖ > τ_move **and** the direction lies within 60° of a signed camera axis
  (z = forward/back, x = right/left). A look primitive fires if |yaw| or |pitch| > τ_rot. Yaw is ψ = atan2(−R20, √(R00²+R10²)) and pitch is
  ϕ = atan2(R21, R22). Positive yaw means look_right. If nothing fires, the label is no_op.
* **Thresholds (v5).** τ_rot = 1.0° per 4-frame window (0.25° per frame). τ_move candidates for megasam_dav3 are
  {0.0001, 0.015, 0.05, 0.3}. Upstream MegaSaM uses {0.0001, 0.008, 0.03, 0.3}, and ViPE-default uses {0.0001, 0.04, 0.1, 0.3}. The units are the
  estimator's (near-)metric scale. **The candidate is chosen per video by maximising strict accuracy against the GT
  commands** (App. D, Eq. 24). v1 also did this, sweeping Θ={0.002,0.005,0.01}×K. This is a command-informed selection, so any model gets
  the benefit of the doubt on scale.
* **Scores.** Acc_strict is the fraction of frames whose decoded action equals the command (all sub-actions of a compound must match).
  Acc_partial is the fraction of frames sharing at least one atomic sub-action. A no-op paired with a no-op counts as a match. TrajScore = 1 − (nATE_t + nATE_r)/2, using a reference path
  for each constant-action segment that keeps the model's own path length and imposes the commanded direction or shape. Both paths are resampled by arc length
  (N=60 in v1). nATE_t = clamp(ATE_t / max(L_path, 0.5)), nATE_r = clamp(ATE_r / max(Φ_total, 10°)). The FPV action score is
  (strict + partial + TrajScore)/3. The page reports that ">0.85 trajectory alignment can coexist with <65% per-frame accuracy",
  which argues for reporting per-frame direction accuracy rather than only a trajectory score.
* **Failure handling.** Videos with fewer than K frames are labelled all no_op. Trailing frames take the last label. For closed models, RAFT optical-flow onset detection is used and checked
  manually. Pose divergence gets no special handling. App. H notes that "the pose estimator itself contributes additional noise".
* **Action space.** Discrete keys W/S/A/D, J/L (yaw), I/K (pitch), compounds, and idle. Continuous magnitude is not scored, except
  implicitly through TrajScore shape.

**Applicability to our clips.**
* The action space maps directly: forward→W, backward→S, yaw-left→J, yaw-right→L, compositions→W+J and so on, no-op→idle.
  Lateral (A/D) and pitch are simply never commanded, but they can still be *decoded* and so count as errors. That is a useful cross-talk check.
* 6 s at 16 fps (about 96 frames) gives 24 windows of K=4. That is shorter than their 10–60 s, but per-window decoding does not need long clips.
  MegaSaM needs about 8 keyframes with enough motion to initialise. A no-op clip of a static camera may fail to initialise. A static clip
  should then be labelled no-op rather than treated as a failure (see §4).
* Scale: rover speed is about 0.6 m/s (A_summary: 0.0065 m/s per rpm), which is about 0.15 m per 4-frame window at 16 fps. That is well above
  τ_move=0.015–0.05 *if* the estimator's scale is metric. On generated video the metric scale comes from the depth prior and can be off by a large
  factor, which is why WorldRoamBench picks τ_move per video. Our fix is a **scale-free** translation test (forward progress divided by
  median scene depth from the same estimator), with thresholds calibrated on real clips (§4).
* Rotation: a rover turn is typically >20°/s, which is about 5° per 4-frame window. That is 5× τ_rot, so yaw direction is easy to read.
  Rotation from SfM is scale-free.
* **Verdict.** Applicable once reimplemented (rules fully specified). Use the decoding rule and K=4, **not** the per-video threshold selection.

## 2. WBench (Meituan LongCat; arXiv **2605.25874**, 28 May 2026; code https://github.com/meituan-longcat/WBench, MIT)

**What it is.** A multi-turn interactive world model benchmark. It has 289 cases and 1,058 turns, with 22 metrics in 5 dimensions. The leaderboard covers about 39 models,
including LingBot-World, Yume-1.5, and HY-World. The Navigation split has 158 cases. Actions are given to each paradigm as text prompts, 6-DoF poses, or
keyboard keys (W/S/A/D, four rotation keys, compounds such as W+←). Human alignment: 400 crowd annotators made blind pairwise
comparisons over ten aspects. The Spearman correlation between human win rates and WBench scores was ρ ≥ 0.94 for every aspect. Navigation is not among the four with ρ = 1.00.

**NavScore (App. C.4.1).** In the code this is the `navigation_trajectory` metric of the `interaction` dimension. Precompute runs "SAM2 + DA3 + MegaSAM".
* **Estimator.** MegaSaM produces camera-to-world 4×4 poses per frame for the whole multi-turn video, which are split at turn boundaries.
* **Synthetic GT for each turn.** For pure translation, the GT is a straight line along the commanded axis from the initial orientation, **with length equal to the predicted
  displacement**. If the predicted displacement is below 0.1 units, a fallback length of 1.0 is used "to penalize non-responsive models". For rotation,
  the GT is an adaptive orbit with R = chord / (2 sin(θ/2)) estimated from the prediction. First person means a heading change. If the predicted rotation is below 3°, the
  fallback is θ = 30°, R = 1. The GT is aligned to the prediction by a translation offset plus rotation. **The paper does not specify how compound actions are handled.**
* **Resampling.** Both trajectories are resampled to K = 20 arc-length points, with linear interpolation for position and Slerp for rotation.
* **Accuracy.** nATE_t = min(ATE_t / max(L_pred, 0.5), 1) and nATE_r = min(ATE_r / max(Θ_pred, 10°), 1). Acc = 1 − (nATE_t + nATE_r)/2.
  RPE is computed but excluded from the score because of "non-uniform motion profiles".
* **Consistency.** For symmetric turn pairs (W↔S, A↔D, left↔right, up↔down), each turn is normalised to its start pose and mirrored, and
  pairwise nATE gives Cons = 1 − (cnATE_t + cnATE_r)/2. If no pair exists, Cons = 1.
* **NavScore** = (Acc + Cons)/2 × 100. The paper does not discuss MegaSaM failures on generated video.

**Applicability.** The repository runs `python main.py --video v.mp4 --case case.json`, but the case schema is only described in passing
(`actions: [{turn, tokens, keyboard, mouse, duration}]` mapped to `{move, yaw, pitch}`). Running custom commands on custom clips would mean writing case files.
The case format probably expects their own initial images. Because the GT length is copied from the prediction, NavScore is **scale-free** and
penalises a wrong sign heavily: a backward motion under a forward command gives nATE_t close to 1. Our forward/backward and left/right rollouts from the same context
form exactly the symmetric pairs that the Cons term needs. Limitations for us: no stated rule for compounds, and the score mixes
direction and shape into one number, which is less readable in a 1500-character rebuttal than "% of clips whose direction matches". **Use as a
secondary continuous score, if at all.**

---

## 3. Other reference-free controllability measures (2024–2026)

### 3a. Pose and geometry estimators run on the generated clip

| Method | Type | Used for evaluation by | Strengths | Known failure modes | Cost | Sign of forward/back, yaw direction |
|---|---|---|---|---|---|---|
| **MegaSaM** (Li et al., CVPR 2025, arXiv 2412.04463) | DROID-SLAM-style differentiable BA + mono-depth priors + learned motion maps; optimises focal | WBench, WorldRoamBench v5 (with DA3), Yume training labels (Sekai) | Built for casual *dynamic* videos; uncertainty-aware BA regularises low-parallax and near-rotational sequences | Authors: fails "if moving objects dominate the entire image or if there is nothing … to track"; "cannot handle … varying focal lengths or strong radial distortion"; struggles when object and camera motion are colinear. Yume authors (2507.17744 §6.1.3) judged MegaSaM camera motion on generated videos "not sufficiently accurate" and used human evaluation instead | About 0.7–1.0 s/frame (A100) → about 1–1.5 min per 96-frame clip | Yaw: reliable (rotation is scale-free and well-conditioned). t_z sign: good with parallax; ill-conditioned for pure yaw or near-static clips. **Fixing the focal length** prevents zoom↔dolly confusion |
| **ViPE** (NVIDIA, arXiv 2508.10934) | BA + metric depth (UniDepth etc.), handles pinhole, wide-angle, 360° | WorldRoamBench v1, iWorld-Bench (2605.03941) | 3–5 FPS; near-metric depth; robust on dashcam and selfie footage per authors | About 0.76 vs 0.795 action ceiling vs MegaSaM+DA3 in WorldRoamBench App. C | Cheap | Same as MegaSaM |
| **DROID-SLAM** (2108.10869) / **DPVO** (2208.04726) | Learned dense or sparse VO | WorldScore (2504.00983; camera error from scale-invariant R/t errors); GEM (2412.11198) uses GeoCalib + metric DA-V2 + DROID-SLAM (RGB-D mode) for both pseudo-labels *and* evaluation (ADE). Note: this is the same "label pipeline = evaluator" pattern reviewers criticise in our paper | Mature and fast (DPVO real time) | Needs intrinsics; assumes a static scene; monocular scale ambiguity; rotation-only motion is a poor initialisation for DPVO. ACT-Bench (2412.05337) reports DROID-SLAM+Metric3D ADE 7.52 vs 0.81 for a trained IDM on real nuScenes | Cheap | Yaw reliable; t_z sign OK with parallax |
| **VGGT** (2503.11651), **π³ / Pi3X** (2507.13347), **CUT3R** (2501.12387), **DA3** (2511.10647), **MASt3R-SLAM** (2412.12392) | Feed-forward multi-view geometry (CUT3R recurrent; MASt3R-SLAM optimisation) | DA3 is the action reward in WorldCompass (2602.09022) and the geometric baseline in WorldReward (2609.03952); PostCam (2511.17185) found VGGT and π³ most robust on synthetic dynamic scenes | Seconds per clip; no intrinsics needed; π³ has no reference-frame dependence | Feed-forward DA3 with no BA scores lowest in WorldRoamBench (0.689 ceiling); VGGT is static-scene trained, needs sliding windows for long clips, and drifts; π³ weights are CC BY-NC | Very cheap | Yaw OK; t_z sign noisier than BA methods → **best as a second estimator / failure flag** |
| **COLMAP / GLOMAP** (CameraCtrl 2404.02101; MotionCtrl 2312.03641 used ParticleSfM) | Classical SfM; RotErr = Σ arccos((tr(R_gen R_gtᵀ) − 1)/2), TransErr = Σ‖t_gen − t_gt‖ after first-two-frame scale fix | Camera-control video papers | Interpretable | CameraCtrl: COLMAP "is not very stable" on generated video, failed clips were manually removed, and the error floor on real 16-frame RealEstate10K clips is TransErr 6.93 / RotErr 1.02. Needs reference poses (not reference-free) | CPU minutes | Poor on short, low-parallax clips |
| **Classical two-view geometry from a different tracker** (e.g. SEA-RAFT flow → RANSAC essential matrix → `recoverPose`; homography or GRIC test for rotation-only) | No learned scene priors | (Generic VO; not a benchmark standard) | Fully independent of CoTracker *and* PCA; cheirality gives the sign of t | Degenerate under pure rotation (must detect and label as "no translation"); dynamic objects; needs a focal estimate | CPU or GPU minutes | Yaw from R reliable; t direction noisy per pair but OK aggregated over 6 s |

Common failure modes across all estimators:
1. **Dynamic objects.** Pedestrians and cars on sidewalks.
2. **Low parallax or rotation-only.** Translation direction is undefined, so a "none" decision must come from a magnitude test, not from the sign.
3. **Generated artefacts.** Warping, texture swimming, and zoom-like scaling can masquerade as forward motion. A **fixed** focal length makes "zoom" impossible to explain away, so it shows up as translation or as a failure.
4. **Scale ambiguity.** Only translation *direction* and *depth-normalised* magnitude are meaningful. Metric magnitude is not.
5. **Short clips.** COLMAP-type methods fail. MegaSaM, ViPE, and DROID are fine at about 100 frames.
6. **Fisheye or radial distortion.** MegaSaM cannot model it. Validate on real FrodoBots clips at the same resize as the generated clips.

### 3b. Inverse dynamics models (IDMs) and latent-action recovery
* **Matrix-Game 1.0** (2506.18701) GameWorld Score: an IDM predicts keyboard actions and 8-direction camera moves from generated frames.
  **Matrix-Game 2.0** (2508.13009) reports keyboard 0.91 / mouse 0.95 vs Oasis 0.73 / 0.56, but states that the assessment "is designed specifically
  for Minecraft … cannot be directly applied to wild scenes". It gives no action number for YUME.
* **Vista** (2405.17398) "Trajectory Difference": an IDM trained on nuScenes estimates the trajectory from generated clips. **ACT-Bench** (2412.05337)
  ACT-Estimator (I3D + attention, trained on nuScenes ego-pose with rule-based action labels; 94% on in-distribution validation): instruction-execution consistency is Vista 30.7%, Terra 44.1%.
* **Genie ΔtPSNR** (2402.15391) needs paired ground-truth frames, so it is **not reference-free**.
* For us, an IDM trained on real FrodoBots video with **sensor** labels (wheel sign, gyro) would be independent of CoTracker-PCA. However, it needs
  training, inherits the noisy and sparse labels (reverse is 0.8% of windows, gyro is under 1 Hz), and can latch onto appearance shortcuts that generated video breaks.
  It would be a third instrument only if time remains.

### 3c. VLM judges
* **WorldReward** (2609.03952): three-way human-preference accuracy on action consistency over 760 pairs, with three annotators per pair. GPT-5.5 74.2%,
  Gemini 3.1 Pro 65.8%, Qwen3.5-27B 63.7%, the trained WorldReward 77.6%. Geometric estimators: **DA3 70.5%**, WorldMirror 68.6%. Rotation is
  hardest for VLMs. **CameraBench** (2504.15376): VLMs struggle with *geometric* camera-motion primitives, while SfM struggles with semantic ones.
  Novice humans confuse zoom-in with forward translation, and a short tutorial helps.
* Verdict: a VLM judge is not convincing as the independent instrument, because it is noisier than geometry. Use it only as optional colour.

### 3d. Human judgements as precedent
* **Yume** (2507.17744) and **Yume-1.5** (2512.22096, IF 0.836 vs Yume 0.657, Matrix-Game 0.271) score instruction following by whether videos follow
  "the intended walking direction and camera movements". Yume says it uses human evaluation because MegaSaM is not accurate enough on generated video. Rater counts are not reported.
* **Astra** (2512.08931): 20 users judge whether the motion matches the specified direction and action type.
* **WBench**: 400 crowd raters, blind pairwise comparisons, Spearman with the metric.

### 3e. Baselines' own label pipelines (for cUmd W3)
Yume converts MegaSaM trajectories (Sekai) to discrete commands. GEM labels with GeoCalib + DA-V2 + DROID-SLAM and evaluates with the
same pipeline. So "estimate the action from video, then evaluate with the same estimator" is standard practice in exactly the baselines
reviewers cite. This is worth one sentence in the rebuttal, but it does not substitute for the independent check.

---

## 4. Recommendation for the rebuttal

### 4.1 Why this combination
* cUmd explicitly asks for (a) WorldRoamBench/WBench-type measures, (b) **quantified** estimator failures, (c) the Yume backward-right
  case, and (d) blinded humans where needed. The other reviewers ask for "visual odometry, another tracker, or blinded human judgements"
  and for direction, magnitude, and model rankings to stay consistent.
* MegaSaM with WorldRoamBench decoding answers (a) and (b) with an instrument that shares nothing with CoTracker-PCA. It needs no point tracks
  and no PCA basis, and it was never used in training. Validating it against **physical sensors** on real held-out clips turns "trust the estimator" into a measured
  number. The same real-clip table also answers reviewer 3's question of whether PCA commands correspond to physical motion.
* Humans answer the "both instruments could share a bias" objection and settle the disagreement cases.

### 4.2 Automated protocol (MegaSaM primary, π³ as a failure flag)
1. **Input normalisation.** Process real and generated clips identically: 832×480, 16 fps (real 20 fps resampled), 6 s (about 96 frames).
2. **Intrinsics.** Run MegaSaM with focal optimisation on about 50 real held-out clips and take the median focal at 832×480. **Fix** that focal
   for all real and generated clips. This removes zoom-as-motion explanations. If distortion is visible, undistort with the same fixed model everywhere.
3. **Poses.** Upstream MegaSaM. Optionally swap in the DA3 depth prior if setup is quick; WorldRoamBench found it slightly better (0.795 vs 0.770).
   Second estimator: π³ (or VGGT) on the same frames.
4. **Per-window decoding**, comparable to WorldRoamBench. Use K=4 frames and ΔP_c = P_{cK}⁻¹ P_{(c+1)K} (OpenCV camera frame: x right, y down,
   z forward). Yaw ψ_c = atan2(R[0,2], R[2,2]) (positive = turn right; check the sign on real clips). Forward progress
   z_c = t_z / d_med, where d_med is the median of MegaSaM's depth map at the window start. This makes the translation scale-free.
5. **Clip-level decision**, which is what we report. Commands are constant over the rollout. Let Ψ = Σψ_c (degrees) and Z = Σz_c.
   * Yaw = right if Ψ > τ_ψ, left if Ψ < −τ_ψ, otherwise none.
   * Throttle = forward if Z > τ_z, backward if Z < −τ_z, otherwise none.
   * The 9-way label is the pair. Report **strict accuracy** (both axes correct), **per-axis accuracy**, and partial accuracy (at least one non-null
     sub-action correct) to mirror WorldRoamBench.
   * Also report window-level strict accuracy with τ_rot = 1.0° per window (WorldRoamBench's value) and τ_move from step 6, as a directly comparable number.
6. **Thresholds.** τ_ψ and τ_z are chosen once on a **calibration split of real clips** (maximise macro-F1 of the 3-way per-axis label), then **frozen**
   and reported on the real test split and all generated clips. Expect real turning at 20°/s or more (about 120° over 6 s). τ_ψ will likely land around 10–20° per clip.
   **Do not** select thresholds per video against the command; say so explicitly, since it contrasts with WorldRoamBench App. D.
7. **Failure and abstain handling**, reported per model, never silently dropped:
   * *Crash or no output* → FAIL.
   * *Divergence* → FAIL, if any window has |ψ_c| > 30° or z_c > 5× the clip's median |z_c| (a pose jump).
   * *Estimator disagreement* → ABSTAIN, if MegaSaM and π³ disagree on the sign of a non-null axis.
   * *Static clip* → a valid "none/none" decision rather than a failure (MegaSaM can fail to initialise with no motion). Use a pixel-motion check to decide (median frame-difference
     or flow magnitude below a threshold set on real stopped clips).
   * Report three numbers per model: decided rate, accuracy on decided clips, and accuracy with FAIL/ABSTAIN counted as wrong (a lower bound).
     Higher failure rates on baselines quantify the paper's "deformed scenes" claim instead of asserting it.
8. **Magnitude**, optional, scale-free. Within each context, compute the Spearman correlation between commanded |throttle| or |yaw| levels and Z or Ψ. Ψ is in physical degrees, so
   it can also be compared with the real gyro (deg/s) range.
9. **Cross-instrument agreement.** On the identical generated clips, compute the Cohen's κ between CoTracker-PCA decisions and MegaSaM decisions per axis,
   per-model accuracy under each instrument with context-level bootstrap 95% CIs (32 contexts), and Kendall τ between the two model rankings.

### 4.3 Validating the estimator on real held-out FrodoBots clips
* **Source.** Rides **not used in training** (the held-out ride(s) used for evaluation contexts plus other excluded rides). Cut 6 s clips. For reverse classes, accept
  clips where at least 80% of the windows reverse, or use 3 s clips if 6 s reverse is too rare (reverse is about 0.8% of 0.6 s windows).
* **Throttle ground truth.** Mean wheel RPM (all four wheels) over the clip. Forward if > +40 rpm, backward if < −40, stopped if |rpm| < 5 throughout.
  Discard 5–40 and mixed-sign clips. Wheel RPM is a motor response rather than an independent body sensor (A_summary). It is still the right
  reference for the **sign** of translation; mention the caveat.
* **Yaw ground truth.** The gyro is the independent body sensor but samples at only about 0.87 Hz (about 5 instantaneous samples per 6 s). A turn label needs
  all samples with the same sign and a mean |yaw| > 20°/s. A no-turn label needs all |yaw| < 5°/s and |steer cmd| < 0.1. Use the recorded steering command only
  to reject contradictions. Do **not** use the wheel differential while driving (52% sign agreement because of slip).
* **Size.** Stratify the 9 classes, about 40 clips each where available (reverse+turn will be fewer; report the n). Split
  calibration/test 50/50 by ride. That gives about 360 clips, about 6 GPU-hours of MegaSaM.
* **Report** for MegaSaM and for the CoTracker-PCA readout on the same clips: per-axis accuracy, the 3×3 confusion for throttle and yaw,
  Cohen's κ vs sensors, and fail/abstain rate. Report separately the "spin-in-place" (pure yaw) and "drive+turn" strata, which are the rotation-only and compound
  cases the paper says are hard.
* **Estimate.** About 1 GPU-day for 360 real clips plus about 1,700–2,000 generated clips (32 contexts × 9 commands × 6–7 models) with MegaSaM at roughly 1–1.5
  min per clip. π³ adds minutes. On 4 GH200s that is under one day of wall time.

### 4.4 Blinded human study (small; can run in parallel)
* **Clips.** 216 generated clips (9 commands × 4 systems [ours, minWM, Yume, one of Matrix-Game 2.0 or LingBot-World] × 6 random
  contexts), plus a **targeted block** of the Yume backward-right clips (all 32, or 16), plus 24 **real held-out clips with
  sensor GT** as gold items. That is about 260–270 clips.
* **Face rule (ARRWM/CLAUDE.md).** Every clip shown to raters must come from ride segments without visible human faces. This covers the real gold
  clips and the generated rollouts, since those start from real context frames. Select by review and swap out offending windows. Do not blur.
* **Raters.** 5 people outside the project who do not know the model identities or the hypothesis. 3 is the minimum.
* **Blinding.** Same resolution, fps, and length for all clips; strip watermarks; no command shown; randomised order per rater; model identity hidden.
* **Question format.** Two forced-choice questions, each with an explicit "can't tell" option:
  * Q1: "Over the clip, does the camera move **forward**, **backward**, or **neither**?"
  * Q2: "Does it turn **left**, **right**, or **not turn**?"
  * Optional Q3: "Is the scene geometrically broken (warping/melting) so that motion is unreadable?" (yes/no)
* **Training.** Before starting, a short 6-clip tutorial with answers on real clips that are not in the test. CameraBench shows that a tutorial reduces zoom/forward confusion. Each rater needs about 1 hour.
* **Statistics.**
  * Inter-rater agreement per axis: Fleiss' κ (or Krippendorff's α, nominal) with a clip-bootstrap CI.
  * Human-majority accuracy vs command per model, with context-bootstrap CIs.
  * Rater accuracy on the real gold clips (rater reliability).
  * Cohen's κ between the human majority and each instrument (CoTracker-PCA, MegaSaM) on the same clips.
  * For the Yume backward-right block, how many clips humans call backward, how many MegaSaM calls backward, and how many the PCA readout calls backward. This settles the
    SIFT-contraction disagreement. Contraction is confounded by rotation flow during turns, and pose estimation separates R from t.
  * Ties and "can't tell" answers are reported, not imputed.

### 4.5 What to write (fits 1500 characters to cUmd; adapt for the others)
Template, with numbers to fill in:

> *Independent readout.* We re-scored all rollouts with MegaSaM camera poses (never used in training), decoded with
> WorldRoamBench's §3.2 rule (4-frame windows, 60° axis cones). Unlike its per-video threshold selection against the
> command, we froze the thresholds on real held-out FrodoBots clips against wheel-RPM sign and gyro yaw. On those clips MegaSaM gets throttle sign __% and yaw
> sign __% (CoTracker-PCA: __% / __%). Failures are now quantified: MegaSaM fails or abstains on __% of real clips, __% of
> ours, __% of Yume. On decided rollouts, strict accuracy is ours __% vs minWM __% / Yume __%, with model ranking Kendall τ=__ vs
> the PCA readout and per-axis κ=__. A blinded study (5 raters, __ clips, Fleiss κ=__) gives ours __% vs __%. Yume
> backward-right: humans call __/32 backward, MegaSaM __/32, PCA 1/32. The SIFT contraction (21/32) is driven by rotation
> flow during the turn [or: confirmed — we correct Table X]. WBench-style NavScore: ours __ vs __.

If the independent instruments disagree with the PCA readout for some baseline, report it and correct the claim. Reviewers
reward the correction more than they penalise it.

---

## 5. Sources
- WorldRoamBench: https://arxiv.org/abs/2606.31672 (v1 HTML https://arxiv.org/html/2606.31672v1; v5 https://arxiv.org/html/2606.31672v5)
- WBench: https://arxiv.org/abs/2605.25874 ; https://github.com/meituan-longcat/WBench ; https://meituan-longcat.github.io/WBench/
- WorldCompass: https://arxiv.org/abs/2602.09022 ; WorldReward: https://arxiv.org/abs/2609.03952
- ABot-World-0: https://arxiv.org/abs/2607.19191 ; iWorld-Bench: https://arxiv.org/abs/2605.03941
- MegaSaM: https://arxiv.org/abs/2412.04463 ; ViPE: https://arxiv.org/abs/2508.10934 ; DROID-SLAM: https://arxiv.org/abs/2108.10869 ;
  DPVO: https://arxiv.org/abs/2208.04726 ; VGGT: https://arxiv.org/abs/2503.11651 ; π³: https://arxiv.org/abs/2507.13347 ;
  CUT3R: https://arxiv.org/abs/2501.12387 ; DA3: https://arxiv.org/abs/2511.10647 ; MASt3R-SLAM: https://arxiv.org/abs/2412.12392
- CameraCtrl: https://arxiv.org/abs/2404.02101 ; MotionCtrl: https://arxiv.org/abs/2312.03641 ; WorldScore: https://arxiv.org/abs/2504.00983 ;
  PostCam: https://arxiv.org/abs/2511.17185 ; CameraBench: https://arxiv.org/abs/2504.15376
- Yume: https://arxiv.org/abs/2507.17744 ; Yume-1.5: https://arxiv.org/abs/2512.22096 ; Astra: https://arxiv.org/abs/2512.08931 ;
  GEM: https://arxiv.org/abs/2412.11198 ; Matrix-Game: https://arxiv.org/abs/2506.18701 ; Matrix-Game 2.0: https://arxiv.org/abs/2508.13009 ;
  Matrix-Game 3.0: https://arxiv.org/abs/2604.08995 ; LingBot-World: https://arxiv.org/abs/2601.20540
- Vista: https://arxiv.org/abs/2405.17398 ; ACT-Bench: https://arxiv.org/abs/2412.05337 ; Genie: https://arxiv.org/abs/2402.15391 ;
  NWM: https://arxiv.org/abs/2412.03572 (evaluates planned trajectories, not poses recovered from generated video)
- FrodoBots-2K card: https://huggingface.co/datasets/frodobots/FrodoBots-2K (front camera 1024×576 at 20 fps; control at 10 Hz "ideal"; gyro 1 Hz)

Unverified or not found: a WorldRoamBench code repository; how WBench handles compound actions; whether Yume-1.5's IF score is human-rated;
Matrix-Game 3.0 and LingBot-World's own action-accuracy protocols.

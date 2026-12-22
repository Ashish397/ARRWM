# ICML 2026 Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer expertise: latent action models, learning control from unlabelled video (latent-action pretraining, inverse dynamics, video world models for robots and driving), model-based RL.

---

## 1. Summary

The paper trains an action-conditioned video world model on real rover footage (FrodoBots-2K, about 88 h, 11 cities) without using recorded actions, telemetry, camera calibration or SfM poses. The action space comes from the data itself. CoTracker tracks a fixed 10x10 grid over 12-frame (0.6 s) chunks. The mean per-point displacements form a 200-d vector m. PCA over the training set gives a basis. The first two components (58.2% and 20.2% of variance), after tanh squashing, are used as signed throttle and yaw commands. The top eight components form a richer motion code y (Sec. 3.2, Fig. 1, Fig. 6).

Wan2.1-T2V-1.3B is adapted with LoRA, and the commands enter through AdaLN and action tokens. The paper adds an online "latent egomotion critic", a 59.3M-parameter 3D CNN. It is trained to predict the frozen decoder, tracker and PCA readout of the one-step denoised estimate x̂_clean. It takes x̂_clean, the flow time and y as inputs. The generator is then regressed so that the frozen critic's output on its x̂_clean matches the real chunk's code y (Eqs. 6-10). This avoids backpropagating through the VAE decoder and CoTracker. Rare reverse-motion windows (about 55 min) are oversampled six times.

Evaluation uses "action forcing": 32 low-egomotion held-out contexts (30 after excluding two wet-lens contexts) are each continued for 6 s under eight constant compass commands. A rollout passes control if every commanded axis moves with the right sign under the same CoTracker-PCA readout and the rollout is not near-static. Five automated quality instruments are added: DINOv2 style drift, a Qwen3-VL geometry probe, ORB-RANSAC relocation, an RT-DETR conjuration detector and Laplacian high-frequency loss. Each instrument is checked against human labels.

The headline results are:
- 98.8% directional control for the default model, against 14.2% without the critic (Table 1).
- Independent agreement of the control readout with optical flow and Pi3X pose (Table 7), and with human labels and telemetry (Table 5).
- A joint control-plus-quality pass rate of 57.5%. This is statistically tied with minWM (58.3%) and Matrix-Game 3.0 (54.2%), and ahead of six other released world models (Table 3, App. L.3).

The paper frames its contribution as an existence result: label-free egomotion control can be learned from real unlabelled video. It does not claim to beat labelled supervision.

## 2. Strengths

1. **A simple, interpretable, signed action space whose readout is checked carefully.** PCA of tracked displacement is cheap and needs no learned action model. It gives axes with a sign and an origin, which latent action models (LAMs) usually lack. The authors validate it seriously:
   - blinded human labels (AUC 0.996 for throttle and 0.980 for yaw, on 5,588 windows);
   - rover wheel speed and gyro on 1,258 rides (Fig. 1c,d and Fig. 4);
   - Farneback flow and Pi3X pose (Table 5).

   The signed correlation with telemetry holds across nine location groups (App. B).
2. **The control result is real under several readouts.** For the default model, control pass rates are 98.8% under CoTracker-PCA, 98.3% under flow and 97.9% under Pi3X pose (Table 7). This largely answers the obvious worry that the generator learned to fool its own training readout. The GT-versus-FLIP training curves (Figs. 8-12) are a good diagnostic: they separate continuation of context motion from real command following. The tokens-only variant (Fig. 10) shows clearly why GT agreement alone misleads.
3. **Reverse motion is learned from very little data.** Reverse windows are under 1% of the footage (about 6% after oversampling). The model still reverses under pure and diagonal backward commands with 0% failure (Table 1). The Fig. 2 response curves honestly show that throttle saturates and weakens beyond the training support.
4. **Evaluation design is careful.** Choosing low-egomotion contexts stops models scoring "control" by continuing context motion. Near-static rollouts count as control failures. Turn-matching for three baselines, prompt neutralisation for the no-op test and the threshold sensitivity analysis (21 settings, App. L.3) all show care. The paper also reports baseline-favourable readouts openly (Table 7: Matrix-Game 2.0 scores 100% under pose).
5. **Statistics and limitations are reported honestly.** The paper states single seeds, gives context-level bootstrap CIs and calls the minWM and Matrix-Game 3.0 comparisons ties. It says the quality instruments were selected in-sample and that κ=0.40 is not independent validation. The Limitations paragraph (p. 8) is candid.
6. **Reproducibility detail is strong**: sampler, seeds, baseline interface mappings (App. F.2, Tables 10-12) and compute (Table 23).

## 3. Weaknesses (most serious first)

**W1. No same-data, same-backbone comparison of the action representation (major; this is the main issue for me).**
The paper's central contribution is the action representation: tracker plus PCA, instead of a learned latent action model or estimated camera pose. Yet no experiment holds the data, backbone and training budget fixed and changes only the action source. The external baselines differ in training data, domain, resolution, frame rate, backbone and interface (Sec. 4, "Comparisons"; Table 8). So Table 3 cannot tell whether PCA actions matter, as the authors acknowledge (App. L.3). Related work (p. 3) argues against camera-pose labels (Yume via MegaSaM, GEM) and LAMs (Genie, LAPO, LAPA, AdaWorld). But the paper never shows that its representation does better, or as well at lower cost, on FrodoBots. Three alternatives fit directly into the existing pipeline:
- (a) a pose-derived action variant, using Pi3X or MegaSaM yaw and forward translation per chunk as the 2-d action, with the same critic using a pose readout;
- (b) a LAM baseline (a LAPO- or Genie-style IDM/FDM trained on the same 88 h), with commands grounded by a small mapping;
- (c) as an upper reference, the recorded commands or telemetry that FrodoBots provides, which the paper deliberately withholds.

A single run of (a) or (b) on the existing infrastructure (about 860 GPU-h per variant, Table 23) would show whether the gain comes from the action space or from the critic. **Resolution:** add at least one of (a) or (b), evaluated with the same action-forcing protocol and the three readouts of Table 7.

**W2. The critic's necessity is confounded with an under-trained budget, and simpler alternatives are untested (major).**
"No Critic" fails 85.8% of commands (Table 1). Of its 240 rollouts, 165 are near-static (Table 14). Together with the low-egomotion context selection, this suggests the No Critic model mostly ignores the action and copies the static context after 5,000 steps. The abstract and introduction present 14.2% versus 98.8% as showing that the critic is needed. The main text does add "under a fixed training budget", but no longer No Critic run or training curve is shown. Two cheap, standard ways to strengthen weak conditioning are also untested:
- classifier-free guidance on the action (the paper samples with guidance scale 0, App. F.1);
- loss reweighting.

The critic is also only ever trained with observed commands, since y is the real chunk's code. So it acts as an auxiliary motion-consistency loss, close to ControlNet++-style cycle consistency, not as counterfactual supervision. **Resolution:**
- the GT/FLIP training curves for No Critic (Fig. 9 format);
- No Critic trained two to three times longer, or until its FLIP agreement plateaus;
- No Critic with action CFG at inference.

If the critic still dominates, the claim becomes much stronger.

**W3. Usefulness for control is untested; there is no downstream use and no paired action-conditioned prediction accuracy (major).**
The title and abstract say "controllable world models", but the paper shows only sign-level command following for 6 s under constant commands. There is no planning, no policy evaluation, no IDM pseudo-labelling for policy learning and no closed-loop use (Limitations, p. 8). From a model-based RL or robotics view, the unanswered question is whether the PCA command maps to robot actions well enough to plan with. Fig. 1c shows a monotone but strongly nonlinear map with wide interquartile ranges in reverse.

The paper also says no paired ground truth exists (Sec. 4.2). That holds for counterfactual commands. It does not hold for the GT-command condition already used in Figs. 8-12: those rollouts can be scored against the real held-out continuation with LPIPS, PSNR, FVD or flow error. One caveat: the GT code is extracted from the future frames, so it carries some future information. Alternatively, a small regression from telemetry commands to PCA coordinates would allow conditioning on recorded robot commands and scoring against the real future. That would be the most convincing test of "real and useful" control. **Resolution:** add a held-out paired-prediction evaluation (GT codes, and ideally telemetry mapped to PCA) for Default and No Critic. Ideally also add one small downstream use, such as ranking candidate command sequences by predicted goal-image similarity.

**W4. The control criterion is weak, and magnitude claims use a readout whose magnitudes are poorly validated (major/minor).**
A rollout passes control if each commanded axis has the correct sign and the rollout is not near-static (Sec. 4.1). Three things are not tested:
- leakage into uncommanded axes (does a pure throttle command also induce yaw?);
- the proportionality of diagonal composition;
- magnitude accuracy.

The magnitude claims ("scales its response with command magnitude", Abstract; Figs. 2 and 7) rest only on the CoTracker-PCA readout. On real footage, the PCA throttle magnitude correlates with Pi3X translation magnitude at r = 0.08, with telemetry at 0.39 and with humans at 0.38 (Table 5). **Resolution:**
- report the off-axis response for pure commands (for example |g1| under ↑/↓ and |g0| under ←/→) for all models;
- report magnitude response curves under Pi3X pose or flow as well as CoTracker-PCA;
- weaken the magnitude wording to "monotone response in readout units".

**W5. Asymmetries in the quality references and cross-model protocol (minor/major for the joint-pass headline).**
- HF degradation is scored against a frozen median panel that includes the candidate when it is a panel member (App. H, p. 24). Default (or the ablation being scored) is always a member. minWM, Yume, WorldCam, Astra and Matrix-Game 2.0 are original members. LingBot v2, Matrix-Game 3.0 and ABot-World-0 are not (App. H.4, p. 28). Being in the median pulls a model's own score towards zero. So the HF column (and through it the joint pass rate) may favour panel members, including Default. The panel also contains HY-World 1.5 WorldPlay, which is no longer evaluated. **Resolution:** recompute HF with leave-self-out medians for everyone and report the changed Table 3.
- Our model gets a calibrated null command a_null (Eq. 5). The baselines get their raw zero or identity inputs (App. F.2). The offset is small, but the treatment is asymmetric.
- Three of the eight test commands contain a backward component, and several baselines' released benchmarks do not exercise backward input (App. F.2, Matrix-Game 2.0). The "All" control column therefore leans towards the capability this paper targets. A forward-only and turn-only breakdown of joint pass rate would help.
- The quality instruments have modest validity (AUC 0.68-0.78, chosen in-sample; Table 2) and the overall flag agrees with humans at κ=0.40. The joint-pass ranking among the top three is therefore weakly identified; the paper already reports them as tied.

**W6. Single seed, and ablation claims beyond Critic and AdaLN are within noise (minor/major).**
The rollout-level bootstrap CIs are about ±15 points (App. L.3). Training is not bit-reproducible (App. L.2). The ablation ordering in Table 4 (pca4 42.1, pca2 32.9, Batch64 54.6, Batch16 22.1, No Act Tok 32.9) and statements such as "removal of action tokens weaken reversal: they fail 20-30% of pure backward" (p. 6, from 30 rollouts and one run) are therefore not well supported. A three-seed replication of everything is unaffordable. But one extra seed of Default and of one ablation (for example No Act Tok) would show whether the seed-to-seed spread is comparable to the ablation gaps. Otherwise, mark the ablations as indicative.

**W7. Scope of the method and of the generality claims (minor for the paper, but it limits significance).**
- The PCA basis works because a forward-facing camera on a 2-DOF ground robot produces a low-rank, globally coherent flow field. The method recovers camera egomotion only, not agent-object interaction or manipulation actions, which LAMs target. One dataset, one backbone, two axes and a 6 s horizon are shown.
- The closing sentence "Controllable world models can be trained from video without recorded action labels" (p. 8) and the Abstract's "can both be recovered from unlabelled real-world video" read more generally than the evidence supports. Prior camera-pose-from-video systems (Yume, GEM, cited) arguably already showed label-free egomotion control from real video, using SfM instead of PCA.
- **Resolution:** scope the claims to planar ground-robot egomotion, or show a second dataset or camera (for example a walking or driving dataset) with a re-fitted PCA basis.

**W8. Reverse-window curation is a hidden design choice (minor).**
Reverse windows were selected by "an earlier version of our unsupervised action encoder" (App. E, p. 16). Sec. 4 (p. 5) says they were "found by their recovered throttle coordinate". The 6x oversampling is not ablated (p. 8), yet reverse control is a headline result. The selection is still label-free, but this curation step matters. **Resolution:** reconcile the two descriptions, and ideally report Default without oversampling.

## 4. Claims and evidence

| # | Claim | Where | Supported? |
|---|---|---|---|
| C1 | Tracker plus PCA recovers signed, interpretable throttle and yaw axes from unlabelled video | Fig. 1, Fig. 4, Fig. 6, Table 5 (pp. 2, 14, 17) | **Supported.** Monotone relationship with telemetry, high direction AUC against humans and telemetry. Magnitude validity is weak (Table 5, magnitude r 0.08-0.39 for throttle). |
| C2 | The critic raises directional control from 14.2% to 98.8% | Abstract; Table 1; Table 4 | **Supported as measured, at a fixed 5k-step budget.** Not shown to be necessary, since No Critic is mostly near-static (Table 14: 165/240) and there is no longer-training or action-CFG control (W2). |
| C3 | Control is real, not an artefact of the training readout | Table 7 (p. 15), Sec. 4.1 "Independent checks" | **Largely supported** for sign-level control: flow 98.3%, pose 97.9%. |
| C4 | The model learns to reverse despite less than 1% reverse footage | Table 1 (↓ rows 0%), Fig. 2, Fig. 15 | **Supported** for sign under command 0.5. Magnitude is readout-only, and oversampling is not ablated (W8). |
| C5 | Response scales with command magnitude within the training support | Fig. 2, Fig. 7 (p. 21), Fig. 17 | **Partially supported.** Shown only in CoTracker-PCA units, whose magnitude validity is weak (W4). Throttle saturates and reverses trend beyond about −0.5. |
| C6 | Throttle and steering compose | Table 1 diagonal rows, Figs. 15-16 | **Supported at sign level** (0-7% failure on diagonals). Proportional composition and off-axis leakage are untested. |
| C7 | Stable no-op | Sec. 4.3, Tables 3-4 (No-op column), Table 21 | **Supported.** 0/32 flagged; Movement 2.3 against minWM 3.0 and MG2 2.1. |
| C8 | Joint pass rate statistically tied with the two best released models | Table 3, App. L.3 | **Supported as stated (tie).** Subject to HF reference asymmetry (W5) and to sensitivity to the near-stasis threshold (minWM 39-70%). It does not isolate the effect of action supervision, as the authors note. |
| C9 | Generality: "controllable world models can be trained from video without recorded action labels" | p. 8 conclusion | **Overstated** for one dataset, one camera type, two egomotion axes and 6 s rollouts (W7). |
| C10 | AdaLN and action tokens are both needed; larger batch and more critic components help reversal | Table 4, Table 13, Figs. 12-14 | **No AdaLN: supported** (50.8% failure). Other orderings are within single-seed noise (W6). |

## 5. Relation to prior work

The cited work is broad on video world models (Genie, Matrix-Game, Yume, WorldCam, minWM, Astra, LingBot, NWM, GameNGen, DIAMOND) and on motion-conditioned generation (Motion Prompting, FloVD, OnlyFlow, ControlNet++). Points I would like added or discussed:

- **Latent action models, empirically.** LAPO (Schmidt & Jiang), LAPA (Ye et al.), Genie, AdaWorld and Olaf-World are cited, but none is run on FrodoBots (W1). Given the paper's positioning, at least one LAM baseline on the same data is expected.
- **Using point tracks or flow as the action or interface for control.** These are the closest conceptual relatives for "tracks as an action space":
  - AVDC, "Learning to Act from Actionless Videos through Dense Correspondences" (Ko et al., 2023), which recovers actions from generated video via flow;
  - ATM, "Any-point Trajectory Modeling" (Wen et al., 2023);
  - Track2Act (Bharadhwaj et al., 2024).

  They should be discussed even though their domains differ (to verify exact framing).
- **Label-free action recovery for navigation from video.** Two navigation works (details to verify) recover actions from in-the-wild video:
  - CityWalker (Liu et al., CVPR 2025), which learns urban navigation from web walking videos with estimated motion;
  - Hirose et al. (2025), "Learning to Drive Anywhere with Model-Based Reannotation", which I believe also uses FrodoBots-2K and relabels its actions.

  Both are directly relevant to whether PCA labels beat pose or IDM relabelling on this very dataset.
- **Reward or critic fine-tuning of diffusion models in latent space without decoding.** Two examples (to verify exact methods) are latent reward models or noise-aware latent reward models for preference optimisation (e.g., "Diffusion Model as a Noise-Aware Latent Reward Model", 2025) and differentiable-reward video fine-tuning such as VADER (Prabhudesai et al., 2024). The critic in Eqs. 7-9 is closely related, and the novelty claim of contribution 2 should be placed against these.
- **Classical egomotion subspaces.** Roberts et al. (2009) is cited. The broader line on linear flow subspaces for egomotion (e.g., Heeger & Jepson's subspace methods) would ground the claim that the leading components are egomotion.
- **Classifier-free guidance on actions** is the standard way to strengthen weak action conditioning in diffusion world models (several cited baselines use it). It should be discussed as an alternative to the critic.

## 6. Questions for the authors (most score-relevant first)

1. Have you trained a same-data, same-backbone variant whose 2-d action comes from estimated camera pose (Pi3X/MegaSaM yaw and forward translation) or from a LAM (LAPO/Genie-style) trained on the same 88 h? What does it score under the Table 1, Table 3 and Table 7 protocols? Without this, what evidence shows that the PCA action space, rather than the critic, is the key ingredient?
2. What do the GT and FLIP training curves look like for No Critic (Fig. 9 format)? Does No Critic reach comparable control with two to three times longer training, or with classifier-free guidance on the action at inference? 165 of its 240 rollouts are near-static (Table 14). Is its failure mostly ignoring the action?
3. Under GT-code conditioning on held-out rides, what are LPIPS, PSNR and FVD against the real continuation for Default and No Critic? Can you condition on recorded FrodoBots commands mapped into PCA space by a small regression, and report prediction error against the real future? This would directly test whether the control is useful for a robot.
4. What is the off-axis leakage under pure commands (yaw response to ↑/↓, throttle response to ←/→)? What do the magnitude response curves (Figs. 2, 7, 17) look like under Pi3X pose rather than CoTracker-PCA, given the r = 0.08 magnitude correlation with pose on real footage (Table 5)?
5. How does Table 3 change if HF uses a leave-self-out median for every model, so that panel members (Default, minWM, Yume, WorldCam, Astra, MG2) and non-members (LingBot v2, MG3, ABot) are treated alike?
6. The critic targets y_teach computed on decoded one-step estimates x̂_clean. At high noise levels these are blurry, so CoTracker output is likely unreliable. How does critic accuracy vary with τ? Is the generator loss weighted or truncated by τ?
7. How were reverse windows actually selected: by the final PCA readout (Sec. 4) or by "an earlier version of our unsupervised action encoder" (App. E)? What happens to reverse control without the 6x oversampling?
8. Joint pass rate restricted to forward and turn commands (excluding the three backward-containing commands): how do Default, minWM and Matrix-Game 3.0 compare?
9. Do you expect the PCA basis to transfer across camera mounts or intrinsics? Have you tried fitting it on one city or subset and applying it to another?

## 7. Clarity and presentation

- The term "action forcing" (title) is never defined in the main text. "Counterfactual action forcing" first appears in contribution 3 (p. 2). Please define it in Sec. 4.
- Fig. 2 (p. 6) is far too small: axis labels, legend and support markers are unreadable in print. Fig. 3 (p. 7) and Fig. 30 (p. 45) have the same problem.
- Table 10 (p. 19) overlaps the right-hand text column: the "Median turn" column runs into the Astra paragraph.
- Table 22 and Table 23 (p. 33) overlap: the "Still %" column collides with the "Variant" column of Table 23.
- The reverse-window selection is described inconsistently between p. 5 and p. 16 (see Q7).
- The abstract's "lowers directional control from 98.8% to 14.2%" is clear. But Table 1 reports failure rates (1.2 and 85.8), and Table 3 mixes failure rates with a pass rate ("Joint"). A note in the captions about which direction is better would help (Table 3 does say this, Table 1 partly).
- The frame-rate bookkeeping is confusing: training at 20 FPS (12-frame chunk = 0.6 s), output played at 16 FPS (12 frames = 0.75 s), and actions in per-frame displacement. Please state once, early, that all control quantities are per generated frame, and how baselines with different native frame rates are normalised (currently only in App. F.1).
- Eq. 9 and App. E describe W_g twice with slightly different notation (a weight matrix with per-group means, against two MSE terms with coefficient 0.3333). Please unify.
- The HF and relocation reference panel (App. H, "Family-balanced reference"; H.4) is hard to follow. A small diagram or table listing which models are panel members, and whether self is excluded per instrument, would help.
- p. 9 is almost empty after the Impact Statement. This is fine, but the space could hold a larger Fig. 2.

## 8. Overall recommendation

**Score: 3 (weak reject). Confidence: 4.**

The paper shows convincingly, with independent readouts, that a video diffusion model fine-tuned on unlabelled rover video with a tracker-PCA action space and a latent critic follows signed throttle and yaw commands, including rare reverse motion. The work is careful and honestly reported. However, the key contribution (this action space plus critic, against learned latent actions or pose-derived labels) is never compared on the same data and backbone. The critic's necessity is not separated from an under-trained or unguided baseline. The usefulness of the control for any downstream decision-making is untested, so the result reads as a well-validated existence proof in a narrow 2-DOF setting rather than a demonstrated advance in learning control from video.

## 9. What would move my score up by one point

One same-data, same-backbone comparison against an alternative label-free action source would move me to 4:
- (a) either pose-derived actions (Pi3X/MegaSaM) or a LAPO/Genie-style latent action model trained on the same 88 h;
- (b) evaluated under the paper's own action-forcing protocol and the three readouts of Table 7.

It must be paired with a No Critic control that rules out under-training: either No Critic trained longer, or No Critic with classifier-free guidance on the action. Together these would show that the action representation and the critic are each responsible for the control, rather than the budget or guidance setting.

A paired, held-out prediction evaluation under GT or telemetry-mapped commands would further strengthen the "useful for control" case.

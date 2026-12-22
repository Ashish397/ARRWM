# Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

## 1. Summary

The paper asks whether an action-conditioned video world model can be trained from real-world video with no action labels: no recorded commands, telemetry, calibration or estimated camera trajectories. The setting is FrodoBots city-rover footage (88 h, 2,577 rides, eleven cities).

Method (Sec. 3):
- **Action space.** CoTracker is run on a fixed 10×10 grid for every 12-frame chunk. The 200-d mean-displacement vectors are projected onto the 8 leading principal components of the corpus and tanh-squashed per component (Eq. 3–4). The first two coordinates, g0 (58.2% of variance, read as forward/backward) and g1 (20.2%, read as yaw), are the 2-D control input. A "null" command is obtained by encoding an all-zero displacement field (Eq. 5).
- **Generator.** Wan2.1-T2V-1.3B with LoRA. The action enters through both AdaLN and action tokens and is trained with flow matching.
- **Latent critic.** A 59M-parameter 3D CNN critic is trained online. It predicts the 8-d motion code that a frozen decode→track→PCA "teacher" reads from the generator's one-step clean estimate (Eq. 6–8). The generator is then regressed through the frozen critic onto the real chunk's code (Eq. 9–10), so no gradient passes through the VAE decoder or the tracker.

Evaluation ("action forcing", Sec. 4, App. F): 32 low-egomotion contexts from held-out rides, 29 of the 30 scored ones from cities absent from training, are each continued for 6 s under eight constant compass commands of norm 0.5.
- **Control.** A rollout passes if every commanded axis has the commanded sign under the CoTracker–PCA readout and it is not near-static (ORB–RANSAC > 600 inliers).
- **Cross-checks.** The control verdicts are checked against Farneback flow, Pi3X pose and a blinded human study of 235 rollouts. On real footage the readout is checked against human labels and telemetry (App. B).
- **Quality.** Five human-validated diagnostics (style, geometry, relocation, conjuration, HF loss) are combined with control into a joint pass rate. A separate stationarity test uses the null command.
- **Comparisons.** Eight released world models are run through their native interfaces as "reference points", and there are seven ablations.

Main findings:
- Default fails control on 1.2% of rollouts. Removing the critic's gradient at equal compute raises this to 85.8%, and most of those rollouts are near-static. Humans see the same gap: 63.4% vs 9.4%.
- The model reverses although sustained reverse motion is about 1% of the footage (oversampled to 5.9%).
- Throttle and yaw compose under diagonal commands.
- The null command holds still on all 32 contexts.
- Joint pass rate is 57.5%, statistically indistinguishable from minWM (58.3%) and turn-matched Matrix-Game 3.0 (54.2%), and significantly above the other six released models.

## 2. Strengths and Weaknesses

### Strengths

- **S1. A simple, label-free control interface with a well-defined origin, sign and scale (Sec. 3.2, App. A, B).** Using the PCA of tracked grid displacements as the action space is easy to reproduce. It needs no learned action model and gives coordinates that are signed and ordered, with a zero point. The validation on real footage is unusually thorough:
  - direction AUC 0.996 (throttle) and 0.980 (yaw) against blinded human labels on 56 clips, matching or beating rover telemetry (Table 4);
  - monotone relationships with wheel speed and gyro across 1,258 rides (Fig. 1c,d; Fig. 3);
  - 85.7% of sensor-confirmed reversing windows marked as reverse;
  - consistency across nine location groups.
- **S2. A clean, compute-matched critic ablation with a large effect (Sec. 4.1, Table 1, Table 26, Fig. 9).** No Critic still runs the teacher and trains the critic, at 857 vs 862 GPU-h. Only λ_act differs. Control failure goes from 1.2% to 85.8%. The effect holds under flow and Pi3X (Table 8: 16.7%/16.2% vs 98.3%/97.9%) and in human judgement (63.4% vs 9.4%, difference +57.9 [+43.0, +71.5], Table 6). The moving-rollout analysis (45.3% of 75 moving No Critic rollouts pass vs 99.2% of 239) separates "the critic causes motion" from "the critic causes correct motion".
- **S3. The FLIP vs GT diagnostic (Sec. 4.1, App. G.1, Figs. 7–12) is a useful methodological point.** Agreement with observed commands can come from context continuation alone. The tokens-only ablation (high GT, negative FLIP; Fig. 10) is a convincing demonstration that the field should adopt.
- **S4. Learning reverse from scarce data (Sec. 4, Table 1, Fig. 2, App. B).** With 632 reverse windows the model reverses on pure and diagonal backward commands (≤7% failure per backward command). Flow and Pi3X agree on backward turns (96.7/98.3/95.0%), whereas several released models lose the backward component (Table 11). No AdaLN, with identical oversampling, passes only 7.8% of backward-containing commands. This shows that oversampling alone is not sufficient.
- **S5. Careful and honest evaluation practice.**
  - Context-bootstrap CIs (App. L.3).
  - A 21-setting threshold-sensitivity sweep, leave-self-out HF (Table 27) and drop-one-instrument analysis (Table 28).
  - Pose-based re-scoring of the joint pass rate (Table 9).
  - Explicit statements that the instrument agreements are in-sample (Sec. 4.2), that baselines are reference points rather than a ranking (Table 2 caption), and that Default does not beat minWM or Matrix-Game 3.0 (Sec. 4.4).
  - A specific limitations paragraph (Sec. 5).
- **S6. Strong reproducibility detail.** This covers seeds, the noise schedule, every baseline's interface mapping, including turn-matching calibration (Tables 12–14), the instrument definitions with exact OpenCV calls and VLM prompts (App. H), and training cost (Table 26).

### Weaknesses

**W1 (major). The primary control metric is the quantity the generator is trained toward, and it is lenient. The independent checks support direction but not the strength of the headline numbers.**
- The control criterion (Sec. 4.1) checks only the sign of each commanded axis. It has no magnitude floor beyond the coarse ORB near-stasis test, and no bound on uncommanded axes. The generator is optimised, through the critic, toward the same CoTracker–PCA readout. Flow and Pi3X (Table 8) remove the tracker-specific part of this circularity, but they are also sign-only image- or pose-motion tests.
- Blinded humans, who require visible motion, tell a different story (Table 6). On the same rollouts Default passes 63.4% [51.8, 73.6], against a readout score of 100%. That is statistically the same as minWM (64.0%) and Yume-1.5 (66.0%), whose readout scores are 80.0% and 66.0%. On diagonals humans pass 10/36 Default rollouts, and they mark the turn in 33%, 56% and 6% of windows.
- The "gentle turn" explanation (Sec. 4.1, Table 7) is plausible and well argued. It still means that, in perceptual terms, the yaw component of combined commands is attenuated, at about a third to a half of the pure-turn rate under flow (App. B). Yet the diagonal command (0.354 per axis) is about 71% of the pure command (0.5).
- So the paper's claim of "simultaneous throttle–yaw control" holds in readout units, as the paper carefully says, but is weak to a human observer. The abstract and conclusion lead with "people confirm every single-axis rollout" (35/35), which is accurate but selective. The overall human verdict does not separate Default from released models trained with camera-pose or trajectory labels.
- I would like a magnitude-aware control metric reported alongside the sign test, for example a minimum per-axis response or the ratio of realised to commanded response with uncommanded-axis leakage. Such a metric already exists in the response-curve machinery (Fig. 2, Fig. 17).

**W2 (major). The claim that the critic is necessary is not tested against the obvious alternatives.**
- The paper says the critic "is the switch" (abstract) and that "control depends on this supervision" (Sec. 5). Sec. 4.1 itself concedes: "If longer training or action guidance closed the gap, the critic would be an efficiency gain rather than a necessity."
- Neither alternative is run. All models train for 5,000 LoRA steps (≈2.5 epochs at batch 32, Sec. 4), and sampling uses guidance scale 0 (App. F.1). Three alternatives would show whether the critic adds something that plain conditioning cannot reach:
  - a No Critic model trained longer, for example to the wall-clock of the teacher overhead or to 10–20k steps;
  - action classifier-free guidance, which needs only action dropout during training;
  - full fine-tuning rather than LoRA.
- The large No Critic near-static rate (165/240, Table 17) also interacts with the choice of low-egomotion test contexts (App. F.1). A conditional model that has weakly learned the action will continue its still context. This is exactly the failure that guidance is designed to fix.
- As it stands the evidence supports "the critic is highly effective at this budget". It does not support "the critic is the switch".

**W3 (major). There is no controlled comparison of the action representation, so its contribution is an existence result only.**
- The paper scopes this out explicitly: "we train no pose-conditioned or latent-action variant on the same data, so we claim that this representation suffices, not that it is preferable" (Sec. 1). This is honest. But it limits what one learns about the PCA representation itself.
- The eight released models differ in data, domain, backbone, interface and in whether they are tested in-domain (Sec. 4, Table 2 caption). Only Default is scored in its training domain, and three of the five quality instruments favour that (Sec. 4).
- The resulting joint-pass table therefore cannot attribute the remaining differences, and Default ties the two strongest references.
- The authors already have the components for same-backbone, same-data controls, and these would turn the paper from "this works" into "this is the right choice". Options include:
  - a Pi3X- or MegaSaM-trajectory-conditioned generator, which the paper argues the critic could also supervise (Sec. 2);
  - a latent-action (e.g. Genie-style) generator;
  - a telemetry/command-conditioned generator as an upper reference, given that FrodoBots records commands (Sec. 1).

**W4 (major). Scope and generality are narrow relative to the title.**
- The recipe is shown on one dataset, one platform, one backbone and two planar degrees of freedom (Sec. 5). It also depends on egomotion dominating tracked-motion variance and on the first two components lining up with throttle and yaw (Sec. 3.2, App. A).
- It is unclear whether this extends to:
  - walking or handheld video, where pitch and roll and body motion mix into the leading components;
  - driving video with lateral motion;
  - drone footage;
  - scenes dominated by independent motion.
- The Fig. 5 / App. D components beyond g1 (e.g. g6 roll) already show mixing.
- The main title ("Training Controllable World Models on Unlabelled Video") reads as general. The subtitle and the Scope paragraph narrow it. Even one additional dataset with different egomotion statistics would substantially raise significance.

**W5 (minor–major). The quality evaluation has moderate validity, and Default's absolute quality failures are substantial.**
- The five instruments reach in-sample AUCs of 0.68–0.78 (Table 16, App. I), chosen and reported on the same labels (Sec. 4.2). HF uses a peer-relative reference that includes the candidate when it is a panel member (App. H.6, I.5).
- The reference panel includes HY-World 1.5, which is not otherwise evaluated (App. H.4), so its rollouts influence scores while its own results are not shown.
- minWM's joint pass rate swings from 39% to 70% with the near-stasis threshold (Sec. 4.4, App. L.3), which shows that the joint metric is fragile for stasis-prone models.
- Even in-domain, Default fails geometry in 15.8%, relocation in 20.0% and HF in 16.2% of 6-s rollouts (Table 2), so 42.5% of its rollouts fail the joint test.
- There is no fidelity measure against real continuations under observed commands (Sec. 5 lists it as untested). Per-frame FID, FVD on GT-command continuations of held-out rides, or LPIPS to the real continuation at short horizons would be cheap and would show whether the LoRA/critic training degrades the base model's visual quality.

**W6 (minor). Statistical power and replication.**
- Every configuration is a single seed (App. L.2), with 30 rollouts per command.
- The ablation differences in Table 3 and Table 15 (e.g. pca4 42.1% vs Default 57.5% joint) are explicitly "indicative". Even so, the text draws design conclusions from them, for example that eight critic components and batch 32 or 64 are preferable (App. G.3, G.4).
- The bootstrap intervals cover context sampling only and treat instrument outputs as correct (Sec. 4.2).
- The main critic effect is large enough that this does not threaten it. Finer ablation claims should be softened.

**W7 (minor). Baseline interfaces and evaluation choices.**
- Several baseline commands are authored extensions outside the released protocols: backward and backward diagonals for Astra, backward for Matrix-Game 2.0, eight-direction generators for WorldCam and LingBot v2, and no-op inputs for all models (App. F.2). Their reverse failures may partly reflect out-of-protocol inputs.
- Turn-matching increments were chosen on four contexts that are also evaluation contexts (App. F.2), and forward speed is not matched (Sec. 4).
- Our model's output is played back at 16 FPS from 20-FPS training data (Sec. 4, App. F.1). Its wall-clock motion is therefore slowed by 20% relative to the training footage, while baselines run at native rates. The common-rate rescoring (App. F.1) partly addresses this.
- Commands are held constant for 6 s. Time-varying command sequences, which are the practical use of an interactive world model, are not benchmarked.
- Inference runs at 1.11 FPS on a GH200 with 48 steps (App. E). That is far from interactive, and some baselines are distilled for real-time use.

**W8 (minor). Critic design choices are not isolated.**
- The critic is conditioned on the code y, which is also its generator-update target (Eq. 7, 9). The shuffling analysis (App. E: the latent explains 84–96% of variance) reassures, but an unconditioned critic is not ablated.
- L_act is applied uniformly over all noise levels to a one-step x̂_clean (App. E). At high noise that estimate is blurry, so the teacher's tracks on it are presumably unreliable. No analysis by noise level is given.
- The 2:1 weighting in W_c and the 0.3333 factor on auxiliary components are not motivated.

**W9 (minor). Presentation.**
- The main text is extremely dense. Nearly every paragraph forward-references the appendix (e.g. Sec. 4.1's human-study, Pi3X and diagonal paragraphs depend on App. B, Tables 6–9).
- The abstract is long and reads partly as a results digest with embedded caveats.
- Several key definitions live only in the appendix: the context-selection rule, command norms, the near-static threshold rationale, and the reference panel composition.
- Small issues:
  - The Fig. 2 caption says steering is "shown in Appendix F.3", but the steering figure is Fig. 6.
  - The Table 1 header is rotated and hard to read.
  - The "16 FPS output / 0.75 s chunk vs 0.6 s at 20 FPS" bookkeeping (Sec. 4) is confusing.

### Assessment by criterion

- **Soundness (good).** The core claims are supported with multiple independent readouts, human checks, CIs and sensitivity analyses. The main gaps are the untested alternatives to the critic (W2), the lenient sign-only metric (W1) and single seeds.
- **Presentation (good).** Statements are precise and caveats are honest, but density and appendix dependence make the paper hard to read (W9).
- **Significance (fair).** The existence result is useful for one 2-DoF planar platform and one dataset. There is no controlled comparison of action sources. The joint quality and control picture ties the best released models, and human pass rates do not separate Default from them (W1, W3, W4).
- **Originality (good).** PCA of flow or track fields for egomotion has precedent (Roberts et al., 2009, cited). Distilling a non-differentiable perception readout into a latent critic is related to ControlNet++ and reward fine-tuning (Sec. 2). Their combination as a label-free action space plus self-measuring critic for a video world model is new and well motivated.

## 3. Ratings

- Soundness: **3** (good)
- Presentation: **3** (good)
- Significance: **2** (fair). Justified in W1, W3 and W4: one dataset and one platform, 2-DoF planar control, no controlled comparison of the representation, and a human-judged control and joint quality that tie the strongest released models.
- Originality: **3** (good)

## 4. Key Questions for Authors

1. **Is the critic necessary, or only efficient?** Can you report No Critic trained longer (e.g. 10–20k steps) and/or with action classifier-free guidance (action dropout at training, guidance > 0 at sampling), scored with the same benchmark (Table 1/8) and the human protocol?
   - If these remain far below Default, the "critic is the switch" claim stands and my significance rating would rise.
   - If they close most of the gap, the contribution narrows to an efficiency gain, and I would want the abstract and conclusion reframed.
2. **Magnitude-aware control.** What are the pass rates for Default and the baselines under a criterion that requires a minimum realised response per commanded axis? Examples: realised |g1| ≥ some fraction of the pure-turn response, or a human-visible threshold calibrated on Table 7. Please also report uncommanded-axis leakage.
   - If Default's diagonal pass rate stays clearly above the baselines, the composition claim strengthens.
   - If it falls toward the human 10/36, the paper should state that composed yaw is attenuated rather than gentle-but-present.
3. **Same-data controls.** Is a same-backbone, same-data comparison against even one alternative action source feasible? Candidates are Pi3X-trajectory conditioning or recorded commands/telemetry on the rides where they exist, with or without your critic.
   - A result showing PCA coordinates are competitive with estimated-pose or recorded-command conditioning would substantially raise significance.
   - A large gap in favour of labels would not invalidate the existence claim, but would calibrate it.
4. **Generality.** Have you applied the PCA-of-tracks step, even without training a generator, to another egomotion corpus such as walking, driving or drone video? Do the leading components still separate cleanly into controllable axes, and how does the explained variance change?
   - Evidence of transfer would address W4.
   - Evidence that the first components mix axes would argue for keeping the title explicitly rover-specific.
5. **Visual fidelity against the base model.** Under observed (GT) commands on held-out rides, how do Default, No Critic and the unadapted Wan2.1 compare on a standard fidelity metric (FVD, or LPIPS to the real continuation at 1–2 s)?
   - This would establish whether critic supervision trades visual quality for control. It bears on interpreting Default's 15.8% geometry and 20.0% relocation failures (Table 2).

## 5. Limitations

The limitations paragraph in Sec. 5 is specific and adequate in listing what is untested. Constructive suggestions:
- State explicitly in the main text that blinded human control pass rates do not separate Default from minWM or Yume-1.5 (Table 6). Currently this is visible only by reading Appendix Table 6.
- State that composed yaw is perceptually weak.
- Note that held-constant 6-s commands and 1.1-FPS inference limit interactive use.

The Impact Statement adequately covers the people in the footage (faces excluded by review) and misuse for misleading footage. It could also note that a controllable street-scene generator trained on footage of members of the public may reproduce identifiable locations.

## 6. Overall Recommendation

**4: Weak accept.** The work is technically solid, with a compelling compute-matched critic ablation and a simple, well-validated label-free action space. Impact is limited by the narrow scope, the absence of controlled representation comparisons, untested alternatives to the critic, and a lenient primary control metric whose human counterpart does not separate the model from released baselines.

## 7. Confidence

**4**: confident but not absolutely certain.

## 8. Ethical Concerns

None that warrant flagging beyond what the Impact Statement already addresses. The dataset is CC BY-SA, and faces were excluded by manual review.

## 9. Three Main Reasons for the Recommendation

1. **For:** The critic ablation is clean and compute-matched. Control failure goes from 1.2% to 85.8% (humans: 63.4% to 9.4%) and is confirmed by flow, pose and blinded people. Together with reverse control learned from about 1% reverse footage, this is a convincing existence result for label-free control from a simple PCA-of-tracks action space that is validated against telemetry and human labels (Table 1, 4, 6, 8).
2. **Against:** The primary metric is sign-only, and the generator is trained toward that readout. Under the blinded human study the model's control pass rate (63.4%) equals minWM's and Yume-1.5's, and composed yaw is perceptually weak (10/36 diagonals). The joint pass rate also ties the two strongest released models (Table 2, 6; Sec. 4.4).
3. **Against:** Significance is bounded. There is one dataset and platform with 2-DoF planar control. There is no same-data comparison against pose, latent-action or recorded-label conditioning. Longer training and action guidance are untested alternatives to the critic, although the paper itself names them as possible ways to close the gap (Sec. 1, 4.1, 5).

# Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

## 1. Summary

The paper asks whether an action-conditioned video world model can be trained on real-world video with no action labels at all: no recorded commands, telemetry, calibration or camera trajectories. The domain is FrodoBots city-rover footage (88 h, 11 cities).

The method has three parts.

1. **An action space built from the pixels (Sec. 3.2).** CoTracker follows a fixed 10x10 grid of points over 12-frame chunks. The mean displacements are stacked into a 200-d vector, and PCA is run over the corpus. The first two components turn out to be forward/backward motion (58.2% of variance) and yaw (20.2%). Each score is squashed with a tanh to give a signed, bounded, centred 2-d "throttle–yaw" command. The model is never trained on telemetry, but the coordinates are checked against it (Fig. 1c,d; App. B, Table 5).
2. **A conditioned generator (Sec. 3.1).** Wan2.1-T2V-1.3B is fine-tuned with LoRA. The command enters through both AdaLN and action tokens.
3. **An online latent egomotion critic (Sec. 3.3).** At each step, a one-step clean estimate x̂_clean is passed through the frozen decoder, tracker and PCA ("teacher") to read out the 8-d motion code the generator actually rendered. A 59M-parameter 3D CNN critic learns to predict that readout from the latent. The frozen critic then supervises the generator toward the real chunk's code (Eq. 9). The generator gets motion supervision without any gradient through the decoder or tracker.

The evaluation centres on "action forcing" (Sec. 4). Thirty low-egomotion contexts from held-out rides, 29 of them from cities unseen in training, are each continued under eight fixed compass commands plus a no-op. Rollouts are scored by:
- the same CoTracker–PCA readout;
- Farneback flow and Pi3X pose;
- a blinded study with five non-author annotators on 235 rollouts;
- five validated quality instruments, combined into a "joint pass rate".

Headline results:
- **The critic matters.** Removing its gradient at equal compute raises control failure from 1.2% to 85.8% (Table 1). Human pass rate drops from 63.4% to 9.4% (Table 2).
- **Reverse works.** The model reverses even though reverse makes up about 1% of footage (5.9% of samples after oversampling).
- **The no-op holds.** The model stays still under the calibrated null command (Sec. 4.3).
- **Joint pass rate.** Default scores 57.5%, statistically tied with minWM (58.3%) and turn-matched Matrix-Game 3.0 (54.2%), and significantly ahead of six other released models (Sec. 4.4, App. L.3). The released models are explicitly framed as reference points, not a ranking.

## 2. Strengths and Weaknesses

### Strengths

- **S1. A simple, training-free action interface that the paper validates.** Track-PCA coordinates need no learned action model, and they are signed, ordered and anchored at an origin (Eq. 5). The paper checks them against blinded human labels, wheel speed, gyro, Farneback flow and Pi3X pose on real footage:
  - direction AUC is at least 0.95 against every reference (Table 5, p. 15);
  - wheel speed and gyro rate rise monotonically with the coordinates across 1,258 rides (Fig. 3);
  - 85.7% of sensor-confirmed reversing windows get negative throttle (App. B).

  The appendix also makes the point that recorded commands lag realised motion by 0.4–1.0 s and are missing for about 12% of driving time (p. 16). This is a useful observation for anyone using FrodoBots labels.

- **S2. A clean ablation of the main mechanism.** No Critic is the same pipeline with λ_act = 0. It still runs the teacher and trains the critic, at matched cost (862 vs 857 GPU-h, Table 27, p. 37). The gap is large and seen by every readout:

  | Readout | Default | No Critic |
  |---|---|---|
  | CoTracker–PCA readout pass (%) | 98.8 | 14.2 |
  | Flow pass (%) | 98.3 | 16.7 |
  | Pose pass (%) | 97.9 | 16.2 |
  | Human pass (%) | 63.4 | 9.4 |

  Human difference: +57.9 points [+43.0, +71.5] (Table 2, p. 7). The training-time GT-vs-FLIP probes (Figs. 7–9, pp. 24–26) usefully show *why* it fails: No Critic continues the context and ignores flipped commands. The No AdaLN/tokens-only result (Fig. 10, Table 16) makes the same point: agreement with observed commands can hide a lack of control. That is a methodological lesson worth publishing.

- **S3. Unusually careful and self-critical evaluation.** The paper:
  - triangulates the readout with flow, pose and blinded people (Tables 2, 7, 9, 10);
  - reports Wilson and context-bootstrap intervals (L.3);
  - runs 21-setting threshold sensitivity, leave-self-out HF references and drop-one-instrument analyses (Tables 28, 29);
  - validates every quality instrument against human labels and states plainly that these agreements are in-sample and modest (Sec. 4.2, Table 17);
  - excludes the same two wet-lens contexts uniformly (H.1) and removes no failed generations (F.1);
  - checks rater quality with screening clips and a re-annotation agreement of κ = 0.84 (p. 16).

  Baseline interfaces are documented in detail, including authored extensions and text-prompt neutralisation (F.2, pp. 21–23).

- **S4. Behaviour beyond the data's support.** Backward control holds at command −0.5, beyond the roughly −0.3 reverse training support (Fig. 2; Table 1: at most 7% failure on any backward command). The model holds still under the calibrated no-op (0/32 flagged, Sec. 4.3), and test contexts come almost entirely from unseen cities (F.1).

- **S5. Honest scoping.** The paper says it shows existence, not superiority over labelled training (p. 2, "Scope"). It lists what is untested (Sec. 5) and repeatedly frames the cross-model tables as reference points (Table 3 caption).

### Weaknesses

- **W1 (major). Partly circular headline metrics; the human data back a much weaker composition claim than the abstract.** The generator is trained toward the CoTracker–PCA readout and then scored with it. The flow and pose checks help, but on the rollouts people judged, they disagree with the readout in the same direction.
  - **Human vs readout on the same rollouts.** People pass Default on 63.4% of 71 rollouts, where the readout passes 100% (κ = 0.00, Table 7, p. 17).
  - **Single-axis vs diagonal commands.** People confirm all 35 single-axis rollouts but only 10 of 36 diagonals. Backward-left passes 0/12 and forward-left 1/9.
  - **The paper's explanation.** It argues these are gentle curves people also rarely mark in real footage (Table 8). That is plausible, and the flow evidence supports a real but small turn: a third to a half of the pure-turn rate (p. 16).
  - **But the composition is weak.** Medians are 0.31/0.35 for left diagonals vs 0.51/0.52 for right, against 0.354 commanded. Pure turns reach about 0.68 for a 0.5 command. So the yaw response is attenuated on left diagonals, and there is a left/right asymmetry the paper does not explain.

  The abstract and Sec. 1 say throttle and steering "combine" and that diagonal turns "come at about the commanded size". These claims are supported in readout units and by pose. Perceptually, compound control is mostly not demonstrated. The headline 98.8% should be read as a sign test in the training metric's own units.

- **W2 (major). The critic's necessity is shown for one narrow training regime, and the cause is not isolated.** No Critic fails because it learns to continue the context: the classic copycat problem of teacher-forced conditioning (Sec. 4.1, Fig. 9). The paper's own discussion points to several plausible alternative fixes, none of which is tried:
  - action dropout with classifier-free guidance ("neither has an unconditional branch", p. 6);
  - longer training (only 5,000 LoRA steps, about 2.5 epochs);
  - full fine-tuning.

  Several released models learn control from labelled actions without any such critic. So it is unclear whether the critic is needed because of the *label source* (PCA codes), the *data regime* (low-motion-diversity, teacher-forced chunks), or the short LoRA budget. "The critic is the switch" (abstract) is shown for this configuration only, and its generality is the main open question for significance.

- **W3 (major). There is no same-data alternative, so the contribution of each component cannot be placed.** Both ingredients have close precedents:
  - deriving actions from estimated camera motion on unlabelled video (Yume, GEM; Sec. 2);
  - a low-dimensional flow subspace for egomotion (Roberts et al., 2009);
  - consistency supervision through a frozen perception model (ControlNet++).

  The paper deliberately excludes same-data pose-conditioned and latent-action variants (p. 2; Sec. 5). Yet Pi3X returns valid poses on all rollouts of the authors' own variants (App. B, p. 16). So a FrodoBots-trained variant conditioned on video-estimated pose, which is equally label-free, was feasible. So was a recorded-command variant as an upper reference, since commands exist for 1,258 rides. Without these, the reader cannot tell what the PCA interface buys over existing label-free action sources, or what being label-free costs.

  The eight released models differ in data, domain and interface, and only the authors' model is in-domain (Table 3 caption). They therefore offer little evidence either way, as the paper itself acknowledges. The paper also argues that latent-action codes "must be grounded with labels or inspection" (Sec. 2). But reading PC1/PC2 as throttle/yaw, and fixing their signs, likewise relies on inspecting the displacement fields (Sec. 3.2, "their reading as throttle and yaw follows from the spatial structure"). The difference is one of degree.

- **W4 (major). The main benchmark does not test the setting the counterfactual claim is about.** The 240-rollout benchmark uses only *low-egomotion* contexts (App. F.1, e(w) ≤ min(0.12, q25)). There is therefore little context motion for a command to contradict. The claim that the model "follows commands chosen regardless of the context's motion" (Sec. 1) rests on the training-time FLIP probes (Figs. 7–8). Those probes are evaluated during training on held-out windows and scored only by the readout's cosine agreement. A held-out benchmark from moving contexts is missing, for example backward or stop while the context drives forward, with human or pose verification. That is the case that most directly separates control from continuation.

- **W5 (minor-to-major). "Scalable" magnitude rests on a readout whose throttle magnitude is weakly validated.** On real footage:
  - PCA throttle magnitude correlates with pose magnitude at only r = 0.08;
  - it correlates with human strength ratings at r = 0.38 (Table 5, p. 15).

  The dose-response evidence (Fig. 2) is in readout units, comes from training-time evaluations, and uses different contexts for the forward and backward branches (F.3). The paper does qualify these as "in readout units" and "a continuous proxy" (App. B). However, the abstract and contributions present scalability as an established property of the control interface.

- **W6 (minor). Weak quality instruments make the joint-pass comparison fragile.**
  - The instruments reach AUC 0.68–0.78, chosen on the same labelled sets they are reported on (Sec. 4.2).
  - They agree with "any visible error" at κ = 0.40.
  - minWM's joint pass ranges over 39–70% with the near-stasis threshold (L.3).

  The paper is candid about this, and the conclusions it draws (not separable from minWM or Matrix-Game 3.0) are suitably modest. In absolute terms, Default still fails geometry in 15.8%, relocation in 20.0% and HF in 16.2% of rollouts (Table 3). The quality of the label-free model is therefore comparable to, not better than, the best references.

- **W7 (minor). Scale and generality.** The evidence base is narrow:
  - one dataset and one 2-DoF platform;
  - 30 scored contexts;
  - 6-s rollouts;
  - one training seed per variant (L.2);
  - ablation differences that are "indicative" only (Table 4 caption).

  The general title, "Training Controllable World Models on Unlabelled Video", is broader than what is shown. The method needs egomotion to dominate tracked-motion variance (Sec. 5) and is untested on lateral motion, pitch, 6-DoF cameras, or footage dominated by independently moving objects.

- **W8 (minor). Evaluation details.**
  - **Turn-matching increments.** The increments for WorldCam, Astra and Matrix-Game 3.0 were tuned on four contexts (1, 7, 16, 23) that are also evaluation contexts (p. 21).
  - **Forward speed.** It is not matched (p. 6).
  - **HY-World 1.5.** It enters the relocation/HF reference panel but is never itself evaluated (H.4).
  - **Frame rates.** Training uses 20 FPS chunks (0.6 s) while generation is scored at 16 FPS (0.75 s per chunk, F.1). Rescoring is reported, but the dual convention is confusing.

- **W9 (minor). Presentation.** The paper is very dense.
  - The abstract and Sec. 4.1 pack in many numbers, caveats and forward references. Paragraph headings are full claims, and nearly every sentence points to an appendix table, which makes the main narrative hard to follow.
  - Fig. 2 (p. 7) is too small to read in print.
  - The core method (Sec. 3) is clear, but its key design choices get little discussion in the main text: conditioning the critic on y; applying L_act at every noise level, including near-pure-noise x̂_clean where the decoded estimate is presumably uninformative (App. E).
  - A short main-text paragraph stating what each readout can and cannot certify would help readers calibrate W1.

## 3. Ratings

- **Soundness: 3 (good).** The experiments are careful, with matched-compute ablations, multiple independent readouts, blinded people and uncertainty estimates. The deductions are lower because of the training-metric circularity and the human/readout gap on composition (W1), the untested alternative explanations for the critic's necessity (W2), and the low-motion-only benchmark (W4).
- **Presentation: 2 (fair).** Everything needed is present and documented reproducibly. But the main text is overloaded with numbers, caveats and appendix pointers, some figures are unreadable at print size (Fig. 2), and the narrative is hard to extract (W9).
- **Significance: 2 (fair).** Label-free control of real-world world models matters. But the demonstration is limited to one 2-DoF rover dataset. Without same-data alternatives (W3), it is unclear whether the recipe, and especially the critic's necessity (W2), carries beyond this setting.
- **Originality: 3 (good).** Each ingredient has precedent: flow-subspace egomotion, camera-motion-derived actions, perception-consistency rewards. Two things are new: using track-PCA coordinates both as the generator's action space and as its motion measurement, and distilling the decoder–tracker–PCA readout into a latent critic. The counterfactual GT-vs-FLIP diagnosis is also a useful contribution.

## 4. Key Questions for Authors

1. **Is the critic needed because of the label source or because of the training regime?** Could you train the same architecture on the same 88 h with No Critic but with (a) action dropout and classifier-free guidance, or (b) substantially more steps? Alternatively, could you train it conditioned on recorded commands, or on Pi3X-estimated pose, without the critic?
   - If No Critic still fails under labelled or pose actions, the critic is a general fix for teacher-forced copycat behaviour, and my significance rating would rise.
   - If labelled or pose actions, or CFG, learn control without it, the critic is mainly compensating for this setup, and the abstract's "the critic is the switch" should be narrowed.
2. **Can you report action forcing from moving contexts?** For example, take contexts with sustained forward motion, command backward, stop or the opposite turn, and verify with Pi3X and a small human study.
   - Strong results would substantiate the counterfactual claim in Sec. 1 on held-out data and address W4.
   - If control degrades sharply there, the claim needs qualifying.
3. **Is compound control perceptible, and why the left/right asymmetry?** Can you show human-judged diagonals with a larger yaw component (e.g., (0.35, 0.6))? Can you explain why left diagonals turn less (0.31–0.35) than right ones (0.51–0.52)? Evidence that people see compound commands at larger yaw would turn the composition claim from readout-only into a perceptual result and raise soundness. If not, I would ask that the abstract's composition claims be restricted to readout units.
4. **Does throttle magnitude in the readout track physical speed?** Given r = 0.08 between PCA and pose throttle magnitudes on real footage (Table 5), is there evidence that throttle magnitude corresponds to physical speed in generated rollouts? For example, a pose-measured dose–response curve for Default. If yes, the "scalable" claim stands. If not, it should be stated as monotonic in readout units only.
5. **How reliable is the teacher at high noise?** How reliable is the decoder–tracker readout of one-step x̂_clean at high noise levels, and does restricting or weighting L_act by flow time change control or quality? This matters for understanding whether the critic learns from meaningful targets across the schedule. A finding that most of the benefit comes from low-noise steps would also make the method cheaper.

## 5. Limitations

Mostly yes. Sec. 5 lists the untested settings: lateral motion and pitch, other platforms, backbones and datasets, object-dominated scenes, longer horizons, planning, and same-data pose or latent-action conditioning. The impact statement covers misuse and describes face exclusion by manual review. Suggestions:
- **Circularity.** State explicitly in the main text that the headline control rate is measured with the training target's own readout, and that on diagonals people pass far fewer rollouts than the readout (Table 7).
- **Grounding.** Note that naming the PCA axes and fixing their signs requires inspecting the component fields, a light form of grounding.
- **Benchmark scope.** Note that the held-out benchmark covers only low-egomotion starting states.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4:** Confident but not absolutely certain.

## 8. Ethical Concerns

None that warrant flagging. The data are public (CC BY-SA 4.0). The paper states that windows with visible faces were excluded by manual review, and the misuse potential is discussed in the impact statement.

## 9. Three Main Reasons for the Recommendation

1. **The existence claim is convincingly supported** (S1, S2, S4). A label-free, training-free track-PCA action space, combined with a latent motion critic, yields real directional, backward and no-op control on held-out cities. Flow, pose and blinded people confirm this, and a matched-compute ablation isolates the critic (Tables 1, 2, 9; Figs. 8–9).
2. **The evaluation is rigorous and transparent** (S3, S5). Multiple readouts, human studies, validated instruments, bootstrap intervals and sensitivity analyses make the claims easy to audit.
3. **Generality and impact are limited** (W1–W4). The paper covers one 2-DoF rover dataset with no same-data alternatives. Human judgement shows that compound control is weak, and the low-motion-only benchmark leaves it unclear whether the critic's necessity and the composition claims hold beyond this setup.

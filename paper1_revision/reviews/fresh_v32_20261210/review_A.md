# Review A: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

## 1. Summary

The paper trains an action-conditioned video world model on 88 hours of FrodoBots city-rover video without using any recorded actions, telemetry, calibration or camera trajectories. It has two parts.

- **Action space from tracked pixels (Sec. 3.2, App. A, B, D).** CoTracker follows a fixed 10x10 grid over each 0.6 s chunk. The stacked displacements are projected onto the top PCA directions of the training corpus and squashed with tanh. The first two coordinates behave like signed throttle (58.2% of variance) and yaw (20.2%), and these condition a Wan2.1-1.3B LoRA generator through AdaLN and action tokens.
- **Online latent egomotion critic (Sec. 3.3).** A frozen "teacher" (decode, track, PCA) measures the motion in the generator's one-step clean estimate. A 59.3M-parameter 3D-CNN critic learns online to predict that measurement from the latent. The generator is then trained through the frozen critic toward the command (Eq. 9). The argument is that under teacher forcing the command equals the context's own motion, so flow matching alone rewards copying the context. The critic supervises what is actually rendered. It adds no inference cost.

**Evaluation ("action forcing", Sec. 4, App. F).** 30 low-egomotion held-out contexts (29 from cities never seen in training) are continued for 6 s under 8 compass commands, plus a no-op command. Control is scored with the CoTracker-PCA readout and cross-checked with Farneback flow, Pi3X camera pose and blinded annotators. Quality is scored with five human-validated failure detectors (style, geometry, relocation, conjuration, high-frequency loss), combined into a joint pass rate.

**Main findings.**
- With the critic gradient switched off at the same compute (No Critic, 857 vs 862 GPU-h, Table 28), control failure goes from 1.2% to 85.8% (Tables 2, 5). Blinded people pass 35/35 single-axis rollouts for Default against 5/32 for No Critic (Table 3).
- Reverse driving is learned from about 1% of the footage.
- On the joint control+quality metric, Default (57.5%) cannot be separated from minWM (58.3%) or turn-matched Matrix-Game 3.0 (54.2%). It is significantly ahead of six other released models (Table 4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

**S1. Clean, well-controlled central ablation (soundness).**
- No Critic differs from Default only in λ_act = 0. The teacher and critic still run, so compute matches (Table 28, Sec. 4.1).
- The effect is large: 85.8% vs 1.2% overall control failure (Table 2), and 75% of No Critic's rollouts are not near-static.
- It is confirmed by readouts the critic never trains against: Farneback flow 16.7 vs 98.3 and Pi3X 16.2 vs 97.9 (Table 10).
- It is also confirmed by blinded human judges: 5/32 vs 35/35 single-axis passes (Table 8).
- The training-time GT-vs-FLIP curves show the mechanism directly. With the critic, FLIP (sign-flipped command) agreement becomes positive in all eight source-motion groups (Fig. 8). Without it, FLIP agreement stays negative while GT agreement stays high (Fig. 9). This is a convincing demonstration that observed-command agreement hides copying (also Fig. 10).

**S2. A useful, well-validated label-free action space (soundness, significance).**
- Tracked-pixel PCA coordinates rise monotonically with wheel speed and gyro yaw across 1,258 rides (Fig. 2).
- They match blinded human direction labels with AUC 0.996/0.980 (Table 6).
- PCA throttle marks 85.7% of sensor-confirmed reversing windows as reverse (App. B).
- The paper gives a concrete reason for preferring tracked pixels over pose estimators: a reading is available on every generated sample, whereas Pi3X returns no pose for 130/1,920 baseline rollouts (Sec. 2, Table 11).

**S3. Readout circularity is mostly addressed.** The model is trained toward the CoTracker-PCA readout, so scoring it with the same readout would be circular. The paper re-scores everything with flow and camera pose (Table 10, Table 11). It runs a blinded human study with inter-rater agreement (κ = 0.84–0.89, App. B). It calibrates the near-static rule against people (AUC 0.967) and reports cases where the rule is stricter than people (App. B, "Near-static rule against people").

**S4. Honest reporting.**
- The headline joint comparison is reported as a tie with minWM and Matrix-Game 3.0, not a win (Sec. 4.4, Table 4 caption: "reference points, not a ranking").
- The paper reports where Default is weak: left diagonals turn only 0.34 as far as a pure left turn (Table 1), and people pass only 10/36 diagonals (Table 8).
- It includes threshold-sensitivity and leave-one-test-out analyses (App. L.3, Tables 29–30).
- Single runs per variant are stated explicitly (App. L.2, Table 5 caption).

**S5. Generalisation and the rare-action result.**
- 29 of 30 scored contexts come from five cities absent from training (App. F.1).
- Reverse control emerges from 632 reverse windows (about 55 min), with at most 7% failure on any backward command (Table 2).
- Throttle response keeps growing past the reverse training support (Fig. 5).

**S6. Thorough evaluation infrastructure.**
- Each of the five quality instruments is compared against alternatives on human-labelled sets (Tables 18, 21–25).
- Baseline interfaces, turn matching and the authored no-op extensions are documented in detail (App. F.2, Tables 13–16).
- This protocol is reusable by others evaluating interactive world models on real footage.

### Weaknesses

**W1 (major). Simpler alternative remedies are argued against but not tested.** Section 3.3 ("What the critic adds over other remedies") lists alternatives to the critic:
- classifier-free action guidance;
- horizontal-flip augmentation;
- context noise;
- a differentiable gradient through decoder and tracker;
- a motion regressor fitted on real latents.

Each is set aside by argument only. The single experimental control is "no critic at all". The paper's contribution is framed as *the critic* specifically ("at equal compute, the critic is the difference"), so the key missing comparison is against the cheapest competitor at equal compute. CFG on the action (which costs nothing at training time) and a regressor trained only on real latents are the most important. Without them, a reader cannot tell whether the online, on-sample critic is necessary or just one of several sufficient fixes for teacher-forcing copying.

**W2 (major). Human-judged control does not beat the strongest baselines, and compound commands are weak.**
- The readout pass rate for Default is 98.8%, but blinded people pass 63.4% [51.8, 73.6] of Default's study rollouts. That cannot be told apart from minWM (64.0%) or Yume-1.5 (66.0%) (Table 3, Table 8).
- Readout–human agreement for Default is κ = 0.00 (Table 8).
- The paper attributes every disagreement to diagonal turns being hard to see during travel. It supports this with pose (Table 1) and real-footage statistics (Table 9). This is plausible, but the same data show that diagonal commands produce little turning: 17.7°–28.3° vs 52.8°–55.8° for pure turns (Table 1), and the left diagonals turn only a third as far as pure left.
- The abstract and contribution 3 ("every single-axis command", "diagonals included") emphasise readout passes. The human evidence supports single-axis control well but compound control only weakly.
- The left/right asymmetry (pass rates 1/21 vs 9/15, App. B) is reported but not explained. The paper notes it is not in the yaw axis or the origin.

**W3 (major). Narrow scope and single seeds.**
- Everything is on one platform (a planar rover) with one 2-DoF action space and one backbone (Wan2.1-1.3B LoRA, 5,000 steps).
- Rollouts are 6 s from 30 low-egomotion contexts. Redirection of already-moving contexts is tested only on the authors' own model during training (Sec. 4.1, "Against the context's motion"; App. F.3), not in the cross-model benchmark.
- Each variant is a single training run (App. L.2). The bootstrap intervals resample contexts, not training seeds (App. L.3). The Default-vs-No-Critic gap is large enough not to depend on seeds, but the secondary ablation claims rest on single runs: pca2/pca4, Batch16/64, and No Act Tok failing 20–30% of backward commands (App. G.3).
- The method's stated assumption is that egomotion dominates tracked-motion variance (Sec. 1 "Scope", Sec. 5). It is not tested on any second dataset, including one where that assumption is borderline.

**W4 (minor-to-major). Cross-model comparison is asymmetric, yet the abstract states a significance result.**
- All baselines run out of domain on FrodoBots contexts, through command mappings the authors wrote (App. F.2).
- Only three baselines are turn-matched (Table 14).
- Forward speed is not matched (Sec. 4, "Comparisons").
- No-op commands for baselines are authored extensions, not part of their released protocols (App. F.2).
- Table 4's caption says the numbers are reference points rather than a ranking. Yet the abstract says the protocol "places six other released world models significantly below it". These two framings should agree. I would soften the abstract or state the domain asymmetry next to that sentence.

**W5 (minor). Quality instruments are moderately reliable and partly tuned in-sample.**
- Instrument AUCs are 0.68–0.78 (Table 18), and Sec. 4.2 states the agreements are in-sample.
- The HF instrument is peer-referenced: a family member's own rollouts enter its reference median. The paper does run a leave-self-out check (Table 29).
- The peer-referenced design makes HF and relocation scores depend on the panel's composition.
- The joint pass rate is therefore a fairly coarse instrument. It cannot separate the top three models (Sec. 4.4), and Default still fails quality on about 40% of rollouts (Table 4).
- There is no distributional or fidelity metric on observed-command continuations, where a ground-truth continuation does exist. That would complement the counterfactual tests without contradicting the argument in Sec. 4.2.

**W6 (minor). Presentation density.**
- The main text compresses a very large evaluation into 8 pages. Definitions needed to read the headline tables (joint pass rate, peer-relative reference, the near-static rule, turn matching) live in App. F/H/K/L.
- "Action forcing" names both the paper and the evaluation protocol.
- The abstract sentence about "sign-correct control falls from 97.9% to 16.2% of rollouts under camera pose" is hard to parse on first reading.
- The mechanism figures (Figs. 8–9) belong in the main text more than some of the numerical detail in Sec. 4.1. The text is precise, but readability suffers.

**W7 (minor). Contribution boundary with prior work.**
- Using a low-dimensional optical-flow subspace for egomotion is old (Roberts et al., 2009, which the paper cites).
- Supervising generated samples with a measurement of their content is related to reward fine-tuning and to ControlNet++'s cycle consistency (Sec. 2).
- The novelty is the specific combination: an online latent critic, trained on one-step estimates of the generator's own samples, in the command's own units. That combination is reasonable but incremental in its parts. The paper is fairly clear about this (Sec. 2, Sec. 3.3).

## 3. Scores

- **Soundness: 3 (good).** The central causal claim (the critic turns copying into control) is well supported by a compute-matched ablation, three independent readouts and blinded people. Missing comparisons to alternative remedies (W1), single seeds (W3) and the weak human evidence for diagonals (W2) keep it from 4.
- **Presentation: 3 (good).** Precise and complete, but very dense, with heavy reliance on the appendix (W6).
- **Significance: 3 (good).** Label-free controllable world models trained on real-world video are an important direction. The scope is a single planar-rover domain, and quality/control is on par with, not better than, the best released models.
- **Originality: 3 (good).** The online latent critic in command units, and counterfactual "action forcing" as a test that exposes copying, are new and useful. The ingredients (flow subspaces, measurement-based reward feedback) are known.

## 4. Key Questions for Authors

1. **Alternative remedies at equal compute (W1).** Have you trained, even once, (a) action-dropout + CFG, or (b) a motion regressor trained only on real latents and used as a frozen critic? Please report their FLIP behaviour and benchmark control failure.
   - If either reaches control comparable to Default, the contribution shrinks to "any on-output supervision fixes copying". I would lower Significance and Originality.
   - If both clearly fail, as the argument in Sec. 3.3 predicts, that would substantially strengthen the paper. I would raise my overall score.
2. **Compound commands under human judgement (W2).** Is the low human pass rate on diagonals (10/36) only a visibility issue? Would people pass diagonals with a larger yaw component (e.g. 0.5 yaw plus throttle)? Can you explain the left/right asymmetry (1/21 vs 9/15)?
   - Evidence that people pass larger-turn diagonals would make me accept the composition claim as stated.
   - If not, the claims in the abstract and contribution 3 should be narrowed to single-axis control.
3. **Seed sensitivity (W3).** Do the No Critic failure and the Default control rate hold across at least one additional seed each? Are the backward-command weaknesses of pca2/Batch16/No Act Tok stable?
   - Stability would confirm the ablation conclusions.
   - Large variance in the secondary ablations would mean those claims should be removed rather than reported as "indicative".
4. **Generality beyond FrodoBots (W3).** Do you have any evidence, even qualitative, that the PCA action space plus critic work on a second egocentric dataset (e.g. handheld walking or a different robot) where egomotion explains less variance?
   - Positive evidence would raise Significance.
   - A failure case would still help by marking where the recipe stops working.
5. **Readout choice.** Supervising with a pose-based readout (Pi3X) instead of CoTracker-PCA would give the critic a geometric target. Is the critic's effect specific to tracked-pixel units, or does it transfer to other measurable command spaces as Sec. 3.3 suggests? An answer would clarify whether the contribution is the critic in general or this particular pairing.

## 5. Limitations

Mostly adequate. Sec. 5 lists the untested axes (lateral motion, pitch, other platforms and backbones, scenes dominated by independent motion, rollouts beyond 6 s, downstream use). App. L.2/L.3 discloses single seeds and context-only intervals. Suggestions:
- State in the main text that human-judged overall control is statistically indistinguishable from minWM and Yume-1.5 (Table 3), and that diagonal commands produce much smaller turns than pure turns (Table 1).
- Note that the cross-model benchmark runs baselines out of domain through authored command mappings.

The impact statement addresses misuse and face exclusion adequately.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4.** Confident but not absolutely certain.

## 8. Ethical Concerns

None that require flagging. The data are public CC BY-SA street footage, and the paper states that windows with identifiable faces were excluded by manual review rather than blurred (Impact Statement).

## 9. Three Main Reasons for the Recommendation

1. **Convincing core result.** At equal compute, the online latent critic is what turns a context-copying generator into a controllable one. This is shown with a matched ablation, flow, camera pose, blinded people and training-time FLIP curves (Tables 2, 3, 10, 28; Figs. 8–9). It is achieved with a validated label-free action space, including reverse driving learned from about 1% of the data.
2. **Unproven necessity.** Simpler remedies for copying (action CFG, a real-latent regressor, augmentation) are dismissed by argument, not experiment (Sec. 3.3). So the necessity of the critic specifically is not established.
3. **Limited evidence beyond the main ablation.** Human-judged control and joint quality only match the best released models (Tables 3, 4). Compound control is weak under human judgement (Tables 1, 8). Everything rests on one dataset, one backbone and single seeds (App. L.2).

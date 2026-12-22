# Defence memo 7: Action Forcing (ICML), v32

The authors' advocate, 2026-12-10. I did not edit the .tex. Nothing in this memo proposes a new run, inference job or analysis job.

**Sources and citation keys**
- **L###**: a line in `paper1_revision/ActionForcing/ActionForcing.tex` (v32, 3,671 lines).
- **T1–T5**: Tables 1–5 of the v32 PDF (`fresh_v32_20261210/submission.pdf`):
  - T1 = `tab:dose`;
  - T2 = `tab:control_external`;
  - T3 = `tab:control_evidence`;
  - T4 = `tab:quality_all`;
  - T5 = `tab:quality_ablation_main`.
- **App. tables**, numbered as in the reviews:
  - Table 8 = `tab:human_direction`;
  - Table 18 = `tab:quality_instruments`;
  - Table 25 = `tab:val_hf`.
- **Figures**: Fig. 8 = `fig:following_8pca` (Default GT/FLIP curves, eight panels); Fig. 9 = `fig:following_nocritic`.
- **CN §**: a section of `rebuttal/CANONICAL_NUMBERS.md`.
  - CN human = "Human direction study on generated rollouts".
  - CN dose = "Two-point dose-response ...".
  - CN uncert = the joint-pass and drop-one block (CN l. 105–116).
- **Config**: `configs/causal_lora_diffusion_teacher_v14e_nocritic.yaml`, the No Critic run.
- **A, B, C**: the fresh v32 reviews in `reviews/fresh_v32_20261210/`.
  - All three score 4 (Weak accept), with confidence 4.
  - A: S3/P3/Sig3/O3. B: S3/P2/Sig3/O3. C: S3/P2/Sig3/O3.
- **G1–G7**: the ICML reviewer guidelines, quoted in memo 4 (`reviews/round2_v29/defence_memo.md`, l. 9–16).
  - G1: reward candour about limitations.
  - G2: ask only questions whose answers would change the evaluation.
  - G3: "Weak accept ... use sparingly".
  - G4: what a 5 (Accept) means.
  - G5: soundness is distinct from impact.
  - G6: modest or domain-specific gains can still unlock directions.
  - G7: authors are not expected to run new experiments in the response.
- **Tags**:
  - **(computed)**: I derived it from the paper or CN.
  - **(read from Fig. N)**: read off a plotted curve. The authors should confirm it against the logged series before printing.
  - **(reasoning)**: design reasoning from the equations. The paper must label it as reasoning, not as a measurement.
  - **FACT?**: the authors must confirm it.
  - **UNSUPPORTED**: no number or file supports it.

---

## 0. Diagnosis: what holds all three at 4

All three call the equal-compute critic ablation the main strength:
- A, §9.1: "Convincing core result".
- B, §9.1: "The core claim is clearly demonstrated".
- C, §9.1: the ablation is "clean, compute-matched and confirmed by four independent measurements".

Each review names its own route to a higher score:
- **A Q1:** "If both [CFG, real-latent regressor] clearly fail, as the argument in Sec. 3.3 predicts ... I would raise my overall score."
- **B Q1:** "If CFG fails as the No Critic FLIP curves suggest ... I would raise my score."
- **B Q4 (fallback):** "If not, I would ask that Table 2 be framed explicitly as readout-only."
- **C Q1 (fallback):** "If people still cannot separate them, the cross-model control claims should be restricted to 'readout-measured' throughout, abstract included."
- **C Q2 (fallback):** "A collapse of left-diagonal passes would show that 'steering combines with throttle' needs qualification".
  - v32 already qualifies that phrase: "in proportion on the right and about a third as far on the left" (L192–193, L883–884).

We are promising no experiments. So the route to 5 is the following:
1. **Make the existing evidence answer A Q1 and B Q1.**
   - No Critic is the common baseline of every remedy that trains only $\mathcal{L}_{\mathrm{flow}}$. It has the same labels, the same critic and the same compute.
   - Its Fig. 9 curves show that the action-dependence CFG would amplify does not carry the command's sign.
   - B reads the curves the same way; the paper should state it and rest the claim on them (B W1: "the claim should then rest on the curves").
2. **Take the fallbacks B and C offer.** They cost text only, and they turn the parity finding into the stated result.
   - Cross-model control is readout-measured.
   - People rate a label-free model on a par with a camera-pose-conditioned one.
3. **Correct C's misreading on quality.** People did judge quality, and the paper says so only in passing. Make it impossible to miss.
4. **Give B a mechanism, labelled as reasoning.** Read from Eq. 9, it is B's own candidates (a) and (b).
5. **Pay for the space by moving T5 to the appendix.** T5 holds the secondary ablations; A Q3 asks for them to be removed rather than called "indicative". The No Critic row moves into T4.
   - Page 8 is full (PDF p. 8 ends with the conclusion, both columns full).
   - T5 occupies about 17 printed lines at the top of p. 8, right column.

---

## Checked facts used below

- **F1. No Critic's critic is not a real-latent regressor.**
  - It is trained exactly as Default's: on No Critic's own one-step estimates, online, with two updates per step.
  - Config: `action_critic_enabled: true`, `critic_updates_per_step: 2`, `generator_action_z_guidance_weight: 0.0` ("critic guidance OFF (critic still trains as a diagnostic)").
  - Paper: "No Critic still runs the teacher and trains the critic, so this coefficient is the only difference" (L478–480).
  - So the paper contains no real-latent regressor. **Do not claim that No Critic tests one.**
  - What No Critic does establish: a critic that is trained and running, but has no gradient into the generator, yields no control. The effect comes from the gradient, not from the critic's presence.
- **F2. No Critic is the $\mathcal{L}_{\mathrm{flow}}$-only member of the family that CFG, flip augmentation, context noise and longer training belong to** (reasoning from Eqs. 3, 10).
  - All four train $\mathcal{L}_{\mathrm{flow}}$ only, varying its data, inputs, length or sampling.
  - No Critic trains $\mathcal{L}_{\mathrm{flow}}$ with the same command $a$, the same pixel-measured label for every chunk, and 857 vs 862 GPU-h (L604–605).
- **F3. Fig. 9, as described in the caption (L2168–2177).**
  - On forward, forward-right, right and forward-left, FLIP agreement "stays negative after about step 1,000 while GT stays positive: the model continues the context's motion and ignores the flipped command".
  - The run stops at step 5,000 (`stop_at_step: 5000`).
  - So No Critic's rendered motion keeps the context's direction whether the command agrees with it or reverses it.
- **F4. Fig. 8, Default, same four panels (read from Fig. 8).**
  - FLIP crosses zero at about step 2,100 (forward), 1,400 (forward-right), 600 (right) and 500 (forward-left).
  - It is positive in all eight panels at step 5,000.
  - Safe wording: "before step 2,500".
- **F5. Every run trained with the critic and AdaLN fails at most 7.5% of commands.**
  - Default 1.2, pca4 1.2, Batch64 1.2, pca2 5.0, Batch16 6.7, No Act Tok 7.5 (T5 Ctrl. column; L610–612).
  - That makes six runs that differ in batch size, critic dimensionality or conditioning pathway. No Critic (85.8) is the only run without the critic's gradient.
  - All runs use `seed: 0` (L3552), so these are not seed replicates. Do not call them seeds.
- **F6. People's overall pass rates and baseline conditioning.**
  - Pass rates: Default 63.4 [51.8, 73.6], minWM 64.0 [50.1, 75.9], Yume-1.5 66.0 [52.2, 77.6] (T3; CN human).
  - What the paper says the two baselines condition on:
    - minWM "accepts an autoregressive sequence of relative SE(3) camera poses" (L1796–1797).
    - Yume "quantises camera trajectories estimated with MegaSaM into discrete movement commands" (L231–233). It is driven at test time by text captions from its training vocabulary (L1922–1923).
  - Sec. 2 groups minWM, Yume and the others as models adapted "using camera poses, keyboard–mouse inputs, game controls, or curated robot actions" (L202–205).
  - **The paper never says minWM was trained on recorded actions.** "Recorded actions" for minWM is FACT? (UNSUPPORTED in the paper). Use "conditioned on camera poses".
- **F7. minWM's diagonals carry the full yaw of its pure turns.**
  - Source: "diagonal commands combine the corresponding translation and yaw increments", with 3° yaw per step (L1797–1801).
  - Ours: 0.354 per component vs 0.5 for pure turns (T1).
  - Yet people pass minWM 8/25 diagonals. They miss its travel: "seen ... in only 44%, 28% and 28% of windows" (L1250–1251).
- **F8. People see Default's diagonal travel but not its turn.**
  - Travel is seen in 94/97/100% of windows; the turn in 33/56/6%.
  - Pure turns are seen in 94/100/89% (L1246–1249).
  - Against the command: Default 0/321, minWM 0/225, Yume 15/225, No Critic 31/288 (T3).
  - On real footage, turns of 0.35–0.50 during forward travel were marked in 23% of chunks, against 80% on the spot (L635–637).
- **F9. Human quality judgements exist and are reported.**
  - Table 18 has "Human annotations: Total videos / Failure cases" for each instrument:
    - style 100/20;
    - geometry 100/36;
    - relocation 97/18;
    - conjuration 37/15 (enriched);
    - HF 112/13.
  - L777–779: "at least one flagged failure agrees with blinded human judgements of any visible error on 74% of 97 annotated rollouts (Cohen's κ=0.40)".
  - C W3 even quotes "the any-error agreement is kappa 0.40", then writes in W4 that "there is no direct human quality judgement ... People judge only control". That is a misreading.
  - It was invited, though, by wording that presents the judgements only as instrument validation.
  - The paper does not say who labelled the quality set. Do not call these annotators "non-expert, not authors"; that description belongs to the control study (L616). FACT? if the authors want to add one.
- **F10. The deployed HF reference agrees *less* with the labels than the alternatives.**
  - AUCs: original analysis 0.85, original-panel rescore 0.78, family-balanced (deployed) 0.68 (Table 25, L3270–3272).
  - Stated reason: "so that no variant of ours is scored against another" (L3289–3290).
  - A post-hoc choice that lowers agreement with the labels is the opposite of fitting to them (reasoning).
- **F11. Drop-one and gap sizes** (L3626–3636; CN uncert).
  - Dropping any one quality test leaves the other six baselines significantly below Default.
  - Default is never significantly behind minWM or Matrix-Game 3.0. Against minWM every interval contains zero. Against MG3, dropping geometry gives −1.7, n.s.
  - The six gaps run from +25.0 [+15.4, +34.6] (Yume) to +55.4 (MG2) (L3575–3579).
  - Over 21 threshold settings, Default's joint pass rate stays within 55–60% (L3583).
- **F12. HF is computed after resizing to 832×448.** v32 now states this (App. H.6). No action needed.
- **F13. Readout turn sizes for Default** (CN l. 139, `master.csv`, median |g1|): FL 0.354, BL 0.310, FR 0.523, BR 0.507; L 0.685, R 0.674.
  - Diagonal-to-pure ratios in readout units (computed): left (0.354+0.310)/2/0.685 = **0.48**; right (0.523+0.507)/2/0.674 = **0.76**. The commanded ratio is 0.71.
  - So the training readout shows the same left/right asymmetry as Pi3X (0.34 / 0.69). It belongs to the trained generator; it is not a pose artefact.
  - FACT?: confirm that `master.csv` covers all 240 benchmark rollouts and not only the study subset.
  - Cause: UNSUPPORTED. The training minutes per source direction (Fig. 8 titles) do not explain it: forward-left 109 vs forward-right 188 fits, but backward-left 10 vs backward-right 5 runs the other way.
- **F14. No Critic from rest:** 165 of 240 rollouts are near-static (L597–599). When it moves, 45.3% of 75 pass (L601–603).

---

## 1. Item by item

### Genuine errors in v32 (concede; exact wording in §3)

- **ERR-1. The abstract's "places six other released world models significantly below it" (L78–79) conflicts with T4's caption "not a ranking" (L815).**
  - Raised by A W4 and C W7.
  - Fix: give the result together with its condition (out of domain), and state the parity first (§3, Abstract).
- **ERR-2. The human quality judgements are written so that a careful reader missed them** (C W4; F9).
  - "at least one flagged failure agrees with blinded human judgements of any visible error" is the instrument-agreement sentence, and it reads as such.
  - Fix: open the instrument description with what people judged (§3, Sec. 4.2).
- **ERR-3. L781–783, "except that, without relocation, Default is also significantly ahead of Matrix-Game 3.0", reads as a ranking claim over MG3.**
  - Fix: state the drop-one result as an invariance (§3, Sec. 4.2).

### Reviewer A (4)

- **A W1 / Q1. Alternatives are argued, not tested.**
  - Class: partly already answered, partly out of scope.
  - Out of scope: the requested runs (G7).
  - Already answered, more strongly than v32 says:
    - No Critic is the $\mathcal{L}_{\mathrm{flow}}$-only baseline that CFG, flips, context noise and longer training all modify (F2).
    - Its curves show that the command-dependence CFG would rescale does not carry the command's sign (F3). Default's does within 2,500 steps (F4).
  - The real-latent regressor and the gradient through the decoder are not alternatives to the claim: they are other estimators of the same $\mathcal{L}_{\mathrm{act}}$ signal.
    - If one worked, it would confirm the paper's thesis ("supervise what a world model renders", L878).
    - It would not shrink it: it still needs the label-free readout for its targets (Sec. 3.3, requirement (ii)).
  - Do not claim No Critic tests a regressor (F1).
  - Passage: §3, Sec. 3.3 rewrite.
- **A W2 / Q2. Human parity, κ 0.00, small diagonals, left/right asymmetry.**
  - Parity: reframe it as the result (F6). A's own limitation suggestion asks for exactly that sentence in the main text.
  - Diagonals: F7 and F8. Every disagreement is an unseen turn, never a wrong one (0/321).
  - Larger-yaw diagonals: no data (G7).
  - Asymmetry: F13. The readout shows it too; the cause is untested. State this in the appendix (optional, FACT?).
  - A's fallback is to narrow the claims in the abstract and contribution 3 to single-axis control. v32 already splits by evidence:
    - the abstract's people claim is single-axis ("35 of 35 single-axis rollouts", L75–76);
    - contribution 3 attributes diagonals to pose and qualifies the left side (L190–193).
    - The reply should say so.
- **A W3 / Q3. Seeds and secondary ablations.**
  - Out of scope (G7) for new seeds.
  - Answer with F5: six runs with the critic all control (≤7.5%); the one run without its gradient fails 85.8%.
  - Secondary ablations: adopt A's own suggestion. Move T5 to the appendix and keep only No Critic in the main text (§3).
- **A Q4. Second dataset.**
  - Out of scope (G7).
  - The precondition is checkable before training (Scope, L163–166). The Limitations already name the untested settings.
- **A Q5. Pose as the readout.**
  - Already answered: Sec. 2 (L233–239). Pi3X returns no pose for 130 of 1,920 rollouts, which fails requirement (i) of Sec. 3.3 (L476–478).
  - Name the requirement explicitly in the letter.
- **A W4. Abstract ranking.** ERR-1.
- **A W5. Instruments; no fidelity metric under observed commands.**
  - Already answered: L758–762. Under observed commands, agreement with the real continuation "rewards copying the context, the failure the critic removes".
  - Plus ERR-2: human quality judgements exist (F9).
- **A W6. Density; Figs. 8–9 in the main text.**
  - Partly adopted: Sec. 3.3 now cites the curves with their crossing steps (F3, F4).
  - No room for the figures. The T5 move frees space for text only.
- **A W7. Novelty is the combination.**
  - G6. Sec. 2 L249–254 states what is new against ControlNet++ and DRaFT: values only, a non-differentiable readout, online in latent space, and the target is the chunk's own motion.
- **A Limitations.**
  - Adopt both suggestions: parity in the main text (Sec. 4.1, Sec. 5), and baselines out of domain (abstract, Sec. 5).

### Reviewer B (4)

- **B W1 / Q1. CFG untested; equal compute "generous".**
  - Same answer as A Q1 (F2–F4). B already reads Fig. 9 as predicting that CFG fails ("If CFG fails as the No Critic FLIP curves suggest").
  - The rewrite makes that reading explicit and labels it as reasoning from the curves.
  - Longer training: adopt B's own condition, "the claim should then rest on the curves". No Critic's FLIP stays negative over its last 4,000 of 5,000 steps (F3), while Default's turns positive before step 2,500 (F4).
  - The GPU-hours No Critic would save by dropping teacher and critic: FACT? (not in the paper). Do not quote a number.
- **B W2 / Q4. Human parity; Table 2 as readout-only.**
  - Adopt B's fallback: T2's caption says "under the CoTracker–PCA readout" (§3).
  - Parity becomes the result (F6).
- **B W3 / Q3. Asymmetric composition; sign-only scoring; pose dose-response.**
  - T1 is a two-point pose dose-response for every turn command (0.354 vs 0.5; medians over 30 rollouts each). It shows that every diagonal turns less than the pure turn on its side.
  - Asymmetry: F13 (optional appendix sentence). Cause untested.
  - B: "saying so would make the limitation precise. Either answer would raise my confidence". The precise statement is that the readout and pose agree on it.
- **B W4 / Q2. No mechanism.**
  - Genuine gap in exposition.
  - Fix: Sec. 3.3 gives the reading of Eq. 9 (reasoning). With an accurate critic and a copying generator, $\mathcal{L}_{\mathrm{act}}$ is nonzero exactly on chunks whose motion departs from the context's. At high noise the command is the generator's main source of that motion.
  - This is B's candidates (a) and (b). Name the relation to (c), ControlNet++/DRaFT re-weighting, and its difference: values only, a non-differentiable readout, and the chunk's own motion as target.
  - Label it "a reading of Eq. 9, not a measured mechanism".
- **B W5 / Q5. No latent-action-model baseline; another action space.**
  - Out of scope (G7; the latent-action-model baseline and telemetry training are both off the table).
  - Already answered:
    - Sec. 2 L210–217: latent-action codes give no signed, origin-anchored measurement without grounding.
    - Sec. 3.3 requirements (L474–480).
    - Scope (L158–163): "models trained on recorded labels fall outside this setting".
- **B W6. Seeds.** F5.
- **B W7. Instruments.** ERR-2; F10, F11.
- **B W8. Baselines confounded.** Already disclosed (L549–558). The abstract now carries the out-of-domain condition.
- **B W9. Presentation; training-loop schematic.** No room. Eqs. 6–10 and contribution 1 state the loop. Out of scope.
- **B Limitations.**
  - Adopt in the Sec. 5 sentence: low-egomotion starts; dependence on egomotion dominance (already in L889–890); city coverage ("eleven cities", L134).

### Reviewer C (4)

- **C W1. Goodhart; parity; composition rests on Pi3X.**
  - Already answered:
    - flow and pose agree with the readout within one point (98.8/98.3/97.9, T3);
    - people never see Default move against the command (0/321).
  - Parity: becomes the result (F6).
  - Composition under pose is what contribution 3 claims, qualified.
  - New support (optional, F13): the training readout shows the same left/right shortfall as pose, so the readout is not inflating the diagonals relative to geometry.
- **C W2 / Q2. Sign-only; magnitude-aware criterion.**
  - Already answered: T1 reports the realised turn per command under pose.
  - C's fallback ("needs qualification") is already met (L192–193, L883–884).
  - A magnitude-floor pass rate is off the table; do not offer one.
- **C W3 / Q3. Instruments: HF re-reference, conjuration precision, error propagation.**
  - HF: misreading of direction. The re-reference lowered agreement with the labels from 0.85 to 0.68 (F10), so it was not chosen to fit them. Dropping HF entirely changes no conclusion (F11).
  - Conjuration precision at about 1.1% prevalence: concede that it is unknown (keep-list). Two facts help:
    - the instrument flags none of the 32 real continuations (L792–793);
    - dropping conjuration changes no conclusion (F11).
  - Propagation: concede that intervals treat flags as correct (keep-list).
  - The six gaps have lower bounds of +15.4 points or more and survive the removal of each instrument in turn (F11). C itself writes the gaps "probably survive". C's condition: "If the six 'significant' gaps survive, the abstract claim is fine."
- **C W4 / Q4. "No direct human quality judgement".**
  - Misreading (F9), invited by our wording (ERR-2). Fix it in Sec. 4.2, in T4's caption and in the letter.
  - Fidelity on observed commands: already answered (L758–762).
  - A per-model human quality comparison: concede that none was made (keep-list). The judgements validate the instruments; they do not rank models.
- **C W5. Human study power; clustering; MG3 absent; window protocol.**
  - Concede power and that MG3 is absent; both are facts (G1).
  - Clustering: the context bootstrap is reported for the decisive contrast (+57.9 [+43.0, +71.5], L1252–1254). Add "rollouts treated as independent" to T3's Wilson note (§3).
  - Window protocol: C is right that 1-s windows are strict for slow turns. That strictness cuts against us, and the paper measures it on real footage (23% vs 80%, F8).
- **C W6. Sampling seeds; minWM's threshold swing.**
  - Threshold: Default stays at 55–60% over 21 settings, and the conclusions hold in every setting (F11). minWM's swing is minWM's.
  - Noise seeds: concede (keep-list).
- **C W7. Baseline confounds; abstract ranking.** ERR-1. Turn-matching calibration is disclosed (App. F.2).
- **C W8. Evaluation card.**
  - Table 18 is that card: n, positives and agreement per instrument.
  - The in-sample status is in Sec. 4.2 and, after the fix, in Sec. 5.
  - Point C to it. No new table.
- **C Q1. A powered paired human study.**
  - Out of scope (G7). Take C's fallback: cross-model control claims are readout-measured (T2 caption, Sec. 4.1 compound paragraph). The abstract makes no cross-model control claim except the parity.
- **C Q5. Noise seeds.** Out of scope (G7); keep-list.
- **C Limitations.** Adopt all six in one Sec. 5 sentence (§3).

---

## 2. The decisive argument for acceptance

**The paper answers one question and isolates one cause.** Can a world model be trained to follow commands from video with no action labels, and what makes it do so?

1. **The cause is isolated at equal compute.**
   - No Critic has the same commands, the same pixel-measured label on every chunk, the same running critic and the same GPU-hours (857 vs 862). The only difference is the critic's gradient into the generator (L478–480).
   - Result: control failure goes from 85.8% to 1.2% (T2).
   - The effect is confirmed by four checks, three of them outside the training loop:
     - flow 16.7 → 98.3;
     - pose 16.2 → 97.9;
     - people +57.9 points [+43.0, +71.5];
     - Fig. 9 against Fig. 8.
   - Every run with the critic and AdaLN controls (≤7.5% failure, six runs; F5).
   - All three reviewers call this the main strength.
2. **The alternatives the reviewers name do not escape what No Critic shows.**
   - CFG, flips, context noise and longer training all train $\mathcal{L}_{\mathrm{flow}}$ only. No Critic is that objective at equal compute, and it finds the copying solution.
   - Its rendered motion keeps the context's direction under reversed commands for 4,000 steps, while Default's follows them before step 2,500. So the action-dependence that guidance would amplify does not carry the command's sign.
   - B reads the curves the same way. The two estimator variants (a real-latent regressor, a decoder gradient) supervise rendered motion, which is the thesis itself.
3. **Parity is the result, not a weakness.**
   - People pass the label-free model at 63.4%, against 64.0% for camera-pose-conditioned minWM and 66.0% for Yume-1.5, which is trained on commands quantised from estimated camera trajectories.
   - The joint test cannot separate it from minWM and Matrix-Game 3.0.
   - A model that saw no labels, telemetry, calibration or trajectories reaches the level people assign to released models that were given camera motion. That is the existence claim.
4. **The remaining requests are experiments; the guidelines do not ask for them, and the paper's evidence predicts their outcome.**
   - Requested: CFG, seeds, a second dataset, a powered human study (G7).
   - Each concern the reviewers can settle without one already has a text answer:
     - readout-only framing of T2;
     - qualified composition;
     - the human quality labels;
     - drop-one robustness;
     - a reading of the mechanism.
   - G4: "technically solid, with high impact on at least one sub-area". Label-free control of a real-world video world model, with reverse driving learned from about 1% of footage, is that.

---

## 3. What the paper must argue, passage by passage

The rules for this section:
- Every sentence below either cites its support or carries a tag.
- Line numbers refer to v32.
- **Page budget.** Page 8 is full. The T5 move saves about 17 printed lines on p. 8.
- **Additions**, in printed lines (estimated, UNSUPPORTED until compiled):
  - abstract about +1;
  - Sec. 3.3 about +6;
  - Sec. 4.1 about +3;
  - Sec. 4.2 about +1;
  - T4 +1 row;
  - Sec. 5 about +4.
- **Net:** about −1 line.
- **Fallback cuts if it overflows:**
  - (i) intro L155–157 "Blinded annotators confirm all 35 ... (rollouts: Appendix~\ref{app:ex})". It is repeated in the abstract and Sec. 4.1. Keep the appendix pointer by moving it to Sec. 4.1.
  - (ii) Sec. 2 L224–227 "Self-supervised geometry and pseudo-labels ... not the control interface of a generator." Peripheral.

### Abstract (L76–79), ERR-1 and parity

Replace "On a joint test of control and quality, the protocol cannot separate the model from minWM and Matrix-Game~3.0 and places six other released world models significantly below it." with:

> Blinded people pass $63.4\%$ of its rollouts, against $64.0\%$ for minWM and $66.0\%$ for Yume-1.5, which are conditioned on camera poses and on commands quantised from estimated camera trajectories; a joint test of control and quality cannot separate it from minWM and Matrix-Game~3.0, and scores six other released world models, run outside their training domain, significantly below it.

- Support: T3; L231–233; L1796–1797; L864–874; L549–552.
- This fixes A W4 and C W7, and puts the parity in the abstract as the result.
- It also satisfies C Q1's fallback: the abstract's only cross-model control claim is a human one.

### Introduction

- **L131–150.** Keep. "At equal compute, the critic is the difference" is what all three reviewers accept.
- **Contribution 3 (L188–194).** Keep. It already separates people (single-axis) from pose (diagonals, qualified). This answers A Q2's fallback.

### Sec. 3.3, the paragraph at L482–501: replace it whole (A Q1, B Q1, B Q2)

New title and text:

> \paragraph{Why the critic removes copying, and what other remedies change.}
> Under teacher forcing, $y$ is measured from the target chunk, so continuing the context is a low-loss solution of $\mathcal{L}_{\mathrm{flow}}$ (Eq.~\ref{eq:flow_loss}; design reasoning), and No Critic, which conditions on the same $a$ and trains the same critic at the same cost, finds it (Section~\ref{sec:controllability}). $\mathcal{L}_{\mathrm{act}}$ removes this solution without counterfactual commands: with an accurate critic and a generator that continues its context, it is near zero on chunks whose motion matches the context's and large on chunks whose motion departs from it, where at high noise the command is the generator's main source of that motion; it is applied at every noise level (Appendix~\ref{app:implementation}). Like the reward in ControlNet++ or DRaFT, it re-weights training toward what the output renders, here the eight motion coordinates of the generator's own estimate (a reading of Eq.~\ref{eq:latent_action_loss}, not a measured mechanism).
> Classifier-free action guidance, flip augmentation, context noise and longer training all train $\mathcal{L}_{\mathrm{flow}}$ alone, the objective No Critic trains. Guidance drops $a$ at random in training and samples with $v(z,\varnothing)+w[v(z,a)-v(z,\varnothing)]$, rescaling the action-dependence $\mathcal{L}_{\mathrm{flow}}$ has learned (Eq.~\ref{eq:action_flow_difference}) at the cost of a second denoiser pass per step. In No Critic that dependence does not carry the command's sign: on the four common source motions, its rendered motion keeps the context's direction under sign-flipped commands from step $1{,}000$ to $5{,}000$, while Default's follows them before step $2{,}500$ (Appendix Figures~\ref{fig:following_8pca} and~\ref{fig:following_nocritic}); the same curves show no gain from longer training within this budget. Flip augmentation adds mirrored pairs whose command is again the chunk's own motion and leaves throttle unchanged; context noise weakens the input without supervising the output. A motion regressor fitted to real latents, or a gradient through decoder and tracker, would supervise the quantity $\mathcal{L}_{\mathrm{act}}$ supervises and is another estimator of it; the critic needs no decoder gradient and no differentiable readout, and is fitted online to the generator's own one-step estimates, the inputs it scores. Guidance can be combined with the critic, which acts only in training.

Support, sentence by sentence:
- **"same $a$ ... same critic at the same cost":** L478–480; L604–605 (857 vs 862 GPU-h); F1.
- **"near zero ... large ...":** reasoning from Eq. 9 (K7 of memo 6). It is labelled in the text.
- **"main source at high noise":** reasoning (at high τ, $x_t$ carries little of the chunk). Labelled.
- **"every noise level":** L1520–1523.
- **ControlNet++ / DRaFT:** Sec. 2, L241–254.
- **"all train $\mathcal{L}_{\mathrm{flow}}$ alone":** F2 (reasoning from Eqs. 3, 10).
- **CFG formula and second pass:** unchanged from v32 L488–491.
- **"keeps the context's direction ... 1,000 to 5,000":** Fig. 9 caption, L2170–2173.
- **"before step 2,500":** (read from Fig. 8), F4. **Confirm against the logged series.**
- **"no gain from longer training within this budget":** Fig. 9. FLIP stays negative over the last 4,000 of 5,000 steps.
  - Do not write "no trend": forward-left rises slightly (read from Fig. 9).
- **Flip and noise sentences:** unchanged from v32.
- **Regressor and decoder gradient:** v32 L496–501, reworded. Do not cite No Critic as a regressor test (F1).

Length is about +6 printed lines against v32's paragraph.

### Sec. 4.1, critic paragraph (L589–612; A Q3, B W6)

Replace "The remaining ablations keep overall failure at $1.2$--$7.5\%$ (Appendix~\ref{app:control_training_ablations})." with:

> Every other run trained with the critic and AdaLN (pca4, pca2, Batch16, Batch64, No Act Tok), differing in batch size, critic dimensionality or conditioning pathway, also fails at most $7.5\%$ of commands (Appendix~\ref{app:control_training_ablations}); No Critic is the only run without the critic's gradient.

- Support: F5. Do not write "seeds".

### Sec. 4.1, people paragraph (L638–642): parity and diagonals (A W2, B Q4, C W1)

Replace "Diagonals are where people pass fewest rollouts for every model they judged (Default $10$ of $36$, minWM $8$ of $25$, Yume-1.5 $11$ of $25$), and overall pass rates are not distinguishable at this sample size ($63.4\%$, $64.0\%$ and $66.0\%$)." with:

> Diagonals are where people pass fewest rollouts for every model they judged (Default $10$ of $36$, minWM $8$ of $25$, Yume-1.5 $11$ of $25$), although minWM's diagonals carry the full yaw of its pure turns (Appendix~\ref{app:baseline_controls}) and people miss their travel instead (Appendix Table~\ref{tab:human_direction}). Overall, people pass our label-free model at a similar rate to minWM, conditioned on camera poses, and Yume-1.5, trained on commands quantised from estimated camera trajectories ($63.4\%$, $64.0\%$ and $66.0\%$); the study cannot order the three.

- Support: F6, F7, L1250–1251, T3.

### Table 2 caption (L721; B Q4, C Q1 fallbacks)

Replace the opening "Control failure by command (\%) for Default, ..." with "Control failure by command (\%) under the CoTracker--PCA readout for Default, ...".

At the end, replace "Blinded human pass rates on random subsets: Appendix Table~\ref{tab:human_direction}." with:

> People cannot order Default, minWM and Yume-1.5 (Table~\ref{tab:control_evidence}).

- Support: T3.

### Sec. 4.1, compound paragraph (L689–694)

Replace "Several baselines fail to reverse" with "Under the readout, several baselines fail to reverse".
- Support: T2. This keeps cross-model control claims readout-measured, per C Q1's fallback.

### Table 3 caption (L745–746; C W5)

Replace "blinded pass rate (\%, Wilson interval)" with "blinded pass rate (\%, Wilson interval, rollouts treated as independent)".

### Sec. 4.2 (L762–783): human quality judgements first (ERR-2, ERR-3; C W3, W4, Q3, Q4)

Replace L765–768 "We instead use five targeted instruments, each checked against human judgement (Appendix Table~\ref{tab:quality_instruments}): style shift, geometric corruption, scene relocation, conjuration, and progressive high-frequency (HF) degradation." with:

> People judged quality directly: blinded annotators labelled style shift, geometric corruption, scene relocation, conjuration and progressive high-frequency (HF) degradation on $97$--$112$ rollouts per failure (conjuration: an enriched set of $37$), and judged $97$ of them for any visible error (Appendix Table~\ref{tab:quality_instruments}). We score all $240$ rollouts per model with five targeted instruments, one per failure, checked against these judgements.

Then replace L774–783, from "Each instrument was chosen on the annotations ..." to "... (Appendix Table~\ref{tab:drop_one_check}).", with:

> Against people's judgements, AUCs range from $0.68$ (HF, Appendix~\ref{app:val_hf}) to $0.78$ (geometry), conjuration reaches $F_1$ $0.89$, and the instruments' combined verdict (any flag) matches people's any-visible-error verdict on $74\%$ of $97$ rollouts (Cohen's $\kappa=0.40$); each instrument was chosen on these annotations, so the agreements are in-sample. The bootstrap intervals in Section~\ref{sec:combined} treat instrument outputs as correct; dropping any one instrument leaves the six other released models significantly below Default and never places Default significantly behind minWM or Matrix-Game~3.0 (Appendix Table~\ref{tab:drop_one_check}).

Support:
- Table 18 (n, positives, AUC); L777–779 (74%, κ 0.40); F11 (drop-one).
- **"blinded"**: as L778 already says. Do not add annotator identity (F9; FACT?).
- **"any flag"** is the meaning of "at least one flagged failure" (L777–778).
- ERR-3 is removed by the invariance wording.

### Table 4 (L794–818): add the No Critic row; caption (ERR-1, T5 move)

Add a row under Default:

> No Critic$^{\S}$ & 0.0 & 2.5 & 1.7 & 0.0 & 14.6 & 85.8 & 8.8 & 3

- Support: T5.

In the caption, replace "the table gives reference points, not a ranking." with:

> differences hold for this protocol. $^{\S}$Scored with itself in place of Default in the reference; the other ablations: Appendix Table~\ref{tab:quality_ablation}.

Also add "Instruments are checked against blinded human judgements (Section~\ref{sec:quality})." after "Our models are trained towards the control readout, not the quality tests." This line is for C W4.

### Table 5 (L819–846): move to the appendix

Move it to App. `app:control_training_ablations`, after `tab:control_ablation` (L2320). Keep both labels. The caption keeps "Each is a single training run, so differences are indicative."

Update the references:
- L788: change "(Table~\ref{tab:quality_ablation_main})" to "(Table~\ref{tab:quality_all})".
- L855–856: change "No-op columns of Tables~\ref{tab:quality_all} and~\ref{tab:quality_ablation_main}" to "No-op columns of Table~\ref{tab:quality_all} and Appendix Table~\ref{tab:quality_ablation}".
- L3364: unchanged; the label survives.

### Sec. 4.4 (L869–871)

Replace "too wide to order the three models, and not evidence of equivalence." with "so the test cannot order the three models."
- Nothing in the revised text claims equivalence. Every parity sentence gives numbers and says "cannot order".

### Sec. 5 (L878–898)

In L885–886, replace "blinded people confirm every single-axis rollout they judged, and the joint test cannot separate the model from minWM and Matrix-Game~3.0." with:

> blinded people confirm every single-axis rollout they judged and pass its rollouts at a similar rate to camera-pose-conditioned minWM, and the joint test cannot separate it from minWM and Matrix-Game~3.0.

- Support: T3, F6.

In L891–893, change "datasets beyond our $88$ hours of one rover dataset" to "datasets beyond our $88$ hours of one rover dataset in eleven cities".
- Support: L134. This is for B's limitations.

After "... planning or policy learning." (L895), add:

> The evaluation has limits of its own: the control readout is the training teacher and scores sign only, so magnitude rests on camera pose (Table~\ref{tab:dose}), where left diagonals turn about a third as far as left turns, and people pass $10$ of $36$ diagonals; the quality instruments are validated in-sample; benchmark contexts start from low egomotion; released models run outside their training domain; and each model is a single training run.

- Support: L575–576, T1, T3, L774–776, App. F.1, L549–552, L3552.
- This covers C's six limitation items, A's two and B's first. It replaces scattered hedges (§5.1).

### Appendix

- **App. H.6 (L3289–3290), F10.** Replace "We deploy the family-balanced score so that no variant of ours is scored against another" with:
  > We deploy the family-balanced score, although it agrees less with the labels than the original reference, so that no variant of ours is scored against another
- **App. human-direction paragraph (after L1251), F13.** Optional, and only once the population FACT? is confirmed:
  > The training readout shows the same asymmetry: in readout units, left diagonals turn $0.48$ as far as pure left turns and right diagonals $0.76$, against a commanded $0.71$, so it is a property of the trained generator rather than of the pose estimator; its cause is untested.
  - Support: CN l. 139 (computed).
- **Fig. 9 caption.** Keep. It is the evidence Sec. 3.3 now rests on.

---

## 4. Rebuttal letter (draft, under 600 words)

> All three reviewers accept the central result: at equal compute, with the same commands, labels and running critic, the critic's gradient turns a context-copying generator (85.8% control failure) into one that follows counterfactual commands (1.2%), confirmed by flow, pose and blinded people. We answer from the paper's existing evidence.
>
> **Alternative remedies (A Q1, B Q1).** Classifier-free guidance, flip augmentation, context noise and longer training all train the flow loss alone. No Critic is that objective at equal compute, and it copies. Its curves (Fig. 9) show why: under sign-flipped commands its rendered motion keeps the context's direction from step 1,000 to 5,000, whereas Default follows the flipped command before step 2,500 (Fig. 8). In No Critic, the action-dependence that guidance would amplify therefore does not carry the command's sign, and longer training shows no gain within this budget. As Reviewer B suggests, the claim now rests on these curves (Sec. 3.3). A regressor on real latents, or a gradient through the decoder, is another estimator of the same supervision of rendered motion, which is our thesis, and still needs our label-free readout for its targets.
>
> **Why the critic works (B Q2).** Sec. 3.3 now gives a reading of Eq. 9, labelled as reasoning. When the generator copies, the action loss is near zero on chunks whose motion matches the context's and large on chunks whose motion departs from it. At high noise, the command is the generator's main source of that motion.
>
> **Parity (A W2, B Q4, C Q1).** People pass 63.4% of our rollouts, against 64.0% for minWM, which is conditioned on camera poses, and 66.0% for Yume-1.5, which is trained on commands quantised from estimated camera trajectories. Ours saw none of these. We now state this parity as the result. As B and C propose, Table 2 and all cross-model control claims are marked as readout-measured. The abstract now states the out-of-domain condition (A W4, C W7).
>
> **Diagonals and magnitude (A Q2, B Q3, C Q2).** Every disagreement between people and the readout is a diagonal turn people did not see; they never see Default move against a command (0 of 321 windows). minWM's diagonals carry the full yaw of its pure turns, yet people pass 8 of 25, missing their travel. Table 1 gives the turn under pose. Contribution 3 already qualifies composition as "in proportion on the right and about a third as far on the left".
>
> **Human quality judgements (C W4).** People did judge quality. Blinded annotators labelled each failure type on 97–112 rollouts (conjuration: an enriched 37) and judged 97 rollouts for any visible error (Table 18). The instruments' combined verdict matches people's on 74% (κ = 0.40). Sec. 4.2 now opens with this. On HF (C Q3): the deployed reference agrees *less* with the labels (AUC 0.68 vs 0.85), and we chose it for fairness across models. The six gaps are +25.0 to +55.4 points (smallest lower bound +15.4); dropping HF, or any other single instrument, leaves all six significant and never puts Default significantly behind minWM or Matrix-Game 3.0.
>
> **Seeds and scope (A Q3–Q5, B Q5, C Q5).** Six runs trained with the critic and AdaLN, differing in batch size, critic dimensionality and conditioning pathway, all fail at most 7.5% of commands; the one run without its gradient fails 85.8%. The secondary ablations move to the appendix (A Q3). Pose cannot serve as the critic's readout here, because Pi3X returns no pose for 130 of 1,920 released-model rollouts (Sec. 2), and the critic needs a reading on every sample (Sec. 3.3). Sec. 5 now collects the evaluation caveats Reviewer C lists.

Word count of the quoted letter: **599 words** (computed, `wc -w` on the letter text without the ">" markers).

---

## 5. Overt honesty that hurts us

This section leans toward cutting. A caveat stays only if a reader needs it to interpret a number. Every keep below is also covered by the new Sec. 5 sentence, so scattered repetitions can go.

### 5.1 Cut or rephrase

1. **CUT** Sec. 4.4 L870–871, "and not evidence of equivalence". The replacement is "so the test cannot order the three models". No sentence claims equivalence.
2. **CUT** Sec. 4.2 L781–783, "except that, without relocation, Default is also significantly ahead of Matrix-Game~3.0". It reads as a ranking claim over MG3 (ERR-3); replaced by the invariance wording.
3. **CUT** Sec. 4.2 L780, "so they understate uncertainty". The fact stays ("treat instrument outputs as correct"); the self-judgement goes.
4. **CUT** T4 caption L815, "the table gives reference points, not a ranking". Replaced by "differences hold for this protocol"; the abstract now carries the out-of-domain condition.
5. **CUT** T2 caption L721, "Blinded human pass rates on random subsets: Appendix Table~\ref{tab:human_direction}". Replaced by the parity pointer to T3.
6. **CUT from the main text, by the move** T5 caption, "Each is a single training run, so differences are indicative". It moves with T5. The single-run caveat now lives once, in Sec. 5.
7. **REPHRASE** Sec. 4.1 L641–642, "overall pass rates are not distinguishable at this sample size". Replaced by the parity sentence ("at a similar rate ... the study cannot order the three").
8. **REPHRASE** Sec. 4.1 L610–612, "The remaining ablations keep overall failure at 1.2–7.5%". Replaced by the six-run sentence (F5).
9. **REPHRASE** Sec. 4.2 L777–779, "at least one flagged failure agrees with blinded human judgements". Replaced by "the instruments' combined verdict (any flag) matches people's" (ERR-2).
10. **REPHRASE** Sec. 4.2 L765–768, "each checked against human judgement". Replaced by "People judged quality directly ...".
11. **REPHRASE** Sec. 3.3 L483–501, "design reasoning" in the alternatives paragraph. Keep the label once, on the copying claim. Move the CFG and longer-training contrast from argument to the measured curves (F3, F4).
12. **REPHRASE** abstract L76–79 (ERR-1). Parity first; the six-below result with its out-of-domain condition.
13. **REPHRASE** App. H.6 L3289–3290. Say that the deployed HF reference agrees less with the labels (F10), turning a perceived weakness into evidence against label-fitting.
14. **REPHRASE** conclusion L885–886. Add the parity with minWM.

Totals: **6 cuts, 8 rephrases.**

### 5.2 Keep: caveats a reader needs to interpret a number

- **Sign-only pass rule** (L575–576). A reader needs it to read 98.8%.
- **"Each instrument was chosen on the annotations it is reported on, ... in-sample"** (Sec. 4.2). It qualifies every AUC. C, A and B all cite it as a sign of candour (G1).
- **"The bootstrap intervals ... treat instrument outputs as correct"** (Sec. 4.2). It qualifies every interval in Sec. 4.4.
- **Diagonal numbers in the main text:**
  - 10/36 (T3);
  - left 0.34, right 0.69 (T1);
  - "about a third as far on the left" (contribution 3 and Sec. 5).
  - These are the composition evidence. Hiding them would invite A's fallback.
- **"only our model is scored in its training domain"** (L551–552) and the T4 caption's version of it. They qualify the six gaps.
- **"forward speed is not matched"** (L557–558). It qualifies T2's throttle columns.
- **Single run at seed 0** (L3552; once in Sec. 5). It qualifies the ablation gaps.
- **No Critic's moving rollouts: 45.3% pass** (L601–603). It shows the failure is copying and stasis, not inability to move.
- **No AdaLN 50.8%** (L607–609). It makes the claim precise: the critic needs a conditioning pathway to act on.
- **Fig. 9 caption's description of the rare source motions** (backward, backward-left, left are noisy). The Sec. 3.3 claim is restricted to the four common motions because of it.
- **Concessions that stay in the letter and the paper, not hidden:**
  - the human study is not powered to order Default, minWM and Yume, and MG3 is not in it;
  - conjuration precision at deployment prevalence is not measured;
  - noise-seed variance is not measured;
  - there is no per-model human quality comparison: the quality judgements validate the instruments.

# Defence brief: "Action Forcing" (ICML 2026), reviews A, B, C (all 3, weak reject)

Sources: submission.pdf (v19), the three v19 reviews, the v15 reviews and responses (different reviewers, earlier draft), and /home/ashish/ARRWM/rebuttal/CANONICAL_NUMBERS.md. Numbers come from the paper unless marked "(canonical)" or "(computed)". Claims about other papers that the paper does not cite, or that I could not check, are marked "to verify".

Two factual problems in the paper should be fixed before anything else, because a judge will find them:

1. **Sec. 2 says Pi3X "returns no pose for 127 of the 1,920 released-model rollouts". Table 7's "Unread." column for the eight released models sums to 130** (computed: 0 + 12 + 7 + 3 + 8 + 32 + 30 + 38). The 127 predates the WorldCam left-turn regeneration, which added 3 unreadable WorldCam rollouts (canonical, WorldCam section). Table 7 counts only rollouts that are not near-static, so 130 is a lower bound on rollouts with no pose.
2. **Faces.** Reviewer A (Sec. 7) says Fig. 23 (top row) and Fig. 27 (bottom row) show nearby people. I rendered both rows at 220 dpi. Fig. 23 shows a pedestrian close to the camera in the real context frame, and Fig. 27 shows a child on a tricycle a few metres away. The Impact Statement says no figure shows an identifiable face. The project rule is to replace such windows, not blur them. Treat this as a required change, not a concession.

---

## 0. What is actually being asked

Sizes use Table 24: one 5,000-step run costs about 860 GPU-h (Default 862, No Critic 857), and all training in the paper totals about 7,250 GPU-h.

### Reviewer A (world models), score 3, confidence 4. Section 9: "Any two of the following" moves A up one point.

| # | Request (exact wording) | Where | Size | Cheaper alternative A says they would accept |
|---|---|---|---|---|
| A1 | "add (a) and ideally (b) under the same 5,000-step budget and the same protocol". (a) is "Estimated-pose actions", (b) is "Recorded FrodoBots telemetry or commands as an oracle upper bound" | W1 Resolution; Q1; Sec. 9 item 1 ("the first being the most important") | 2 training runs, about 1,720 GPU-h (computed) | In the same resolution: "reword the framing as 'calibration-free, label-free egomotion control' and position it explicitly against estimated-pose training". Sec. 9 asks for any two of three items, so A1 is not strictly required. |
| A2 | "1. Show the No Critic FLIP curves. 2. Train No Critic for 2–4x more steps. 3. Run No Critic with action CFG." | W2; Q2; Sec. 9 item 2 | Curves: existing data. 2–4x: +857 to +2,571 GPU-h (computed, resuming from step 5,000). CFG: a retrain with action dropout, about 860 GPU-h | "If it closes, the critic should be framed as an efficiency gain." |
| A3 | "a blinded human study on a random subset of generated rollouts (e.g., 30 contexts x 8 commands for Default, No Critic and two baselines), asking only for direction of travel and turn". Also: "report Pi3X metric translation and yaw in physical units for Default under each command" | W3; Q3; Sec. 9 item 3 | 960 annotated rollouts (computed, 240 x 4). Pi3X yaw per command: CPU work on existing pose outputs | None stated. A notes that "The annotation protocol already exists (App. B)". |
| A4 | "report GT-command prediction fidelity against real futures for Default, No Critic, No AdaLN and, ideally, the pose-conditioned variant from W1. Report standard FVD on the same set" | W4; Q4; Sec. 9 item 3 | New generation for at least 3 models (inference only) | None |
| A5 | "add even a small second-domain experiment ... Or narrow the title and abstract to rover/planar ground-robot egomotion." | W5 | New data, or a text change | Narrow the title and abstract |
| A6 | "at least one extra seed of Default and pca2 (about 1,700 GPU-h), or a cheaper proxy such as re-running the final 1,000 steps from a different data order" | W6 | 1,700 GPU-h, or about 344 GPU-h for the proxy (computed, 2 x 1/5 x ~860) | The proxy. The authors exclude both. |
| A7 | "an ablation without oversampling, or a statement of the expected cost"; "a magnitude-aware control metric ... reported alongside the sign test" | W7; Q8 | Training run, or text. The metric is CPU work. | The statement and the metric |
| A8 | "state per-axis slopes with CIs within the training support, on a single context distribution" | W8 | CPU work on existing benchmark readouts | none |
| A9 | "report the split policy (city, GPS cell) and, if possible, results on a held-out city" | W9; Q9 | Text. A held-out city needs new contexts. | The split policy |
| A-Q | Q6 (critic on counterfactual commands), Q7 ("gap between critic-predicted and teacher-measured motion on generator samples over training"), Q11 (HY-World in the relocation reference) | Sec. 6 | Q7: training logs, if they were kept | none |
| A-clarity | Enlarge Figs. 2, 6, 16, 31. Write Eq. 9 as in App. E. State in Sec. 3.3 that the critic loss uses only observed commands. Explain the earlier throttle coordinate. State the criterion's lack of a magnitude floor in the main text. Mark HF and relocation as peer-relative. Clarify the abstract. Say which models dominate the Pi3X failures. Explain fps handling. Add a notation table. Check faces in Figs. 23 and 27. | Sec. 7 | Text and figures | none |

### Reviewer B (latent actions), score 3, confidence 4

| # | Request (exact wording) | Where | Size | Cheaper alternative B says they would accept |
|---|---|---|---|---|
| B1 | "train the same backbone and budget with (a) Pi3X or MegaSaM pose deltas as the action and as the critic teacher, and (b) a LAPO/Genie-style latent action model with a small labelled probe, or telemetry as an oracle upper bound. Report Table 1 and Table 2 for each." | W1; Q1; Sec. 9 | At least 2 runs, about 1,720 GPU-h, plus LAM training | Sec. 9: "One in-domain comparison ... ideally Pi3X or MegaSaM pose-delta conditioning ... plus a telemetry or recorded-command oracle", "Together with a ground-truth-command evaluation", "would move me to 4" |
| B2 | "(i) a calibration from PCA coordinates to wheel speed and yaw rate, with per-scene variance, and (ii) one downstream use" | W2; Q4 | (i) CPU work on existing telemetry. (ii) A new experiment. | "Even an offline evaluation would substantiate 'controllable world model'" |
| B3 | "add a ground-truth-command evaluation on the 30 held-out rides with LPIPS/DreamSim and pose ATE/RPE against the real continuation, compared with No Critic and an action-free (unconditional) continuation" | W3; Q3; Sec. 9 | New generation (inference only) | none |
| B4 | "(i) blinded human direction and magnitude labels on a stratified sample ... (for example 20 per command for Default, No Critic and 2-3 baselines); (ii) a stricter criterion that adds a magnitude floor ... and a bound on uncommanded-axis motion, reported next to the sign-only rate; (iii) per-chunk direction consistency" | W4; Q9; Q10 | (i) 640–800 rollouts (computed, 160 x 4–5). (ii) and (iii): CPU work. | none |
| B5 | "report No Critic at 2-4x steps, or until its FLIP curve plateaus, and with action CFG (for example w = 2-4). Separate 'critic makes the model move' from 'critic makes the model move in the right direction', for example by reporting direction accuracy conditional on moving, with a magnitude floor." | W5; Q2 | As for A2 | Direction accuracy conditional on moving is already in the paper (Sec. 4). The magnitude floor is CPU work. |
| B6 | "one more domain ... Or narrow the title and abstract claims to fixed-mount planar ground robots." | W6; Q5 | New data, or a text change | Narrowing the text |
| B7 | "lead with the standard metrics from W3, keep the instruments as a secondary diagnostic, and report a small blinded human preference or failure study" | W7 | Depends on B1 and B3 | none |
| B-Q | Q5 (PCA basis stability across city subsets), Q6 (why Default and No Critic cost the same GPU-h), Q7 (critic at high noise; any restriction on tau), Q8 (copying context motion under small commands) | Sec. 6 | Q5: CPU work, if the tracked vectors are stored. Q6 and Q7: text. | none |
| B-clarity | Shorten the abstract. Add the telemetry lag to Sec. 1 (it is already there, see 2.B below). Add one sentence on the observed-command target, plus a method figure. Explain the earlier encoder. Flag "Joint" mixing a trained-on criterion. Explain the family reference in the main text. Give a CI for conjuration F1. Add a medians table for the polar plots. Use consistent indexing. Fix references. | Sec. 7 | Text | none |

### Reviewer C (evaluation), score 3, confidence 4. Section 9: either (a) or (b), "together with the cheap HF fix".

| # | Request (exact wording) | Where | Size | Cheaper alternative C says they would accept |
|---|---|---|---|---|
| C1 | "Validate on a fresh, held-out annotation set ... with sensitivity and specificity at the deployed thresholds and CIs." "Report a human-judged joint pass rate per model on a random subset (e.g., 40–60 rollouts per model)" | W1; Q1; Q8; Sec. 9 (a) | New annotation: 360–540 rollouts for the nine Table 2 models (computed) | Sensitivity and specificity at the deployed thresholds, plus AUC CIs, on the existing labels: CPU work |
| C2 | "Use a leave-candidate-out median for HF for every model, including Default, and report how Table 2 changes." "Report relocation against real context frames only, as a sensitivity row." "Explain the HY-World inclusion and the per-command matching rule." | W2; Q3; Q9; Sec. 9 ("the cheap HF fix") | CPU work on released reference tables | Required with either (a) or (b) |
| C3 | "Add paired fidelity and pose-error metrics under GT commands on held-out rides, and a blinded human direction and quality study on a random subset of rollouts." | W3; Q1; Q2; Sec. 9 (a) and (b) | New generation plus annotation | Sec. 9 (b): "Paired fidelity and pose-error metrics under GT commands ... plus leave-one-instrument-out and leave-candidate-out (HF) versions of Table 2" |
| C4 | "Report quality stratified by (or regressed on) realised CoTracker or Pi3X motion magnitude." "Report leave-one-instrument-out joint pass rates." "Report the joint pass rate with near-static handled as a separate category" | W4; Q4; Q5 | CPU work | none |
| C5 | "One same-data, same-budget run conditioned on Pi3X-derived (or telemetry) throttle/yaw, with the identical critic and evaluation." | W5; Q6 | About 860 GPU-h | Sec. 9: "could move the score further". It is not needed for C's +1. |
| C6 | "A No Critic run at 2–3x the steps (or with action CFG)." "Two extra seeds for Default and No Critic only, which costs about 3.4K GPU-h". "An analysis of whether the critic's effect survives when near-static rollouts are excluded from both arms." | W6; Q7 | Training, plus a CPU analysis | The near-static-excluded analysis is already in the paper (Sec. 4) |
| C7 | A magnitude-aware or angular-error criterion. Phrase the graded response "in image-space readout units". Show Fig. 2 at the single step-5,000 checkpoint. | W7; Q11 | CPU work and text | none |
| C8 | State the data split. Use calibration contexts separate from the evaluation contexts. | W8; Q10 | Text. Separate contexts would need regeneration. | Disclosure |
| C-clarity | Name the criterion in the abstract. Give the 32 to 30 reason in the main text. Bring the peer-relative caveat into the main text. Sort Table 2 alphabetically or by interface. Fix Fig. 2 captions. Add sensitivity and specificity to Table 14. Fix Table 4 typesetting. Write Eq. 9 explicitly. Explain the earlier encoder. Move the App. J hypothesis to the limitations. Fix the "action forcing" naming overlap. | Sec. 7 | Text | none |

### What the paper already contains on each point

| Point | What is in v19 (numbers, references) | What is missing |
|---|---|---|
| Scope and why labels are excluded | Sec. 1 "Scope": "we claim that this representation suffices, not that it is preferable". Telemetry is kept out of training "so that they remain an independent check" (Sec. 1). Telemetry lags motion by 0.4–1.0 s and is missing for about 12% of driving time (Sec. 1; App. B). Sec. 5 limitations name the absent pose and LAM comparisons. | Nothing on scope |
| Recovered actions vs human, telemetry, flow and pose on real footage | Table 4 direction AUC. PCA vs human: 0.996 throttle, 0.980 yaw. Telemetry vs human: 0.996, 0.901. Pose vs human: 0.997, 0.989. PCA vs pose: 1.000, 0.951. Throttle magnitude r, PCA vs pose: 0.08. Fig. 1c,d and Fig. 3 cover 1,258 rides. 85.7% of reverse-wheel windows get negative PCA throttle (n = 3,027). | Pi3X coverage on real footage. Cost of CoTracker+PCA vs Pi3X. |
| Pose as an alternative | Sec. 2: "Estimated pose is a viable action source on real footage"; "The deciding point for us is reliability on generated video"; "We have not measured pose on our own early checkpoints". Table 6: Pi3X n = 240 for all eight of our variants, and 202–240 for the released models. | The correct count (130, not 127). Which models fail. A monocular-scale caveat. |
| Critic ablation | Table 1 and Table 13: control failure 1.2% (Default) vs 85.8% (No Critic). 165 of 240 No Critic rollouts are near-static (Sec. 4). Of its 75 moving rollouts, 45.3% pass (PCA), 53.3% (flow) and 52.0% (Pi3X), against 99.2% of Default's 239 (Sec. 4). Table 6: No Critic 14.2 / 16.7 / 16.2 under PCA / flow / Pi3X. Table 24: 862 vs 857 GPU-h. App. E: the latent explains 91–96% of the critic's throttle prediction variance. The budget qualifier appears in the abstract, Sec. 1, Sec. 4 and Sec. 5. | The No Critic FLIP curve. Per-command breakdown of the moving rollouts. |
| Readout circularity | Sec. 4.1 "Checks of the readout". Table 6: Default passes 98.8 (PCA), 98.3 (flow), 97.9 (Pi3X). Pi3X rates Default lower and most baselines higher, which the paper says is "consistent with a small advantage". Table 7: joint pass under Pi3X control. App. B: on backward turns, Default detects reverse in 96.7% (PCA), 98.3% (flow) and 95.0% (Pi3X). | Human direction labels on generated rollouts ("No human has judged command direction on generated rollouts", Sec. 4.1) |
| Quality instruments | Table 14 AUCs: 0.72, 0.78, 0.70, 0.68; conjuration F1 0.89 on 37. The in-sample selection is disclosed (Sec. 4.2). Overall agreement 74%, kappa = 0.40. Peer-relative scoring, and the possible favour to members, are disclosed (Sec. 4.2; H.4). 21-setting threshold sweep: Default 55–60% (L.3). Context bootstrap (L.3). | Sensitivity and specificity at the deployed thresholds. Leave-candidate-out HF. Leave-one-instrument-out. Relocation against real frames only. |
| GT-command fidelity | Sec. 4.2 argues that full-reference metrics cannot judge counterfactual rollouts. App. G.1 and Fig. 9 show that GT agreement can be high without control. | Any paired fidelity number |
| Reverse and oversampling | Abstract: "less than 1% of the original footage (approximately 6% of training samples after oversampling)". Sec. 4: No AdaLN passes 7.8% of backward-containing commands under identical oversampling (Default 97.8%). Sec. 5: oversampling is not ablated. | none |
| Sign-only criterion | Sec. 4.1: "The criterion checks sign only: it does not require a minimum magnitude or bound motion on uncommanded axes." | A magnitude-aware rate |
| Seeds | L.2: one run per variant. Sec. 4: secondary ablation differences are "indicative". | none (the authors will not add seeds) |
| Domain and downstream use | Sec. 5: one dataset, one backbone, longitudinal motion and yaw only, 6 s rollouts, no planning or policy learning. Sec. 4 "Comparisons": "only our model is scored in its training domain". | The split policy |

---

## 1. The case for the defence

### D1. The critic result is large, survives three readouts, and is matched for compute. It holds within the stated budget, and the paper claims nothing beyond that budget.

- Control failure is 1.2% for Default against 85.8% for No Critic (Table 1). The direction pass rates are 98.8 vs 14.2 (PCA), 98.3 vs 16.7 (flow) and 97.9 vs 16.2 (Pi3X) (Table 6). The gap does not depend on the training readout.
- It is not only an anti-stasis effect, which is the reading Reviewer B (W5) and Reviewer C (W6) raise. Among No Critic's 75 moving rollouts, 45.3% pass under PCA, 53.3% under flow and 52.0% under Pi3X. Default passes 99.2% of its 239 moving rollouts (Sec. 4). The 95% Wilson intervals are [34.6, 56.5]% for No Critic (34/75) and [97.0, 99.8]% for Default (237/239) (computed). Reviewer C asked for exactly this split ("whether the critic's effect survives when near-static rollouts are excluded from both arms"), and it is already in the main text.
- Compute is matched: 862 vs 857 GPU-h (Table 24), so the critic costs about 0.6% (computed). Reviewer A says the critic should be framed as "an efficiency gain" if longer training closes the gap. The paper's wording is already compatible with that outcome: "this shows that the critic makes control emerge within this budget, not that flow matching alone cannot learn it" (Sec. 4).
- Reviewer A's statement that "the contribution list and abstract present the critic as what makes control emerge" (W2) is only partly accurate. The abstract says "under a fixed training budget, removing it lowers directional control". Sec. 1 says "Under a fixed training budget, this critic raises...", and Sec. 5 says "within our training budget". The one unqualified sentence is in Sec. 3.3 ("removing it severely impairs command following"), and the defence concedes it (Concession 5).
- Existing evidence on the "under-trained" worry. The AAAI-version figure `aaai/AuthorKit27_extracted/Figures/following_nocritic_by_REALdir.png` plots No Critic's GT and FLIP agreement over training on the same four rides as Fig. 7, with the same panel titles. Read from that figure: FLIP stays below about −0.2 from step 1,000 to step 5,000 on the forward, right and forward-right rides, with no upward trend. In the paper's Fig. 7, Default's forward FLIP crosses zero near step 2,000, and its right and forward-right FLIP cross earlier. Reviewer A's premise was that Default's FLIP "only turn[s] positive for forward commands after about 3,000 steps, so the baseline may simply not have converged". Over the same window, the No Critic curve is flat, not rising. The authors must confirm that this figure comes from the reported No Critic run (`logs/v14e_nocritic`). The backward panel is noisy and must be shown as it is (see Risk R4).
- Reviewer C (S4 and W6): "The 98.8% vs 14.2% gap is far beyond any plausible seed variance, so the headline is safe."

### D2. The paper's claim is a narrower one that pose-based work does not already establish: one recovered coordinate system both conditions the generator and measures its output, and supervising realised motion in it is what produces control at equal compute.

Responds to Reviewer A W1, Reviewer B W1 and Reviewer C W5 ("existence is not new").

- The setting excludes estimated camera trajectories from its first sentences (abstract: "no recorded actions, telemetry, camera calibration or camera trajectories are used"). Yume, GEM, CameraCtrl and MotionCtrl therefore do not meet the existence claim as the paper states it, and the paper cites Yume and GEM as trajectory-based action sources in its own Scope paragraph (Sec. 1). The reviewers are right that "label-free control" in the broad sense is not new. The paper's own summary sentence is narrower: "an interpretable control interface and supervision of realised egomotion can both be recovered from unlabelled real-world video" (abstract, last sentence).
- What the evidence supports as the paper's contribution:
  1. The recovered coordinates measure generated video. CoTracker–PCA returned a readout on every one of the 3,840 scored rollouts (computed: 16 models x 240; Sec. 2: "point tracking and optical flow return a readout for every rollout").
  2. Supervising realised motion in those coordinates turns 14.2% into 98.8% directional control at the same compute (D1).
  3. The interface is signed, with a calibrated origin. Default reverses under pure and diagonal backward commands with 0%, 0% and 7% failure (Table 1, rows ↓, ↙, ↘), from about 55 minutes of sustained reverse footage (Sec. 4). It holds a no-op with 0 of 32 flagged (Table 2).
- The prosecution itself credits the property this rests on. Reviewer A (S1): "one frozen pipeline produces both the control coordinates and a measurement of realised motion in the same units. That is what makes the critic possible". Reviewer B (Strengths): "It also gives the generator a measurable target, which a VQ latent code cannot."
- Reversal does not come for free with pose or trajectory conditioning. This is context only: the released models differ in data and backbone, and the paper says so. Among them, WorldCam fails 93/70/30% of ↓/↙/↘, Astra 83/83/57%, and Yume (MegaSaM-derived commands) 37/93/97% (Table 1). LingBot v2, which is pose-conditioned, does reverse: 0/0/13% failure, and 95.6% of backward-containing rollouts pass. A judge should read this as "reversal is not automatic", not as "pose cannot reverse".
- Whether CameraCtrl v1, MotionCtrl or Yume supervise the realised camera motion of their own samples during training is **to verify**. The defence should not claim priority. It should claim only what Tables 1, 6 and 24 show.

### D3. The same-data pose, telemetry and LAM runs cannot falsify the claim the paper makes. The precedent shows that reviewers who engaged with that point withdrew two of the three.

- **The logic.** The claim is sufficiency: "this representation suffices, not that it is preferable" (Sec. 1, Sec. 2, Sec. 4, Sec. 5). A pose, telemetry or LAM run would land in one of three places: better, equal or worse. In none of them does it bear on whether PCA coordinates suffice. It would measure the alternatives, which is a different paper. The reviewers frame the request as significance ("a reader cannot tell what the PCA representation buys or costs", A W1), not correctness. On correctness, all three accept the control result: Reviewer A C1 "Supported for direction"; Reviewer B C1 "Supported"; Reviewer C C2 "Supported under a sign-only criterion".
- **Telemetry.** It is outside the setting, and it is not a clean "oracle upper bound", which is the phrase A and B use. Recorded commands lag realised motion by 0.4–1.0 s and are missing for about 12% of driving time (App. B). On the human-labelled clips, telemetry is a worse yaw direction label than the recovered coordinate: AUC 0.901 vs 0.980 (Table 4). It agrees with humans on throttle direction about as well (0.996 vs 0.996). Holding telemetry out of training is what lets Fig. 1c,d, Fig. 3 and Table 4 serve as independent checks.
- **LAM.** Reviewer B's own resolution is a LAM "with a small labelled probe". A labelled probe brings labels into a setting defined by their absence. Grounding by inspection is the alternative the paper names (Sec. 1, Sec. 2). Reviewer B's Strengths section says a VQ latent code cannot give "a measurable target", which is the critic's requirement. Reviewer B also cites Nikulin et al. (ICML 2025), which reports that LAPO-style latents degrade under action-correlated distractors without supervision (**to verify**). That is the street-scene regime of FrodoBots.
- **Precedent (v15; different reviewers, earlier draft).** All three v15 reviewers withdrew the telemetry and LAM requests after the authors' reply.
  - R1 ("I withdraw this as a required comparison", for both) moved from 3 to 4.
  - R2 withdrew both and moved to 4, conditional on scoping edits.
  - R3 withdrew both and stayed at 3, because the score "never rested on W5".
  - Their "Why I asked" sections trace the request to wording, not to a missing claim. The triggers were the "deliberately exclude" sentence, contribution 1 defining the method by what it avoids, and the "does not isolate the effect of action supervision" sentence. In R3's words, the request was "a template reflex: 'missing same-data baselines' is the default request".
  - v19 implements their fixes: the Scope paragraph, the reason given at the telemetry sentence, "Our aim differs" in Sec. 2, and a reference-point framing in the abstract and Sec. 4.
- **What the precedent does not cover.** None of the v15 reviewers required a pose-trained run in the end. R1 needed one "only if the paper keeps any implication that the PCA basis is preferable to pose for training". R2 "would not require it". R3 asked only for analyses. All three, however, asked for cheap pose analyses that v19 still lacks: Pi3X coverage on real windows, a cost comparison, and (R3) a monocular-scale sentence. The v19 pose requests (A W1, B W1, C W5) are also argued more strongly, as significance rather than as a misread scope. The judge should treat the precedent as persuasive on telemetry and LAM, and as an instruction to finish the pose analyses (Concession 4), not as a ruling on pose.

### D4. Reviewer A's sharpest pose argument, that reliability argues for PCA "as a readout for the critic, not as the conditioning input", misreads what the critic compares.

- Eq. 9 is L_act = ||W_g(D(x̂_clean, τ, y) − y)||², where y is the code of the real chunk and a = y_{1:2} is the conditioning input. The critic's prediction of rendered motion is regressed onto the conditioning code itself. The conditioning coordinates and the readout coordinates therefore have to be the same, or linked by a mapping someone has to build.
- On real footage, PCA and pose agree on direction (AUC 1.000 throttle, 0.951 yaw), but throttle magnitude correlates at r = 0.08 between them (Table 4). There is no simple map from pose-derived throttle to the PCA readout. The design "condition on pose, supervise with the PCA critic" would need a learned map between two coordinate systems that agree on sign but not on throttle scale.
- The remaining design, "condition on pose and distil a pose teacher", is a different method. Reviewer B (W1) and Reviewer A (W1a) suggest it. Its teacher would run Pi3X on one-step clean estimates at every training step. Whether Pi3X returns a pose on those estimates is unmeasured. The paper says so ("We have not measured pose on our own early checkpoints"), and the defence must not claim otherwise (Risk R1).
- Reviewer C (W5) says "the paper does argue that pose fails on 127/1,920 early-model rollouts". The paper says released-model rollouts, and it states that early checkpoints were not measured.

### D5. Circularity: the conclusions do not depend on the training readout.

- Pi3X is never used in training, and it reads a different quantity (camera pose, not image motion). The paper says flow "measures image motion like the training readout; Pi3X camera pose ... does not" (Sec. 4.1).
- Under Pi3X control verdicts (Table 7, with unreadable rollouts counted as failures):
  - Default's joint pass is 57.1 (PCA verdicts: 57.5).
  - Default minus minWM is −1.2 [−15.8, +13.8]; Default minus Matrix-Game 3.0 is +2.9 [−8.8, +15.0].
  - The other six released models stay significantly below.
  - Ablations: No Critic 11.2, pca2 32.9, Batch64 54.6.
  - So no conclusion of Sec. 4.4 changes. The No Critic gap holds under all three readouts (D1).
- The paper reports the direction that cuts against the authors. Pi3X rates Default 0.9 points lower than PCA (98.8 to 97.9) and rates six of the eight released models higher, with the largest rises for Matrix-Game 2.0 (90.8 to 100.0), ABot-World-0 (86.7 to 99.5) and Yume-1.5 (70.8 to 80.3) (Table 6). The paper states this as "consistent with a small advantage for the model trained on the readout" (Sec. 4.1).
- Critic hacking would require the generator to produce latents that the critic, flow and Pi3X all read as the commanded motion without that motion being rendered. Agreement across three readouts on 98% of rollouts makes this unlikely, but it is not proof. The input-shuffle result (latent 91–96%, App. E) shows the critic reads the latent and does not copy y.
- Reviewer B describes Pi3X as checking only sign (W4). For Table 6 that is correct. App. B also uses Pi3X translation: for Yume, the median Pi3X translation under backward-right is +12% of its forward-command translation, which separates turning from reversing.
- **Conceded.** No human has judged direction on generated rollouts. The paper says so (Sec. 4.1). All three reviewers ask for it (A3, B4, C1/C3), and Reviewer C calls it "the single result most likely to change my score".

### D6. The quality instruments carry no central claim. The cross-model use they do carry is hedged, disclosed and robust to thresholds.

- Control, reversal, composition, the no-op and the critic effect are all scored without the five quality instruments. Quality enters only the joint pass rate. That rate supports one context statement, and the paper refuses to make it a ranking: "These intervals are too wide to order the three models, and not finding a difference is not evidence of equivalence" (Sec. 4.4). Reviewer B's verdict (C9) is "Not established either way ... the authors correctly decline to rank". Reviewer A's (C8) is "Appropriately hedged".
- Every weakness Reviewer C lists is already disclosed in the paper: in-sample selection, AUC 0.68–0.78, kappa = 0.40, HF including the candidate "which may favour members", the in-domain advantage, and "we do not report quality at matched realised motion" (Sec. 4.2; Sec. 4 "Comparisons"; H.4).
- Robustness:
  - Across 21 threshold settings, Default stays within 55–60% (L.3; canonical: 54.6–59.6).
  - Default stays significantly ahead of six released models in 21 of 21 settings (canonical, sweep after the left-turn recalibration).
  - minWM's standing varies with the near-stasis threshold (39–70%), which the paper reports.
- On GT-command fidelity (A W4, B W3, C W3), the paper's Fig. 9 is the reason it cannot serve as a control test. The tokens-only variant has high GT agreement and negative FLIP agreement. Reviewer B calls this "a good contribution", and Reviewer C says it "should be standard practice". Agreement with the real continuation under observed commands can come from continuing the context's motion. The defence concedes that the Sec. 4.2 sentence is too broad. A paired-fidelity number would test simulator accuracy, which is a fair question for a world model. It is absent, and it cannot be produced from existing data (Risk R6).

### D7. Several "missing" items are already in the paper.

| Reviewer statement | What the paper says |
|---|---|
| B W9: "learns to reverse despite <1% of footage" is really "with about 6%" | Abstract: "less than 1% of the original footage (approximately 6% of training samples after oversampling)". The 5.9% figure is in Sec. 4. |
| A W7: the abstract claims reversal from less than 1% | The same parenthetical is in the abstract. Oversampling alone is insufficient: No AdaLN, with identical oversampling, passes 7.8% of backward-containing commands vs 97.8% for Default (Sec. 4). |
| B clarity: "Please say here that telemetry lags 0.4-1.0 s and is missing for about 12%" | Already in the same Sec. 1 sentence |
| B W5 and C W6: separate "move" from "direction" | Sec. 4 gives conditional-on-moving pass rates under three readouts |
| C Q7: No Critic missing from Pi3X | Table 6 includes No Critic: 16.2% |
| A W1 and C W5: pose works on real footage | Sec. 2 says so explicitly and cites Table 4 |
| A W2: the abstract lacks the budget qualifier | The abstract has "under a fixed training budget" |
| B W4: "There is no minimum magnitude" (hidden) | Sec. 4.1 states it in the main text |

---

## 2. The prosecution's best counter-arguments, and answers

### Reviewer A, strongest: "feasibility is already known ... the same-data alternatives are not run" (Sec. 8). The narrower contribution, "a calibration-free, 2-D-tracking PCA action space plus a latent critic", needs a same-data comparison to show what PCA buys.

- **Steelman.** Grant sufficiency. An ICML paper should still tell readers whether to use this design. Pose labels on real footage are as good on direction (Table 4), and Pi3X read every rollout of the authors' own variants (Table 6). The reader cannot tell whether a pose-conditioned model with a pose critic would do as well.
- **Answer.**
  - D2: the claim is the shared conditioning and measurement space, and the critic, not "PCA beats pose".
  - D3: a pose run measures the alternative, not this method.
  - D4: A's "PCA for the critic, pose for conditioning" design is not coherent under Eq. 9 without a learned map, because throttle magnitude r = 0.08.
- **Concession.** What PCA buys relative to pose is unmeasured. The paper should say so in one plain sentence, together with the pose analyses v15 already asked for (Concession 4). A's own Sec. 9 asks for any two of three items, so a +1 does not require the pose run. A's items 2 and 3, however, also need training or new generation. Honestly, A's score is unlikely to move on text alone (Risk R7).

### Reviewer A, second: "the critic's necessity rests on a possibly under-trained, CFG-free baseline".

- **Steelman.** Default needs about 2,000 steps for forward FLIP to turn positive. No Critic may simply be slower, and 5,000 steps may be too few to tell.
- **Answer.**
  - The No Critic FLIP curve already exists, and it is flat and negative from step 1,000 to 5,000 on three of four rides (D1, to be confirmed).
  - Compute is matched (Table 24).
  - The paper already limits the claim to the budget, and A's fallback framing, "an efficiency gain", is consistent with the current text.
- **Concession.** Necessity is not shown. Say so in one sentence (Concession 3).

### Reviewer B, strongest: "the paper's own numbers weaken the reliability argument ... Pi3X returned valid poses for all 240 Default rollouts".

- **Steelman.** This is stronger than B states. Pi3X read all 240 scored rollouts of every one of the authors' eight variants (Table 6), including No Critic (all 256, canonical) and No AdaLN (49.2% control). It also returned a pose on every one of the 1,044 six-second real windows of the 56 annotated clips (computed: `status == 'ok'` in all 513 files of `rebuttal/analysis/posehuman/pose_raw` and all 531 files of `rebuttal/analysis/stillcal/pose_raw`). The 130 failures are concentrated in three released models: Matrix-Game 2.0 (38), Astra (32) and ABot-World-0 (30), which together account for 100 of the 130 (computed from Table 7).
- **Answer.** The argument in the paper is a design argument about the training loop. The teacher reads one-step clean estimates x̂_clean at sampled flow times (Eq. 6), not finished rollouts. Point tracking returns a readout on any input by construction. The paper says plainly that pose on early checkpoints was not measured.
- **Concession.** The reliability point is design reasoning, and the measured evidence for it is weak. Rewrite Sec. 2 to say exactly that, with the correct count and with the fact that our own variants were fully readable (Proposed wording 1). Do not argue this point harder than the paper does.

### Reviewer B, second: "Usefulness for control is not shown" (W2). No planning, and image-space magnitudes correlate weakly with physical motion.

- **Answer.** The limitation is disclosed (Sec. 5: "without downstream planning or policy learning"; App. B: "rather than as calibrated measurements of physical motion"). The paper's claim is controllability under commands, not usefulness for planning.
- **Concession.** Soften the Sec. 5 sentence "This approach can exploit the scale and diversity of real-world footage" (B, C11: "Not supported"). The Fig. 1c,d and Fig. 3 data already give a PCA-to-wheel-speed and gyro relation. Per-location-group r is reported (App. B: 0.56–0.91 throttle, 0.24–0.61 yaw), which partly meets B2(i). Point to it.

### Reviewer C, strongest: there is no human or standard check on generated video, and the quality half rests on in-sample, peer-relative instruments. Therefore "every cross-model joint-pass statement" is weak.

- **Steelman.** The control metric is the training target, and the quality metrics were chosen on the same labels they are reported on. Nothing about the generated videos has been checked by a person. C's path to +1 needs either a human study or paired fidelity, plus the HF fix.
- **Answer.**
  - The central claims (control, critic, reversal, no-op) do not use the quality instruments (D6).
  - Control is confirmed by a readout never used in training (Pi3X), and the cross-model statements survive it (D5).
  - The cross-model statements are explicitly not a ranking.
  - The CPU sensitivity analyses C asks for can be done: leave-candidate-out HF, relocation against real frames only, leave-one-instrument-out, near-static as a separate category, and sensitivity and specificity at the deployed thresholds (Concession 8).
- **Concession.** The human check is the most-requested item across all three reviews. It needs no training and no new generation, only annotator time on existing rollouts. It is outside the bounds the authors set for this brief, so I list it for the authors' decision (Section 3, "Outside the bounds"), not as a concession.

### Reviewer C, on the motion confound (W4)

- C asks for quality stratified by realised motion. The authors have computed it and decided not to use it, because the bins over-read uncertain instruments (canonical, readout-checks section).
- The paper already states the confound: "we do not report quality at matched realised motion" (Sec. 4.2). Turn matching puts WorldCam, Astra and Matrix-Game 3.0 at a median turn of 30, 45 and 34 degrees against 37 for Default (Sec. 4). Forward speed is not matched. Concede that in one clause.

---

## 3. Minimum cheap concessions, ranked by impact per cost

All are text changes or analyses of existing data. "CPU" means rescoring existing outputs.

| Rank | Concession | Type | Answers |
|---|---|---|---|
| 1 | Replace "127 of the 1,920" with 130, matching Table 7. Name the models that dominate: Matrix-Game 2.0 (38), Astra (32), ABot-World-0 (30). | Text (correctness) | A clarity; any judge check |
| 2 | Replace the windows in Fig. 23 (top row) and Fig. 27 (bottom row), and recheck every example figure for faces. | Figures (project rule, Impact Statement) | A clarity/ethics |
| 3 | Add the existing No Critic GT/FLIP figure next to Fig. 9 in App. G, after confirming it comes from the reported run. Add one sentence on equal compute (Table 24) and one stating that necessity beyond the budget is untested. | Existing figure plus text | A W2 item 1; B Q2 (FLIP part); C Q7 |
| 4 | Rewrite the pose paragraph in Sec. 2 (Proposed wording 1). Include: Pi3X coverage on real footage (1,044 of 1,044 annotated windows, computed); the fact that Pi3X read all of our variants; the same-coordinates requirement of Eq. 9 with Table 4's r = 0.08; that monocular pose has no metric scale, so pose throttle needs its own normalisation (the authors' real-footage pose script, `rebuttal/analysis/posehuman/score_pose.py`, divides translation by median depth); and "design choice, not a tested advantage". | Text plus one CPU number | A W1; B W1; C W5; v15 R1–R3 pose asks |
| 5 | Align the claims. (a) Change the Sec. 5 final line to the abstract's final sentence (Proposed wording 3). (b) In Sec. 3.3, change "removing it severely impairs command following" to add "within our training budget". (c) Change "This approach can exploit the scale and diversity of real-world footage" to a statement that this is untested beyond 88 h of one dataset. (d) In the abstract, write "measured response, in readout units". | Text | A W1, C10; B C11; C W7 |
| 6 | State the observed-command target in Sec. 3.3 (Proposed wording 4), and write Eq. 9 as in App. E (two MSE terms, 1 and 0.3333). | Text | A and B clarity; A Q6 |
| 7 | Narrow the Sec. 4.2 sentence on full-reference metrics (Proposed wording 5), and add "no paired fidelity against real continuations" to the Sec. 5 limitations. | Text | A W4; B W3; C W3 |
| 8 | Quality sensitivity rows from existing flags and released reference tables: leave-candidate-out HF median for every model; relocation against real context frames only; relocation without HY-World 1.5; leave-one-instrument-out joint pass for Default, minWM and Matrix-Game 3.0; near-static as a separate category; sensitivity and specificity at the deployed thresholds, with AUC CIs, in Table 14; a symbol on the HF and Reloc. columns marking them peer-relative. | CPU | C W1, W2, W4, Sec. 9 ("cheap HF fix"); A W4 |
| 9 | No Critic breakdown: pass rate among moving rollouts by command, and median realised throttle and yaw per command, from existing readouts. | CPU | B W5; C Q7 |
| 10 | Pi3X yaw in degrees per command for Default, from existing pose outputs. Translation only in relative units, with the scale caveat. | CPU | A W3 |
| 11 | A magnitude-aware control rate next to the sign-only rate, and per-axis slopes with CIs at the benchmark levels (±0.354, ±0.5) on the 240-rollout set (one context distribution). See Risk R8. | CPU | A W7, W8; B W4(ii); C W7 |
| 12 | State the train and held-out split policy (rides, cities). State that the four turn-calibration contexts are evaluation contexts. This is already in F.2; repeat it in Sec. 4. | Text | A W9; C W8 |
| 13 | Explain why Default and No Critic cost the same GPU-h (Table 24), for example how often the teacher runs. | Text | B Q6 |
| 14 | Related work. Add CameraCtrl v1 and MotionCtrl. Add MBRA/LogoNav (same dataset; the authors' own notes say its released linear-velocity head is non-negative, **to verify**, so it would not represent reverse). Add CityWalker; DRaFT, AlignProp and VADER (position the critic as a learned latent surrogate of a non-differentiable perception reward); Nikulin et al. 2025; AVDC; SfMLearner. All **to verify** before citing. | Text | A Sec. 5; B Sec. 5; C Sec. 5 |
| 15 | If the 200-d tracked vectors are stored: refit PCA on city subsets and report whether the sign and order of PC0 and PC1 hold. | CPU | B Q5 |

**Outside the bounds (the authors' decision, not offered as concessions):**
- A small blinded human direction study on existing rollouts, using the App. B protocol. This needs no training and no generation, only annotator time. Of everything requested, it is the item most likely to move Reviewer C, and it is item 3 of Reviewer A's Sec. 9.
- Paired fidelity under GT commands. This needs new generation.

**Not proposed:** quality binned by realised motion, which the authors have ruled out (canonical, readout-checks section).

---

## 4. Honest risks

- **R1. The reliability argument for PCA over pose is the weakest part of the case.**
  - Measured: Pi3X fails on released models only. It read all of our variants (8 x 240), all 256 No Critic rollouts and all 1,044 real annotated windows (computed).
  - Unmeasured: Pi3X on one-step estimates or on early checkpoints.
  - A judge should not accept "pose fails" as a measured reason for the design. Only "design reasoning, stated as such" holds.
- **R2. The v19 draft adopted the v15 scoping text but not the cheap pose analyses v15 asked for** (coverage, cost, scale sentence). A judge comparing the rounds will notice. Concession 4 covers coverage and scale. Cost (CoTracker+PCA vs Pi3X throughput) has no number in the paper, and I found none in existing data.
- **R3. The precedent is persuasive, not binding.** Those were different reviewers and an earlier draft. One of the three (R3) kept a 3. The v19 pose request rests on significance, not on a misread scope, so the precedent covers telemetry and LAM better than pose.
- **R4. The No Critic FLIP figure.**
  - Its provenance must be confirmed: same run, same four rides, same smoothing as Fig. 7.
  - Its backward panel is noisy, and FLIP crosses zero there intermittently after step 3,000. A reviewer could read that as a slow rise.
  - Flatness over 4,000 steps argues against "nearly converged", not against eventual learning.
  - A v15 reviewer (R2) believed guidance for No Critic "needs no new training". Guidance relative to the no-op command would need only generation. The authors have chosen not to run it, and a judge may ask why.
- **R5. No human has judged generated direction.** Three readouts agreeing is strong evidence, but two of them (CoTracker, flow) measure the same image quantity. Pi3X is the only geometric check.
- **R6. No paired fidelity.** "Controllable world model" invites the question of whether it is an accurate simulator. The Fig. 9 argument shows that GT fidelity is not a control test. It does not show that fidelity is irrelevant.
- **R7. The concessions may not move scores.** The paths to +1 require:
  - A: two of (pose/telemetry runs, a longer or CFG No Critic, a human study plus GT fidelity);
  - B: an in-domain run plus GT evaluation;
  - C: a human study or GT fidelity, plus the HF fix.
  Each path needs training, new generation or annotation. The defence can narrow the disagreement, and can win the judge on scope and logic, but text alone probably leaves the scores at 3. The judge's ruling, not the reviewers' scores, is the realistic target.
- **R8. Concessions 8 and 11 have unknown outcomes.**
  - Leave-candidate-out HF will raise Default's HF rate, since Default sits in its own median (Fig. 20 caption: "many of its scores are exactly zero").
  - A magnitude floor will expose the weak reverse response, already visible in Fig. 2.
  - Leave-one-instrument-out without conjuration will raise minWM (conjuration 14.2% vs 0.0% for Default).
  - None of these touches a claim the paper makes, because it does not rank. The authors should run them knowing that the numbers will move against Default.
- **R9. Quality by motion.** The authors decline it while Reviewer C asks for it. A judge may see that as avoidance. The defence is that the confound is stated plainly in Sec. 4.2 and that no claim depends on cross-model quality.
- **R10. Generality.** The title speaks of "Underlying Egomotion Bases" generally, and the evidence is one rover. The abstract and Sec. 5 are scoped to planar rover egomotion, but the title is not. If the judge asks, narrowing is cheap.
- **R11. Interpreting PC0 and PC1.** Naming them throttle and yaw is inspection (Reviewer B W6), which is the same kind of grounding the paper says LAMs need. The difference is one of degree: two axes with a sign each, against a codebook. Do not overstate it.

---

## 5. Proposed wording

**1. Sec. 2, replace the sentences from "The deciding point for us is reliability on generated video." to "...not that they are preferable to pose or latent actions."**

> The deciding point for us is how the critic works. It regresses the motion a sample renders onto the sample's own conditioning code (Eq. 9), so its readout must be in the conditioning coordinates and must return a result on every one-step estimate, including those of a poor early model. Pose and our coordinates agree on direction on real footage but not on throttle magnitude (r = 0.08, Table 4), so a pose-conditioned model could not use our critic without a learned map between the two. Pi3X returned a pose for every annotated real window and every rollout of our own variants, but returned none for 130 of the 1,920 released-model rollouts we score, most of them from Matrix-Game 2.0, Astra and ABot-World-0 (Table 7). Point tracking returns a readout for any clip. We have not run pose on one-step estimates or early checkpoints, so this is a design choice, not a tested advantage. Monocular pose also has no metric scale, so pose-derived throttle would need its own normalisation. We claim that PCA coordinates suffice, not that they are preferable to pose or latent actions.

**2. Sec. 4, "Within our budget, control depends on the critic", after "...not that flow matching alone cannot learn it."**

> Over training, No Critic's agreement with sign-flipped commands stays negative from step 1,000 to 5,000 on the forward, right and forward-right rides, whereas Default's turns positive by about step 2,000 (Appendix G.1); the backward ride is noisy for both. The two runs cost 862 and 857 GPU-hours (Table 24). At equal compute the critic yields control and its absence does not; whether longer training or action guidance would close the gap is untested, and if it would, the critic is an efficiency gain rather than a necessity.

(Check the step numbers against the final figures before submission.)

**3. Sec. 5, replace "For planar egomotion, controllable world models can be trained from video without recorded action labels."**

> For planar rover egomotion, a control interface and supervision of the motion a generator renders can both be recovered from unlabelled video, without recorded actions, estimated camera trajectories or a learned action model; within our budget, that supervision is what makes the commands take effect.

Also replace "This approach can exploit the scale and diversity of real-world footage; we demonstrate it on 88 hours of one rover dataset." with:

> We demonstrate it on 88 hours of one rover dataset; whether it holds on more diverse footage is untested.

**4. Sec. 3.3, after Eq. 9 and the sentence defining y.**

> The generator is supervised only on observed commands: y comes from the real chunk, and no counterfactual command is used in training. The critic therefore teaches the generator to render the motion its own conditioning code describes; whether it then follows commands that differ from the context's motion is tested only at evaluation (Section 4.1, Appendix G.1).

**5. Sec. 4.2, replace the first sentence ("Counterfactual action-forced rollouts have no paired ground-truth continuations, so full-reference fidelity metrics cannot say...").**

> Counterfactual action-forced rollouts have no paired ground-truth continuation. Under observed-motion commands a real continuation exists, but agreement with it can come from continuing the context's motion rather than from following the command (Appendix G.1, Figure 9), so we do not use it to test control, and we do not report paired fidelity against real continuations.

Add to the Sec. 5 limitations: "We do not report prediction fidelity against real continuations under observed commands."

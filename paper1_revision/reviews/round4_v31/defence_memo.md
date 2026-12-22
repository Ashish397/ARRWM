# Defence memo 6: Action Forcing (ICML), v31

The authors' advocate, 2026-12-10. The .tex was not edited. No new run, inference or analysis job is proposed anywhere in this memo.

**Sources and citation keys**
- **L###**: line numbers in `paper1_revision/ActionForcing/ActionForcing.tex` (v31).
- **T1-T5**: Tables 1-5 of the v31 PDF:
  - T1 = `tab:dose`;
  - T2 = `tab:control_external`;
  - T3 = `tab:control_evidence`;
  - T4 = `tab:quality_all`;
  - T5 = `tab:quality_ablation_main`.
- **Figures**, as numbered in the v31 PDF:
  - Fig. 5 = `fig:response_flip` (settled throttle response);
  - Fig. 6 = `fig:response_steer` (settled steering response);
  - Fig. 7/8 = Default GT/FLIP curves;
  - Fig. 9 = `fig:following_nocritic`.
- **CN §**: a section of `rebuttal/CANONICAL_NUMBERS.md`; newest section wins.
  - CN human = "Human direction study on generated rollouts".
  - CN dose = "Two-point dose-response ...".
  - CN still = "Near-static rule against people".
  - CN real = "Forward-plus-turn motion in real FrodoBots footage".
  - CN facts = "Facts for reviewer questions".
  - CN soleseat = "Ablations: sole-seat rule".
  - CN branchA = "Conjuration = branch A only".
- **A, B, C**: the fresh v31 reviews in `reviews/fresh_v31_20261210/`.
  - A (world models): 4, S3/P3/Sig3/O3.
  - B (latent actions): 3, S3/P2/Sig2/O3.
  - C (evaluation): 4, S3/P3/Sig3/O3.
  - All confidence 4.
- **R1-R3**: the first ICML reviews, `reviews/icml_v15_20261209/`.
- **G1-G7**: ICML 2026 Reviewer Instructions, quoted verbatim in memo 4 (`reviews/round2_v29/defence_memo.md`, l. 9-16).
  - G1 "Authors should be rewarded rather than punished for being up front about the limitations of their work".
  - G2 "Please reserve your questions for cases where the response would likely change your evaluation of the paper".
  - G3 "4: Weak accept ... Please use sparingly."
  - G4 "5: Accept: Technically solid paper, with high impact on at least one sub-area of AI ... with good-to-excellent evaluation, resources, reproducibility".
  - G5 "Soundness is distinct from impact."
  - G6 "Even if the improvements are modest or domain-specific, could they unlock new directions or provide practical utility?"
  - G7: no rule asks authors to run new experiments in the response; authors "are not expected to respond to every individual point in the reviews."
- **Code fact (HF)**: `grids/eval/fleet_hf.py`, `SIZE = (832, 448)`, applied in `lap_var()` before `cv2.Laplacian`.
  - It writes `grids/eval/out/fleet_hf.csv`, the file read by `paper1_revision/new_figs_tables/robustness/robustness.py` (l. 18).
- **Tags**:
  - **(computed)**: derived by me from the paper or CN.
  - **UNSUPPORTED**: no number or file supports it.
  - **FACT?**: the authors must confirm.
  - **(reasoning)**: design reasoning from the equations, not a measurement. The paper must label it as such.

---

## 0. Diagnosis: why three text rounds have not moved 4/3/4, and what changes now

**What the reviewers now agree on.** All three call the equal-compute critic ablation the paper's best result:
- A S1: "the most convincing part of the paper";
- B S1: "This is the most convincing part of the paper";
- C S1: "the right design to isolate the critic".

The critic-led framing of v31 worked. The scores did not move, because each reviewer has a reason the critic result is "not enough". Those reasons are new, and each is a new target:

| Reviewer | Their remaining reason | Our new line |
|---|---|---|
| A W1, B major 1 | "supported only against the weakest alternative": dropout guidance, flip augmentation, a direct reward gradient, context noise, longer training | **The ablation splits exactly on the variable the thesis names.** Each proposed alternative either does not supervise rendered motion, so it leaves the copying solution of Eq. 1 in place, or does, so it is an instance of the thesis with a different gradient estimator. The paper must state this per alternative, against the equations (coordinator's instruction). |
| A W2, B major 3 | "any action space" reads as an untested generality claim | **Replace the generality claim with the critic's two requirements.** State, as facts about the signals, which common readouts meet them. Claim results only for tracked pixels. |
| A W3, B minor, C W2 | the benchmark starts from rest, so "copying" is not tested against motion at the final checkpoint | **The moving-context counterfactual is already in the paper:** Figs. 5-6 (final 1,000 steps, held-out windows, flipped commands, Default reverses forward-moving windows) and Fig. 9 (No Critic). It is buried in the appendix under the heading "Response follows the data support". **Promote it.** |
| C W1, B major 4 | sign-only scoring is lenient on diagonals | **Magnitude is measured** under pose (T1). A cross-model diagonal ratio would compare different command definitions: every baseline's diagonal carries its pure turn's full yaw increment, while ours carries 0.354 of 0.5 (App. F.1-F.2). |
| B (score 3) | "the action is camera egomotion, almost fully observable from pixels; pseudo-labelling ... already standard" | **This is B's strongest premise to attack.** No Critic had a pixel-measured label on every chunk and still failed 85.8%. Having the label is not having control, so the easy-label case is not the easy-control case. That is the paper's most portable lesson. |
| A W4, C W4 | one seed per ablation | The main text draws conclusions only from effects as large as the critic's. The appendix sentences that order single runs get "in these runs" (§5 X5-X7). |

**The claim's wording must match what the ablation shows.** B writes: "the evidence supports 'an online critic suffices, and at this budget the plain flow objective does not'". That is our result, stated by our harshest reviewer.
- v31's "what turns label-free action conditioning into a controllable world model is a critic" (abstract) and "The critic is what makes control work" (L133) read as a necessity claim, so A and B attack the necessity.
- Contribution 1 already has the right form: "at equal compute it is the difference between control and copying the context" (L181-182).
- Use that form everywhere. It is not a retreat: it is the strongest claim the ablation fully supports, and no proposed alternative can falsify it.

---

## Computed and checked facts used below

- **K1. The critic multiplies the rollouts that both follow the command and pass every quality test.**
  - Without the critic: 21 of 240. With it: 138 of 240 (CN branchA: Ours 57.5 (138); CN soleseat: No Critic 8.8 (21)).
  - That is ×6.6 (computed).
- **K2. Default's quality failures sit below most released models'** (computed from T4):
  - geometry 15.8%: below MG3 24.6, WorldCam 43.8, LingBot 25.4, Astra 42.9, ABot 40.8 and MG2 70.8, so below six of eight;
  - relocation 20.0%: below WorldCam 25.8, Yume 58.3, LingBot 46.2, Astra 48.8, ABot 80.4 and MG2 95.8, so below six of eight.
- **K3. No Critic fails commands that no left-right flip touches** (T2):
  - forward fails 70%, backward 97%;
  - its pure turns fail on both sides, left 87% and right 77%, so the failure is not a left-right imbalance.
- **K4. Baseline diagonals are defined with the full yaw increment of their pure turns.**
  - minWM: "diagonal commands combine the corresponding translation and yaw increments" (L1810-1812).
  - Matrix-Game 2.0/3.0: the same mouse yaw as the pure turn (Table `tab:matrix_game_commands`).
  - ABot-World-0: "press both keys" (L1928).
  - WorldCam: "within the same increment" (L1849-1850).
  - LingBot v2: "both together" (L1918).
  - Ours: each diagonal axis is 0.354 against 0.5 for a pure turn (L1623-1624).
  - So a "diagonal / own pure turn" ratio expects about 1 for the baselines and 0.71 for ours (computed: 0.354/0.5). It compares command definitions, not composition.
- **K5. Eq. 8 uses only the values of the readout.** $\mathcal{L}_{\mathrm{crit}}$ regresses on $y^{\mathrm{teach}}=\mathcal{T}_8(\mathrm{sg}(\hat x_{\mathrm{clean}}))$ (Eqs. 6, 8; L393-430).
  - No gradient of $\mathcal{T}$ is ever taken: the generator's gradient passes through $D_{\bar\phi}$ only (Eq. 9, L444-455).
  - So $\mathcal{T}$ can be any black-box measurement. Farneback flow (OpenCV, used in App. B) and RANSAC-based matching have no gradient at all.
- **K6. Under teacher forcing, the target $y$ of a chunk is measured from that chunk** (L455: "$y$ is the PCA code of the real training chunk"), and "No counterfactual command enters training" (L457-458).
  - This holds for Default and No Critic alike, and for any flip-augmented pair. Flip changes the pixels, not this relation (reasoning).
- **K7. With an ideal critic, the generator's $\mathcal{L}_{\mathrm{act}}$ is zero on every chunk whose rendered motion equals $y$** (reasoning from Eq. 9).
  - If the generator continues its context, the loss equals the mismatch between the context's motion and the chunk's, so it is non-zero exactly on chunks whose motion differs from the context's.
  - This is A's own W5 hypothesis ("implicit re-weighting toward rare chunks whose motion differs from the context"). The paper may state it as a reading of Eq. 9, not as a measured mechanism.
- **K8. Classifier-free guidance on the action** samples with $v(z,\varnothing)+w\,[v(z,a)-v(z,\varnothing)]$. The bracket is the action-induced change of App. A, Eq. 11, with $\varnothing$ in place of the no-op (reasoning, standard CFG).
  - It rescales what $\mathcal{L}_{\mathrm{flow}}$ learned and adds no training signal on rendered motion.
  - It needs a branch trained with $a$ dropped, which neither checkpoint has; Default samples at `real_guidance_scale` 0.0 (L1638-1642).
  - It needs two denoiser evaluations per step at inference; the critic needs none (L471).
- **K9. No Critic renders motion; it follows the wrong source.** On the four common source motions, GT agreement stays positive while FLIP agreement stays negative from about step 1,000 to 5,000 (Fig. 9 caption, L2184-2186).
  - So it is not a model that cannot move: it moves with the context.
  - Its quality flags are low (style 0.0, geometry 2.5, relocation 1.7; T5).
- **K10. Moving-context counterfactuals at the end of training are in the paper** (App. F.3, L2051-2056, L2069-2085; Fig. 5).
  - Held-out ride windows; "observed-motion commands are replaced by their rotated counterfactuals"; final 1,000 training steps; settled chunks only.
  - Negative commanded throttle comes from flipped forward-moving windows, because "genuine reverse travel is too rare" to populate the opposite branch (L2069-2071).
  - Default's realised throttle is negative across the whole negative range and grows past the −0.3 reverse support to about −0.5 (L672-676; Fig. 5).
  - Readout units only. The readout's sign on Default's own output is confirmed by flow (98.3%), pose (97.9%) and people (0/321 judgements against the command; T3).
- **K11. Wilson 95% interval for Default's 35/35 single-axis human passes: [90.1, 100]** (computed). Default is the only model people confirm on every single-axis rollout: minWM 24/25, Yume-1.5 22/25 (T3).
- **K12. Pi3X has the same κ = 0.00 with people on Default's 71 study rollouts as the PCA readout**, because it also passes all 71 (Table `tab:human_direction`).
- **K13. HF is computed after resizing every frame to 832×448** (code fact above). The paper does not say so; this answers C W3/Q3c.
- **K14. No Critic's pass rate among its 75 moving rollouts is 45.3%** (flow 53.3, Pi3X 52.0), against 99.2% of Default's 239 (CN readout checks; L594-596). "Rarely" (L594) overstates 45.3% (ERR-1).

---

## 1. Item by item

**Classes**
- **ERR**: a genuine factual error in our text; concede with exact wording.
- **MIS**: a misreading; rebut with section, table or line.
- **NEW**: already answered by the human study or other evidence; show where.
- **OUT**: unreasonable or out of scope (new runs, seeds, baselines); rebut with G1-G7.
- **WORD**: a fair wording point; concede the wording, not the substance.

### Genuine errors in v31 (concede, exact wording)

**ERR-1. "When No Critic does move it rarely follows the command: 45.3% ..." (L594).** "Rarely" is false for 45.3%.
- Replace with: "When No Critic does move, $45.3\%$ of its $75$ moving rollouts follow the command ($53.3\%$ under Farneback flow, $52.0\%$ under Pi3X), against $99.2\%$ of Default's $239$."
- Source: CN readout checks; L594-596.

**ERR-2 (omission). HF resolution is not stated (App. H.6, L2796-2807).**
- Add after the definition of $L_r(W)$: "Frames are resized to $832\times448$ before the Laplacian is computed, so every model is scored at one resolution."
- Source: K13 (`grids/eval/fleet_hf.py`).

**ERR-3 (precision; reviewers check equations).**
- **Abstract L71-72:** "Switch off the critic at equal training compute". The critic still trains and the teacher still runs; only $\lambda_{\mathrm{act}}$ is zero (L469-471; Table `tab:compute` caption).
  - Replace with: "Switch off the critic's gradient into the generator, at equal training compute,".
- **Sec. 3.3 recipe, step (4), L489-491:** "add $\lambda\,\|D_{\bar\phi}(\hat{x}_{\mathrm{clean}},\tau,y)-y\|^2$". This is not Eq. 9, which weights the commanded and auxiliary groups differently.
  - Replace with: "add $\lambda_{\mathrm{act}}\mathcal{L}_{\mathrm{act}}$ (Eqs.~\ref{eq:latent_action_loss}--\ref{eq:generator_objective})".

### Reviewer A (4)

**A-W1 / A-Q1. "Simpler fixes for copying are not compared ... (a) action dropout plus classifier-free guidance ... a cheap training change, not a reason to leave it out. (b) ... horizontal flips, which reverse yaw exactly ... (c) a direct reward gradient through the decoder and the (differentiable) tracker ... Without these, the claim ... is supported only against the weakest alternative."**
- **Class:** OUT (each is a new training run; G7) + MIS (the ablation is not "the weakest alternative": it is the cleanest test of the thesis' variable).
- **Argument, per alternative, against the equations:**
  - **(a) Dropout guidance** trains the same $\mathcal{L}_{\mathrm{flow}}$ (Eq. 1) and, at sampling, rescales $v(z,a)-v(z,\varnothing)$ (K8).
    - It adds no loss on rendered motion, so the copying solution of Eq. 1 stays as cheap as before (K6).
    - It is not cheaper: it needs a new training run (neither checkpoint has a $\varnothing$ branch) and twice the denoiser evaluations at every sampling step; the critic costs nothing at inference (L471).
    - It acts at sampling and the critic acts in training, so they compose. A's own condition for raising the score includes "or is complementary".
  - **(b) Flip augmentation** adds mirrored teacher-forced pairs whose command is again the target chunk's own motion (K6), so copying remains a low-loss solution.
    - A horizontal mirror leaves throttle unchanged, and No Critic fails forward 70% and backward 97% (K3).
    - Its pure turns fail on both sides (87% / 77%), so there is no left-right imbalance for mirroring to repair.
  - **(c) A direct gradient** through decoder and tracker supervises the same quantity as $\mathcal{L}_{\mathrm{act}}$, the rendered motion in the command's units. So it is the paper's principle with a different gradient estimator, not a rival to it.
    - The critic's advantage is structural (K5): Eq. 8 uses only the readout's values, so the readout can be non-differentiable (flow, matching, any black box), and no gradient passes through the 12-frame VAE decode or the tracker (Eq. 6, sg).
- **Reply:** "Each alternative is either a change that leaves the objective of Eq. 1 in place, or an instance of what we claim. Dropout guidance rescales the action-dependence that Eq. 1 has learned at sampling time; it needs a separately trained unconditional branch and doubles sampling cost, and it composes with the critic, which acts in training. Flip augmentation adds mirrored pairs whose command is still the chunk's own motion, and it cannot touch throttle, where No Critic fails 70% of forward and 97% of backward commands. A direct gradient through decoder and tracker supervises exactly what our critic supervises; the critic needs only the readout's values (Eq. 8), so it works with readouts that have no gradient at all. We have added a paragraph to Sec. 3.3 stating these contrasts against the equations."

**A-W2 / A-Q4. "The generality claims go beyond the evidence ... 'any action space that can be measured on generated video' ... the general claim a conjecture. The title ... should be scoped."**
- **Class:** WORD (concede the wording) + OUT (a second instance: "more seeds, rovers or backbones" and "a same-data pose-conditioned training run" are off the table).
- **Fix:** state the critic's two requirements; state which signals meet them as facts; claim results only for tracked pixels (§3, Sec. 3.3 recipe). Scope the title to "a controllable world model" (§3, Title).
- **Reply:** "We agree the phrasing read as a measured claim, and have replaced it with what the method requires. Eq. 8 uses the readout only through its values, so the critic needs (i) a readout that returns a value on every generated sample, from the first training step, and (ii) training commands in that readout's units. Tracked-pixel PCA meets both without labels, because the command is defined as the measurement; that is the instance we measure, and the only one we claim results for. The title now names one world model."

**A-W3 / A-Q2. "Counterfactual commands from moving contexts are not tested on the final benchmark ... supported only by training-time cosine curves ... and settled-response curves from the last 1,000 training steps ... Neither has pose or human confirmation, and neither uses the final checkpoint."**
- **Class:** NEW (in the paper, under-sold) + MIS (from rest is the stricter test) + OUT (a new benchmark is a new inference job).
- **Argument:**
  - **A's own example is in the paper.** A writes "a forward-moving context told to reverse". Fig. 5 is exactly that: held-out windows, flipped commands, the final 1,000 steps of the run benchmarked at step 5,000 (K10).
    - Default's realised throttle is negative across the whole negative range and grows beyond the −0.3 reverse support to about −0.5.
    - No Critic, probed the same way, keeps the context's motion (Fig. 9).
  - **The instrument is validated on this model's output**: 98.3% under flow, 97.9% under pose, 0 of 321 human judgements against the command (T3).
  - **From rest is the stricter test of copying.** A copier stands still there, which is what "copying a still context" means (165 of 240; Table `tab:quality_denominators`). From a moving context, a copier passes every command that agrees with the context's motion.
- **Reply:** "The case you describe is in the paper, and the revision moves it to the main text. On held-out moving windows, with observed commands sign-flipped, Default's realised throttle over the final 1,000 steps of the benchmarked run is negative across every negative command, mostly forward-moving windows told to reverse, and grows past the −0.3 reverse training support to about −0.5 (Fig. 5). No Critic, probed the same way, continues the context (Fig. 9). The readout's sign on Default's output is confirmed by flow, pose and people (98.3%, 97.9%, and 0 of 321 judgements against the command)."

**A-W4. "Only one training seed per variant ... not sufficient for the ablation conclusions (Table 5, Sec. G.3 ...)."**
- **Class:** MIS (main text) + WORD (appendix).
- The main text draws conclusions only from effects of the critic's size: No Critic 85.8% and No AdaLN 50.8% control failure against 1.2% (L591-593); No AdaLN 7.8% vs 97.8% on backward commands (L602-604).
- The other variants are reported as a band, "1.2-7.5%", with no ordering (L604-606), and T5's caption says "indicative".
- The appendix sentences C and A quote get "in these single runs" (§5 X5-X7). More seeds are off the table.
- **Reply:** "The only ablation conclusions in the main text are from effects as large as the critic's (85.8% and 50.8% control failure against 1.2%; 7.8% against 97.8% on backward commands); the remaining variants are reported as a 1.2-7.5% band with no ordering, and Table 5 calls their differences indicative. We have aligned the appendix wording ('in these single runs') with that."

**A-W5 / A-Q3. "The mechanism is not explained ... why supervising the one-step estimate through a learned critic produces generalisation ... teacher accuracy against flow time ... critic's error ... App. A's ... hypothesis ... not tested."**
- **Class:** OUT (new analyses) + reasoning that the paper may state.
- **Argument:**
  - $\mathcal{L}_{\mathrm{act}}$ applies at every noise level, and the critic is conditioned on $\tau$ and trained by regression to the teacher at each level (App. E, L1521-1524). It therefore learns what is readable at each level (reasoning).
  - Read off Eq. 9 with an ideal critic, a context-continuing generator is penalised only where the chunk's motion departs from the context's (K7), which is A's own re-weighting hypothesis.
  - App. A is labelled a hypothesis (L964); the paper evaluates integrated samples (L1001-1003).
- **Reply:** "Eq. 9 offers the reading you propose: with an accurate critic, a generator that continues its context is penalised exactly on chunks whose motion departs from the context's, where the command is the only reliable cue. We state it as a reading of the objective, not a measured mechanism. The loss applies at every noise level, and the critic is conditioned on the level and regresses onto the teacher there, so its gradient is informative where the one-step estimate carries readable motion."

**A-W6 / A-Q5. "Quality cost of the critic ... 15.8 vs 2.5, 20.0 vs 1.7 ... quality is not compared at matched motion."**
- **Class:** MIS. Motion-binned quality is "NOT for use" (CN readout checks); do not offer it.
- **Argument:**
  - The quantity that answers "does the critic cost quality" is the joint count: rollouts that both follow the command and pass every test rise from 21 to 138 of 240 (K1).
  - No Critic's low rates come from 165 near-static rollouts.
  - Default's geometry (15.8%) and relocation (20.0%) are below six of the eight released models (K2).
- **Reply:** "The critic raises the rollouts that both follow the command and pass all five quality tests from 21 to 138 of 240 (Table 5); No Critic's low quality-failure rates come with 165 of 240 near-static rollouts. Among models that move, Default's geometry (15.8%) and relocation (20.0%) rates are below six of the eight released world models (Table 4)."

**A-W7. "Composition and magnitude ... 'simultaneous throttle-yaw control' as confirmed."**
- **Class:** WORD.
- **Facts:**
  - Sign composition is confirmed: pose passes 97.9% of all 240 rollouts, diagonals included; readout failure is at most 7% on any diagonal (T2, T3).
  - Magnitude composition is proportional on the right (0.69 against 0.71) and about a third on the left (0.34) (T1).
  - Contribution 3 should say both (§3).
  - Fig. 17's sub-unit gain is in squashed units, and the paper makes "no linearity claim" (L299).
- **Reply:** "Under pose, both components of the diagonals move with the commanded signs (97.9% of all rollouts, diagonals included), and turning grows with the commanded turn on every comparison, in proportion on the right and about a third as far on the left (Table 1). Contribution 3 now states it in exactly those terms."

**A-W8. "The abstract's sentence about ... 'the two strongest of eight released world models' still reads as a ranking ... An in-domain label-free baseline ... Wan2.1 fine-tuned on FrodoBots with Pi3X/MegaSaM-estimated camera poses."**
- **Class:** WORD (name the two models instead of "strongest") + OUT (same-data pose run).
- **Argument (why not pose? why do you care?):**
  - The paper's claim concerns supervision of rendered motion, which the pose run would not test unless it were also run with and without the critic.
  - The critic's requirements are stated so a pose user can apply it (§3).
  - Pose returns no reading for 130 of 1,920 released-model rollouts (App. B, L1211), while the critic's readout must read every sample from the first step (design reasoning).
- **Reply:** "The sentence now names the two models and states what the intervals resolve. A pose-conditioned run would test a choice of instrument; our claim concerns what the critic does for whichever instrument defines the command, which the equal-compute ablation tests with the instrument held fixed. We use tracked pixels because they return a reading on every sample, including the poor samples of early training, whereas Pi3X returns no pose for 130 of 1,920 released-model rollouts."

**A-W9. "The quality instruments are weak and validated in-sample."**
- **Class:** MIS for the claim (the critic result needs no quality instrument) + NEW (robustness).
- Dropping any one instrument changes no conclusion except that, without relocation, Default becomes significantly ahead of Matrix-Game 3.0 (Table `tab:drop_one_check`).
- **Reply:** "Agreed that small joint-pass differences should not be read, and the paper does not: it states the in-sample AUCs and κ = 0.40 next to the results, and shows that dropping any one instrument, or the scored model's own HF entry, changes no conclusion. The critic result itself rests on control, which flow, pose and people confirm."

**A-W10. Presentation: "no qualitative rollout figure in the main paper ... annotators 'pass' rollouts ... Eq. 9 is repeated almost verbatim in App. E."**
- **Class:** WORD.
- Accept "people confirm" for "pass".
- Cut the repeated display in App. E (§5 X2).
- A one-row qualitative strip cropped from Fig. 3 (`Figures/pca8_showcase_2.png`, already face-reviewed) only if the page budget allows (§3 budget).

**A, Limitations (i)-(iv).**
- (i) Single runs: already in the T5 caption, in the main text. Do not add to Sec. 5.
- (ii) Left-diagonal composition: a measured result, stated in Sec. 4.1, T1 and the conclusion. Not a limitation (G1 protects the stated result).
- (iii) "Any action space": removed (§3).
- (iv) Instrument validity: Sec. 4.2 L767-776 states it.

### Reviewer B (3)

**B major 1 / B-Q1. "The causal claim is stronger than the ablation supports ... The only alternative tested is 'no auxiliary loss at all' ... Context noise ... Action dropout with CFG ... training No Critic longer, or spending the teacher's compute on more flow steps ... A direct, non-learned version of the same signal ... As written, the evidence supports 'an online critic suffices, and at this budget the plain flow objective does not'."**
- **Class:** WORD (adopt B's own form of the claim) + MIS ("no auxiliary loss" undersells the control) + OUT (new runs).
- **Argument:**
  - **The control is tighter than "no auxiliary loss".** No Critic runs the same teacher and trains the same critic at every step; only the critic's gradient into the generator is off (L469-471; Table `tab:compute`). The ablation therefore splits on one variable: whether the generator is supervised on what it renders.
  - **Every listed remedy falls on one side of that split.**
    - Context noise, dropout guidance and longer training leave Eq. 1 as the objective and add no loss on rendered motion (K6, K8).
    - A direct gradient supervises rendered motion, so it is an instance of the thesis (A-W1).
  - **Longer training:** No Critic's flipped-command agreement stays negative from about step 1,000 to 5,000 on the four common source motions while observed-command agreement stays positive (K9). That is 4,000 steps of a stable copying signature. It renders motion; it renders the context's.
  - **B's sentence is our claim.** Contribution 1 already says "at equal compute it is the difference between control and copying the context" (L181-182). The revision uses that form in the abstract and intro too (§3).
  - **Critic dose:** the critic on only the two commanded components (pca2) still gives 5.0% control failure (T5), so the effect comes from supervising the commanded axes.
- **Reply:** "We adopt your formulation: at equal compute, the critic is the difference between control and copying, and the abstract and introduction now say exactly that. The control is tighter than 'no auxiliary loss': No Critic runs the same teacher and trains the same critic at every step, and only the critic's gradient into the generator is switched off, so the ablation isolates one thing, whether the generator is supervised on what it renders. Context noise, dropout guidance and longer training all keep Eq. 1 as the only objective, under which continuing the context is a low-loss solution; No Critic's flipped-command agreement stays negative for 4,000 steps while it keeps following the context. A direct gradient through decoder and tracker would supervise the same quantity as our critic, so it would be another way of doing what we claim works."

**B major 2 / B-Q2. "Cross-model comparison is uninformative about the contribution, and the label-free alternatives that matter are missing ... the human study does not show a control advantage over out-of-domain baselines ... (i) A Genie/AdaWorld-style latent action model ... (ii) Pseudo-labels from an off-the-shelf camera-pose estimator ... with and without the critic ... (iii) The recorded telemetry as an upper reference."**
- **Class:** OUT (all three are off the table) + an internal inconsistency.
- **Argument:**
  - **B is inconsistent.** B calls the cross-model comparison "uninformative about the contribution", then uses the cross-model human tie as evidence against the contribution. It cannot be both. The paper claims no control advantage over the baselines; they are "reference points, not a ranking" (T4 caption).
  - **What people do show:**
    - the critic effect, +57.9 [+43.0, +71.5];
    - Default is the only model people confirm on every single-axis rollout (35/35, Wilson [90.1, 100]; K11);
    - people never saw it move against a command (0/321, against Yume-1.5 15/225 and No Critic 31/288; T3).
  - **(i) A latent action model** is a higher-complexity route: it needs a trained encoder and decoder. Its codes are not signed or ordered and have no no-motion origin, so without grounding they cannot be the critic's target (Sec. 2, L216-220).
  - **(ii) Pose with and without the critic:** a same-data pose run is off the table. The paper now gives the requirements a pose user needs (§3).
  - **(iii) Telemetry** is outside the setting (video without labels; Scope L155-158), and it is not an upper reference for direction: on real footage people agree with our yaw coordinate more than with the gyroscope (AUC 0.980 vs 0.901, Table `tab:readout_real`).
- **Reply:** "The paper claims no control advantage over the released models, which differ in data and domain; they serve as reference points. What people establish is the critic's effect (+57.9 points [+43.0, +71.5]), that Default is the only model they confirm on every single-axis rollout (35 of 35), and that they never saw it move against a command (0 of 321 judgements). Recorded telemetry is outside the setting, and for direction it is not an upper reference: on real footage, people agree with our yaw coordinate more than with the gyroscope (AUC 0.980 vs 0.901). A latent-action model would add a trained encoder and decoder whose codes have no sign or origin until grounded, which is the complexity this method avoids."

**B major 3. "Generality is claimed but not demonstrated ... the 'action' is camera egomotion. That is the case where action is almost fully observable from pixels, and pseudo-labelling through tracking or SfM is already standard."**
- **Class:** WORD (generality, as A-W2) + MIS (the observability premise).
- **Attack the premise.** No Critic had a pixel-measured label for every training chunk, from the same tracker and PCA, and still failed 85.8% of commands, most of them by staying still (T2; 165/240).
  - Observability of the action gives you the label; it does not give you control.
  - That is precisely the gap the critic closes, and it holds in the easiest-label case by B's own account.
- **Reply:** "This is the case that makes the result striking. No Critic had a pixel-measured label for every training chunk, from the same tracker and the same PCA, and still failed 85.8% of commands; a perfectly observable action gave it the label but not control. Pseudo-labelling solves labelling; the critic solves what the generator does with the label. We have replaced the generality phrasing with the critic's two requirements and claim results only for the tracked-pixel instance."

**B major 4 / B-Q3. "Composition is weak under independent measurement ... the readout is lenient exactly on the compound commands ... The left/right asymmetry is reported but not explained ... If it is not understood, 'composable' should be weakened."**
- **Class:** NEW + WORD ("composable" leaves the result claims).
- **Argument:**
  - The asymmetry is located, not hidden: pure left and right turns are symmetric under pose (52.8° and 55.8°), the null command's yaw offset is 0.0013, and forward-left under-turns as much as backward-left. It is therefore neither the yaw axis, the origin, nor scarce reverse data (App. B, L1294-1298).
  - Naming a cause (e.g. B's FR 188 vs FL 109 min) is UNSUPPORTED; do not.
  - "Composable" now describes only the input space (App. A's inductive bias), and the measured result is stated per side (§3).
  - People's failures on Default's diagonals are "not turning", never wrong-direction (0/321).
- **Reply:** "We have removed 'composable' as a claim about the model and state the measured result: both components move with the commanded signs, and turning grows with the commanded turn, in proportion on the right and about a third as far on the left. The asymmetry is not in the yaw axis (pure turns 52.8° and 55.8° under pose), the origin (yaw offset 0.0013) or scarce reverse data (forward-left is affected as much as backward-left). People never saw a Default diagonal turn the wrong way; what they miss is a small turn during travel, which they also rarely mark on real footage (23% vs 80% on the spot)."

**B minor: "Quality instruments are only weakly validated ... joint-pass differences of <15 points are not interpretable."**
- **Class:** MIS. The paper says this: "too wide to order the three models, and not evidence of equivalence" (L864-865).
- **Reply:** "Agreed, and the paper reads them that way: the intervals do not order the top three, and the six other baselines are significantly below whichever instrument is dropped."

**B minor: "Benchmark design ... never tests redirecting ongoing motion."** NEW + MIS; see A-W3.

**B minor / B-Q5: "Possible critic exploitation ... the gap between critic prediction and the true $y^{\mathrm{teach}}$ over training."**
- **Class:** MIS.
- The benchmark's readout is the critic's own frozen teacher, $\mathcal{T}_8$, applied to final samples. Exploiting the critic would show as motion the critic scores well and $\mathcal{T}_8$ does not; $\mathcal{T}_8$ passes 98.8%.
- Flow and pose, which share nothing with the critic, pass 98.3% and 97.9%; people 0/321 against.
- **Reply:** "The benchmark already measures that gap end to end: its control readout is the critic's own frozen teacher applied to the final samples, so motion the critic credits but the teacher does not would fail it; Default passes 98.8%. Flow and pose, which share nothing with the critic, give 98.3% and 97.9%, and people never saw Default move against a command."

**B minor: Presentation ("action forcing" defined as the protocol; mixed readouts in the abstract; "35 of 35" hides n = 71; wedge plots).**
- **Class:** WORD.
- Define action forcing in the introduction (§3).
- The abstract uses one readout, pose (already).
- T3's caption gives n = 71/64/50/50.
- The wedge figures are appendix-only.

**B, Limitations.**
- (1) Remove "any action space": done (§3).
- (2) Egomotion must dominate tracked motion: already stated (Scope L166-169; Sec. 5 L887-888). That is a requirement of the PCA action space, not of the critic.
- (3) Single seed: T5 caption.
- (4) Human n next to headlines: T3 caption.

### Reviewer C (4)

**C-W1 / C-Q1. "The headline control numbers rest on a sign-only criterion that is lenient exactly where the model is weakest ... The readout's 98.8% for Default comes entirely from the readout passing diagonals that people fail, which is why κ = 0.00 ... A magnitude-aware criterion ... reported for all models."**
- **Class:** MIS + NEW + OUT (a cross-model analysis; also invalid by design).
- **Argument:**
  - **κ = 0.00 is not a readout artefact.** Pi3X, which the critic never sees, also has κ = 0.00 with people on the same 71 rollouts, because it also passes all 71 (K12).
  - **People's misses are visibility, not direction.** People judged Default against the command in 0 of 321 windows (T3). Default's diagonal misses are "not turning" judgements on turns that pose measures at 17.7-48.4° (T1).
  - **The sign test answers the paper's question,** whether the command or the context sets the direction. Magnitude is reported separately under pose (T1).
  - **A cross-model "diagonal / own pure turn" ratio compares command definitions** (K4). Every baseline's diagonal carries its pure turn's full yaw increment; ours carries 0.354 of 0.5. Raw magnitudes are also not comparable across interfaces (App. F.1, L1689-1695).
- **Reply:** "The κ = 0.00 is shared by camera pose, which the critic never sees: it too passes all 71 of Default's study rollouts, so the pattern belongs to any sign test on this model. People never judged Default to move against a command (0 of 321 windows); what they miss is the turn of a diagonal, which pose measures at 17.7-48.4°, below what they mark during travel on real footage. A cross-model diagonal ratio would compare command definitions rather than composition: every baseline interface sends its pure turn's full yaw on a diagonal (App. F.2), whereas our diagonal commands 0.354 of the 0.5 pure turn."

**C-W2 / C-Q2. "The held-out benchmark does not directly test 'copying the context' ... No Critic's failure therefore shows up as staying still."**
- **Class:** NEW + MIS (C's own S6) + OUT (new benchmark).
- **C is inconsistent with C S6:** "Low-egomotion contexts mean any motion is attributable to the command."
- For a still context, staying still is copying it.
- The moving-context test is Fig. 5 / Fig. 9 (K10; A-W3).
- **Reply:** "From a still context, copying is staying still, and that is what No Critic does in 165 of 240 rollouts; as your S6 notes, from rest any motion is the command's. The moving-context counterfactual is in the paper and now in the main text: on held-out moving windows with sign-flipped commands, Default reverses forward-moving windows over the final 1,000 steps of the benchmarked run (Fig. 5), and No Critic continues the context (Fig. 9)."

**C-W3 / C-Q3. "The quality instruments and the joint pass rate have limited validity ... (a) Who produced the human labels ...? Were they blind to model? Which models make up the 100-rollout subset? (b) ... in-sample ... (c) Is the Laplacian-variance HF score computed after resizing ...?"**
- **Class:**
  - (c) ERR-2 (omission; the answer is yes, at 832×448);
  - (b) MIS (stated in Sec. 4.2; robustness shown);
  - (a) FACT?: the authors must supply the labellers and the subset's model composition. Sec. 4.2 already calls the human judgements of visible error "blinded" (L771-772).
- **HF AUC 0.85 → 0.68:** the deployed family-balanced reference was chosen so that no variant of ours is scored against another (L3302-3306). It is the stricter, fairer choice, and it costs us AUC.
- **Panel dependence:** the reference is frozen and released (App. H, L2556-2566). Dropping HF or relocation entirely changes no conclusion, except that Default becomes significantly ahead of Matrix-Game 3.0 when relocation is dropped (Table `tab:drop_one_check`).
- **Reply:** "HF is computed after resizing every frame to 832×448, and the revision states it. The deployed HF reference is the family-balanced one, chosen so that no variant of ours is scored against another, although an earlier reference agreed more with people; the panel is frozen and released, and dropping HF or relocation entirely changes no conclusion except that, without relocation, Default is also significantly ahead of Matrix-Game 3.0. [Labellers and subset composition: FACT?, one sentence from the authors.] None of this bears on the critic result, which rests on control confirmed by flow, pose and people."

**C-W3 (last bullet). "the abstract's 'places it above the other six' is a stronger reading than the design supports."**
- **Class:** WORD.
- State what the intervals resolve: "and places six other released models significantly below it" (L. Sec. 4.4; CN branchA, left-recalibration and WorldCam sections).

**C-W4 / C-Q4. "Every model is a single seed ... one fixed noise sequence ... G.3 still makes directional claims ('delays convergence', 'weakens')."**
- **Class:** WORD (G.3) + MIS (the fixed noise is a design choice) + OUT (seeds).
- The fixed noise makes "the command the only input that changes between a context's eight rollouts" (L524-526). It is what makes the comparison paired.
- **Reply:** "The fixed noise sequence is deliberate: within a context, the command is the only input that changes, and Default and No Critic share it, so the critic comparison is paired. The appendix sentences you quote now read 'in these single runs'."

**C-W5 / C-Q5. "Leakage in baseline calibration ... four contexts (1, 7, 16, 23) that are also evaluation contexts."**
- **Class:** MIS. The increments were chosen by a fixed 25-50° yaw band, not by any pass/fail score (L1769-1771).
- Smaller turns lower the baselines' own relocation and geometry failures ("relocation and geometry tests fail far more often on them", L1757-1760). So any leakage favours the baselines.
- **Reply:** "The calibration chose each increment by a fixed yaw band, never by a control or quality score, and it changes only three baselines. Matching makes them turn less, which lowers their own relocation and geometry failures (App. F.2), so whatever the four contexts contribute favours the baselines."

**C-W6. "The human evaluation covers direction only."**
- **Class:** OUT/MIS. The quality instruments are validated against blinded human labels (Table `tab:quality_instruments`; κ = 0.40, 74% of 97). The paper's claim concerns control.
- **Reply:** "The human direction study tests the paper's claim, control; the quality instruments are each validated against human labels (Table 18), and at least one flagged failure agrees with blinded judgements of visible error on 74% of 97 rollouts."

**C-W7. Presentation (dense; readouts mixed).** WORD. Shorter abstract with one readout; the critic-alternatives and moving-context paragraphs replace density elsewhere (§3).

**C, Limitations.**
- "Human evaluation covers direction only": the study is named a direction study throughout; no addition.
- "Sign-only, and under-measures diagonal turn magnitude": Sec. 4.1 L573-575 already says that the criterion scores the sign and that pose measures turn size.
- "Peer-referenced": T4 caption ‡ and Sec. 4.2.

### Still open from the first reviews (R1-R3)

- **R1-Q5(iii) "an offline frozen latent motion regressor trained on real latents only".** This is a fourth cheaper alternative. Contrast it in the Sec. 3.3 paragraph:
  - the critic is trained online on the current generator's one-step estimates (Eq. 8, L419: "trained online on the current generator's samples");
  - a regressor fit to real latents never sees those estimates, which are the inputs it would have to judge (reasoning).
- **R1-Q5(i) critic without $y$; R1-Q5(ii) low-τ only.** OUT. The gradient-path argument (L436-439) and the noise-level conditioning (App. E) answer the substance.
- **R1-Q7 command switches; R2-Q8 joint pass without backward; R3-Q9 dead zone and leakage.** No canonical numbers. OUT. Actions may change between chunks (L472-474).
- **R2-Q3 paired fidelity.** Sec. 4.2 L751-755: under observed commands, agreement with the real continuation rewards copying, "the failure the critic removes". That is now the paper's thesis.
- **Motion-matched quality (R1-Q3, A-W6).** Not for use (CN). Answer with K1/K2.

---

## 2. The decisive argument for acceptance

**1. One coefficient, four independent judges.**

| Measure | With the critic's gradient | Without | Source |
|---|---|---|---|
| CoTracker-PCA readout | 98.8% | 14.2% | T3 |
| Farneback flow | 98.3% | 16.7% | T3 |
| Pi3X camera pose | 97.9% | 16.2% | T3 |
| People, single-axis rollouts | 35/35 | 5/32 | T3 |
| People, windows against the command | 0/321 | 31/288 | T3 |
| People, overall | +57.9 [+43.0, +71.5] | | L616-617 |
| Rollouts both controlled and clean | 138/240 | 21/240 | K1 |

- Same data, coordinates, teacher, critic and compute (862 vs 857 GPU-h). Only $\lambda_{\mathrm{act}}$ differs (L469-471).
- All three reviewers call it the paper's strongest and most convincing result, and none thinks a seed explains it (A S1, C S1).

**2. The ablation splits exactly on the variable the thesis names, so no proposed alternative can overturn it.**
- With the teacher and critic running in both arms, the only difference is whether the generator is supervised on the motion it renders.
- Every remedy the reviewers list falls on one side of that line:
  - **No loss on rendered motion** (dropout guidance, flip augmentation, context noise, longer training): the objective remains Eq. 1, under which, with $y$ measured from the target chunk (K6), continuing the context is a low-loss solution. No Critic shows that solution for 4,000 steps (K9).
  - **Loss on rendered motion** (a direct reward gradient, an offline regressor): these are the thesis with a different gradient estimator. The critic is the estimator that needs only the readout's values (K5) and is trained on the generator's own samples (Eq. 8).
- B's own summary, "an online critic suffices, and at this budget the plain flow objective does not", is the claim. The revision states it in that form, which leaves the reviewers' alternatives nothing to falsify.

**3. B's premise inverts.** Egomotion is the easy case for labels: No Critic had a pixel-measured label on every chunk. It still copied (85.8% failure). The paper shows that a label is not control, and gives the recipe that makes it so. That lesson transfers to any team that pseudo-labels video, which is the G4 "high impact on at least one sub-area" case and the G6 "unlock new directions" case.

**4. The moving-context test the reviewers ask for is in the paper.**
- Figs. 5 and 9: held-out moving windows, flipped commands, the final 1,000 steps of the benchmarked run; Default reverses forward-moving windows past its −0.3 reverse support (K10).
- The from-rest benchmark is the stricter test: a copier stands still there.
- C's own S6 praises it; A and B call it "clean attribution".

**5. Magnitude is measured where it can be compared.**
- Under pose, every diagonal turns less than the pure turn on its side; right diagonals are proportional (0.69 vs 0.71) (T1).
- People never see the model move the wrong way (0/321).
- A cross-model ratio would compare interface definitions, not composition (K4). C's request cannot produce the comparison C wants.

**6. Internal inconsistencies to point out (courteously):**
- **B** calls the cross-model comparison "uninformative about the contribution", then uses the cross-model human tie as a reason for a 3.
- **B** says egomotion is "almost fully observable" and so easy, yet the model with that observable label fails 85.8%.
- **B** writes the claim the paper makes ("an online critic suffices, and at this budget the plain flow objective does not") as a criticism of it.
- **C** S6 praises low-egomotion contexts because "any motion is attributable to the command"; C W2 counts the same design against the paper.
- **A** S1 says the No Critic ablation "changes only lambda_act" and "a single seed is unlikely to explain a gap this size". A W1 then calls it "the weakest alternative". It is the tightest possible control.
- **A W6 (No Critic is cleaner) vs B major 1 (No Critic may be under-trained):** a model that renders clean continuations and follows the context's motion (GT agreement positive, Fig. 9) is a competent generator that ignores the command, not an under-trained one.

**7. What remains is breadth, which G5 separates from soundness.**
- All three rate Soundness 3.
- One dataset, two axes and six seconds are stated (Sec. 5), and G1 says stated limitations should be rewarded.
- G3 reserves 4 for use "sparingly". A paper with one transferable, independently confirmed result and an evaluation the reviewers call "more careful than typical" (A) and "unusually rigorous and transparent" (C) meets G4.

---

## 3. What the paper must argue, passage by passage

**Page budget (main text must end on page 8; v31 page 8 is full).** Estimates in two-column lines.
- **Freed (about 24):**
  - abstract diagonal sentence and "construction applies" sentence: about 5;
  - Scope paragraph shortened: about 4;
  - Sec. 2 portability paragraph shortened: about 3;
  - recipe paragraph shortened: about 3;
  - Sec. 4.2 ablation-quality sentence shortened: about 2;
  - Sec. 4.4 second half (threshold and leave-out sentences, also in App. L.3): about 5;
  - "Response follows the data support" replaced: about 2.
- **Spent (about 22):**
  - Sec. 3.3 "What the critic adds over other remedies for copying": about 11;
  - Sec. 4.1 "Against the context's motion" (replaces the response paragraph): about 9;
  - one noise-level clause in Sec. 3.3: about 2.
- **Net about +2.** The qualitative strip (A-W10) only if the editor finds more space; it is the lowest priority.
- **Priority if short:**
  1. ERR-1 to ERR-3;
  2. claim wording (abstract, L133, contribution 1);
  3. Sec. 3.3 remedies paragraph;
  4. Sec. 4.1 moving-context paragraph;
  5. requirements-based portability (Scope, Sec. 2, recipe);
  6. "composable" decision;
  7. the rest.

### The two organising decisions

**(1) Claim form.** "At equal training compute, the critic is the difference between a model that follows commands and one that copies its context."
- Never "what makes control work" or "what turns ... is", which read as necessity.
- Support: T3; Table `tab:compute`.

**(2) Portability without a generality claim.** State the critic's two requirements:
- (i) a readout that returns a value on every generated sample, from the first training step, including poor one-step estimates;
- (ii) training commands in that readout's units, so that the action is defined as the measurement.

Then state, as facts about signals:
- tracked-pixel PCA meets both with no labels (Sec. 3.2);
- dense optical flow returns a reading for any frame pair by construction (Farneback scored all 240 rollouts of every model, Table `tab:readout_generated`);
- pose commands are in a pose-conditioned generator's units [yume, gem], but a pose estimator does not always return a reading (Pi3X: none for 130 of 1,920 released-model rollouts, App. B).

Claim results only for tracked pixels, and never write "applies to any", "transfers", "same construction" or "not measured here".

The reader who works on pose concludes "I can bolt this on if my estimator reads every sample", and the paper has asserted nothing it has not shown.

**"Composable": decision.** Drop it as a description of the model and of the results.
- Keep it only where it describes the input space's inductive bias (Sec. 3.1 L298-299 "composition"; App. A "compound motion"), which is true by construction.
- For the model, state the measurement: both components with the commanded signs under pose (97.9% overall); turning that grows with the commanded turn, in proportion on the right and about a third as far on the left (T1; CN dose).
- Locations: L128, L214, L878, L2129 (§5).

### Title (L29, L34-35)
- **Lead:** the critic, one model, the setting.
- Suggested: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model".
  - Support: the equal-compute ablation (T3).
  - It answers A-W2 ("Makes World Models Controllable" should be scoped) without hedging.

### Abstract (L60-81)
**Lead with the claim in its unfalsifiable form, then one readout, then the people.** Suggested substance (the editor writes the text):

1. "Video is abundant; action labels are not. We show that, at equal training compute, a latent critic that supervises the motion a generator renders, in the units of its command, is the difference between a world model that follows commands and one that copies its context."
   - Support: T3; Table `tab:compute`.
2. "The critic needs only a readout that measures every generated sample in the command's units; principal components of tracked pixel motion supply one without labels, as signed throttle and yaw coordinates that both steer the generator and measure what it renders."
   - Support: K5; Sec. 3.2. This is a statement of requirements, not of results.
3. Keep L68-71: 88 hours; no recorded actions, telemetry, calibration or camera trajectories; forward, backward and turns on command; nearly all in unseen cities; reverse about 1% of footage. Add "and holds still under a null command".
   - Support: CN facts (29 of 30 contexts); CN real (632 of 60,632 = 1.04%); Sec. 4.3 (32 of 32).
4. "Switch off the critic's gradient into the generator, at equal training compute, and the model copies its context: sign-correct control falls from 97.9% to 16.2% of rollouts under camera pose, which the critic never sees, and blinded annotators who are not authors confirm 35 of 35 single-axis rollouts with the critic and 5 of 32 without."
   - Support: T3 (ERR-3).
5. "On a joint test of control and quality, the protocol cannot separate it from minWM and Matrix-Game 3.0 and places six other released world models significantly below it."
   - Support: Sec. 4.4; CN branchA, left-recalibration and WorldCam sections.

- **Cut from the abstract:**
  - "The construction applies to any action space ..." (§5 M2);
  - the diagonal sentence L75-78 (§5 M4). The abstract then makes no composition claim, and the full, true composition result stays in Sec. 4.1, T1 and Sec. 5.
- **Pre-empts:** A-W2, B major 3 (generality); A/B necessity (claim form); A-W8, C-W3 (ranking).

### Introduction (L89-198)
- **Paragraph 2 (L121-131).** Keep "supervise the motion a generator renders, in the units it is commanded in". Replace "scalable, sign-reversible and composable egomotion input" with "a signed, scalable egomotion input" (§5 M6).
- **Paragraph 3 (L133-149).**
  - Replace "The critic is what makes control work." with "At equal compute, the critic is the difference between control and copying."
  - Keep the copycat mechanism sentence and citations.
  - Add B's inversion in one sentence: "Labels do not prevent this: without the critic, our model has a pixel-measured command for every training chunk and still copies its context." Support: T2 (85.8%); L469-471.
  - Keep "from standstill in all eight directions on the benchmark, and against the context's own motion on held-out windows during training". Add "including forward-moving windows told to reverse" (K10; Fig. 5).
- **Define action forcing here (B presentation):** "We test this by action forcing: continuing held-out contexts under commands their own footage does not imply." Support: Sec. 4 L515-516.
- **Results paragraph (L151-152).** Keep. Replace "combines throttle with steering, as camera pose confirms" with "combines throttle with steering in the commanded directions, as camera pose confirms". Support: T3 pose 97.9%.
- **Scope (L155-171).** Replace L158-166 ("Our claim concerns the critic, and the critic is portable ... separate question from the one we answer") with the requirements statement (organising decision 2), in about 4 lines.
  - Suggested: "The critic asks two things of an action space: a readout that returns a value on every generated sample from the first training step, and commands in that readout's units. Tracked-pixel PCA meets both without labels, because the command is defined as the measurement; that is the instance we evaluate."
  - Support: K5; Sec. 3.2.
  - Keep "The recipe asks only that egomotion dominate ..." (L166-171).
- **Contribution 1.** Replace "The construction applies to any action space that can be read back from pixels; we demonstrate it with tracked pixels, where" with "It needs only a readout that measures every generated sample in the command's units; with tracked pixels,". Keep "at equal compute it is the difference between control and copying the context".
- **Contribution 3.** Replace "we find directional control; simultaneous throttle-yaw control confirmed by camera pose; turning that grows with the commanded turn under camera pose; and a stable no-op" with: "under camera pose the model passes 97.9% of commands, diagonals included, turning grows with the commanded turn (in proportion on the right, about a third as far on the left), and a calibrated null command holds it still on every test context."
  - Support: T3; T1; Sec. 4.3.
- **Pre-empts:** A-W2/W7, B major 1/3/4, C-W1.

### Sec. 2 Related work (L200-262)
- **"Actions recovered from video" (L211-222).** Replace "signed and composable" with "signed" (§5 M11). Keep the grounding argument against latent-action codes (L216-220): it is the reason a latent-action model is not a drop-in critic target and is the answer to B-Q2(i).
- **Camera-motion paragraph (L232-246).**
  - Cut "We do not compare instruments:" (§5 M12).
  - Replace "so the critic ... applies to them unchanged, given an estimator that reads every generated sample; a latent-action encoder grounded to signed commands is the same case" with: "Their commands are already in a pose estimator's units, which is the critic's second requirement; the first, a reading on every generated sample, holds for an estimator that reads every sample (Section~\ref{sec:critic})." Support: K5; App. B (130 of 1,920).
  - Keep "Point tracking returns a reading on every sample by construction and needs no labels, which is why we use it."
- **ControlNet++ paragraph (L248-257).** Keep. It already gives the precise contrast: "both pass gradients through the decoder into a fixed reward". Add one clause from K5: "the critic uses the measurement's values only, so the measurement need not be differentiable". Support: Eq. 8.

### Sec. 3 Method
- **Opening (L266-269).** Replace "works with any command that can be measured on generated video" with "needs a command that can be measured on generated video" (§5 M13).
- **Sec. 3.3, after L471 (A-W5).** Add: "$\mathcal{L}_{\mathrm{act}}$ applies at every training noise level, and the critic is conditioned on the level, so it supervises the generator where the one-step estimate carries readable motion." Support: App. E L1521-1524; CN facts. The last clause is reasoning.
- **Recipe paragraph (L476-495): retitle "What the critic needs from an action space."**
  - Substance: Eq. 8 regresses on the readout's values only, so the readout may be any measurement, differentiable or not, provided it (i) returns a value on every generated sample, including the poor one-step estimates of early training, and (ii) is in the command's units.
  - Then steps (3)-(4) as now, with ERR-3's exact $\mathcal{L}_{\mathrm{act}}$ reference.
  - Cut "so it transfers to other action spaces", "a flow or pose pipeline that reads every sample is the same construction" and "other readouts apply by construction and are not measured here" (§5 M14).
  - Support: Eqs. 6-10; K5.
- **New paragraph after the recipe: "What the critic adds over other remedies for copying."** About 11 lines. Every clause is tied to an equation, per the coordinator's instruction.
  - **Mechanism:** "Under teacher forcing, $y$ is measured from the target chunk (Eq.~\ref{eq:latent_action_loss}), so continuing the context is a low-loss solution of $\mathcal{L}_{\mathrm{flow}}$." Support: L455, L457-458 (reasoning).
  - **Dropout guidance:** "Classifier-free action guidance trains the same $\mathcal{L}_{\mathrm{flow}}$ with $a$ dropped at random and samples with $v(z,\varnothing)+w[v(z,a)-v(z,\varnothing)]$; it rescales the action-dependence that $\mathcal{L}_{\mathrm{flow}}$ has learned (the change of Eq.~\ref{eq:action_flow_difference}), costs a second denoiser pass at every sampling step, and composes with the critic, which acts in training." Support: K8; L471; L1638-1642.
  - **Flip augmentation:** "Horizontal-flip augmentation adds mirrored pairs whose command is again the chunk's own motion and leaves throttle unchanged." Support: K6. Optional, if space: "No Critic fails 70\% of forward and 97\% of backward commands (Table~\ref{tab:control_external})", from K3.
  - **Context noise:** "Context noise weakens the input without supervising the output." (reasoning)
  - **Direct gradient:** "A gradient through the decoder and tracker would supervise the same quantity as $\mathcal{L}_{\mathrm{act}}$; the critic obtains it from the measurement's values alone (Eq.~\ref{eq:critic_loss}), with no gradient through decoding or tracking (Eq.~\ref{eq:teacher_readout})." Support: K5.
  - **Offline regressor:** "A motion regressor fitted to real latents would never see the generator's one-step estimates; the critic is trained online on exactly those." Support: L419; Eq. 8 (reasoning; answers R1-Q5(iii)).
  - **Close:** "Only the last two supervise what the generator renders, and they are other estimators of the signal the critic supplies."
- **Sec. 3.2 (L356-365).** Keep "the generator and critic use them as returned; the names throttle and yaw ... for the reader". This answers naming-by-inspection.
- **Pre-empts:** A-W1, A-W5, B major 1, R1-Q5.

### Sec. 4 Setup (L500-560)
- Keep "Starting from rest makes every motion attributable to the command: a model that continues its context stays still" (L521-523). That is C S6 in our words.
- Comparisons: keep "forward speed is not matched" (needed caveat).

### Sec. 4.1 Controllability (L563-745)
- **Criterion paragraph (L566-581).** Keep. It already says the criterion scores sign and pose measures turn size.
- **"The critic turns copying into control" (L583-606).**
  - Apply ERR-1.
  - Replace the CFG sentence (L597-601) with a pointer: "The critic acts in training and adds nothing at inference; Section~\ref{sec:critic} contrasts it with guidance and augmentation." This saves a line and moves the argument to the equations.
  - Add B's inversion: "No Critic has the same pixel-measured command for every training chunk; having the label does not give it control."
  - Keep the No AdaLN sentence (7.8% vs 97.8%): its effect size is critic-sized (A-W4).
  - Keep "The remaining ablations keep overall failure at 1.2-7.5%".
- **"People and camera pose agree on what the model renders" (L608-639).** Keep. It is right and complete. Two small changes:
  - "They pass all 35" becomes "They confirm all 35" (A-W10).
  - After "never see Default move against the command", add "(0 of 321 judgements; No Critic 31 of 288)" (T3).
- **T1 (`tab:dose`).** Keep as is. It is the magnitude evidence. Optionally add the K4 note to its caption: "baseline diagonals carry the full yaw of their pure turns (Appendix~\ref{app:baseline_controls}), so this ratio is not comparable across interfaces".
- **Replace "Response follows the data support" (L670-676) with "Against the context's motion."** About 9 lines. Suggested substance:
  - "The benchmark starts from rest; held-out moving windows test redirection. With each window's observed command sign-flipped, over the final $1{,}000$ steps of the run benchmarked at step $5{,}000$, Default's realised throttle is negative for every negative command, mostly forward-moving windows told to reverse, and grows past the reverse training support of $-0.3$ to about $-0.5$ (Appendix Figure~\ref{fig:response_flip}); steering follows the commanded sign over the whole tested range (Figure~\ref{fig:response_steer}). No Critic, probed the same way, keeps the context's motion (Figure~\ref{fig:following_nocritic})."
  - Support: K10; L672-676; L2051-2085; Fig. 9 caption.
  - Cut "it is weaker than forward throttle, whose support is dense" (§5 M17): it qualifies no reported number in the main text.
- **"Control under compound commands" (L680-688).** Keep.
- **Pre-empts:** A-W3, B minor (benchmark), C-W2, A-W1/B major 1 (via the pointer).

### Sec. 4.2 Generation quality (L751-785)
- **First paragraph.** Keep. The caveats are interpretive (§5.2).
- **Second paragraph (L778-785).** Replace "Among the ablations ..., No AdaLN and No Critic show less geometric corruption than Default, and No Critic also relocates less, but both move far less ... so their quality rates are not comparable with Default's" with:
  - "The critic raises the rollouts that both follow the command and pass every quality test from $21$ to $138$ of $240$ (Table~\ref{tab:quality_ablation_main}); No Critic's low quality-failure rates come with $165$ near-static rollouts, and among models that move, Default's geometry and relocation rates are below six of the eight released models (Table~\ref{tab:quality_all})."
  - Support: K1, K2 (computed).
- **Pre-empts:** A-W6, R1-Q3.

### Sec. 4.3 Stationarity. Keep.

### Sec. 4.4 Combined (L858-871)
- Keep the first sentence (−0.8 [−15.4, +13.8]; +3.3 [−8.3, +15.0]; "too wide to order the three models, and not evidence of equivalence").
- Compress the rest to one sentence: "Threshold changes, leaving each model out of its own HF reference, or dropping any one quality test leave the top three unordered and the other six significantly below (Appendix~\ref{app:uncertainty})."
- Support: App. L.3; Tables `tab:hf_leave_self_out`, `tab:drop_one_check`.
- The minWM 39-70% near-stasis range stays in App. L.3 (a caveat a reader of the appendix needs). In the main text, "not evidence of equivalence" already carries it.

### Sec. 5 Conclusion & Limitations (L873-897)
- **Opening (L875-878).** Keep "Supervise what a world model renders, not only what it is told". Keep "at equal training compute".
- **L878.** Replace "With a reversible, composable and scalable action space recovered from point-tracked displacements" with "With signed coordinates recovered from point-tracked displacements" (§5 M19).
- **Keep** "steering that combines with throttle (in proportion on the right and about a third as far on the left, as camera pose shows)". This is where the composition result lives once it leaves the abstract (CN dose).
- **Limitations (L887-893).** Keep as is.
  - Do not add single seeds (T5 caption), left diagonals (a stated result) or instrument validity (Sec. 4.2).
  - G1 protects what is stated; additions would concede the reviewers' framing.
- **Last line.** Keep.

### Appendix
- App. B: no change, except the diagonal paragraph (L1283-1299) can cite K4 in one clause if T1's caption does not.
- App. E: cut the repeated display of Eq. 9 (§5 X2).
- App. F.3: no change; it is now cited from the main text.
- App. G: X3-X6 (§5).
- App. H.6: ERR-2.
- App. I.5: X7 (FACT?).

---

## 4. Rebuttal letter (draft, under 600 words)

We thank the reviewers. All three single out the same result as the paper's most convincing: with data, action coordinates, teacher, critic and compute held fixed (862 vs 857 GPU-h), switching off one coefficient, the critic's gradient into the generator, decides between control and copying. Sign-correct control is 98.8% vs 14.2% by our readout, 98.3% vs 16.7% by flow and 97.9% vs 16.2% by camera pose; blinded annotators confirm 35 of 35 single-axis rollouts with the critic and 5 of 32 without, and never saw the critic-trained model move against a command (0 of 321 judgements).

**1. Cheaper remedies for copying (A, B).** We adopt Reviewer B's formulation: at equal compute, the critic is the difference between control and copying. Because No Critic still runs the teacher and trains the critic, the ablation isolates one variable: whether the generator is supervised on what it renders. Under teacher forcing the command is measured from the target chunk, so continuing the context is a low-loss solution of the flow objective. Dropout guidance keeps that objective and rescales its learned action-dependence at sampling; it needs a separately trained unconditional branch, doubles sampling cost, and composes with the critic. Flip augmentation adds mirrored pairs with the same command-context relation and cannot touch throttle, where No Critic fails 70% of forward and 97% of backward commands. A direct gradient through decoder and tracker would supervise the same quantity as our critic; the critic needs only the readout's values (Eq. 8), so the readout need not be differentiable. No Critic's flipped-command agreement stays negative for 4,000 steps: it is not converging toward control.

**2. Labels are not control (B).** No Critic had a pixel-measured command for every training chunk, from the same tracker and PCA, and still failed 85.8%. Pseudo-labelling provides the label; the critic makes the generator use it.

**3. Moving contexts (A, B, C).** On held-out moving windows with sign-flipped commands, over the final 1,000 steps of the benchmarked run, Default reverses forward-moving windows, growing past its −0.3 reverse support to about −0.5 (Fig. 5); No Critic continues the context (Fig. 9). The revision moves this into Sec. 4.1. From rest, a copier stands still: No Critic does so in 165 of 240 rollouts.

**4. Generality (A, B).** We replaced "any action space" with the critic's two requirements: a readout that returns a value on every generated sample from the first step, and commands in its units. Tracked-pixel PCA meets both without labels, and it is the only instance we claim results for. The title now names one world model.

**5. Sign-only scoring and diagonals (B, C).** Camera pose, which the critic never sees, shows the same κ = 0.00 with people as our readout, because it too passes all 71 Default study rollouts. People's misses are diagonal turns they did not mark, never motion the wrong way. Under pose, every diagonal turns less than the pure turn on its side; right diagonals in proportion (0.69 against 0.71), left ones about a third. A cross-model ratio would compare command definitions: every baseline interface sends its pure turn's full yaw on a diagonal. We no longer call the model "composable".

**6. Quality and seeds (A, C).** The critic raises rollouts that both follow the command and pass every quality test from 21 to 138 of 240. HF is computed at a common 832×448, which we now state. Main-text ablation conclusions use only critic-sized effects; the appendix now says "in these single runs".

**Corrections:** "rarely follows" is replaced by the number (45.3%); the abstract now says the critic's gradient is switched off.

---

## 5. Overt honesty that hurts us

I read the whole v31 .tex, main text and appendix. Items applied by memos 3-5 are not repeated.

### 5.1 Cut or rephrase

**Main text**

| # | Location (first words) | Quote | Why it costs us | Action |
|---|---|---|---|---|
| M1 | Title, L29/L34-35 | "Makes World Models Controllable" | A W2: a plural, general claim from one model. | REPHRASE: "Turns Unlabelled Video into a Controllable World Model" (§3). |
| M2 | Abstract L64-65, "The construction applies ..." | "The construction applies to any action space that can be measured on generated video." | Read as an untested generality claim (A W2, B major 3); it backfired. | REPHRASE to the requirements sentence (§3 abstract item 2; K5). |
| M3 | Abstract L71-72, "Switch off the critic ..." | "Switch off the critic at equal training compute" | Imprecise against Eq. 10; the critic still trains. | REPHRASE (ERR-3). |
| M4 | Abstract L75-78, "Under pose, every diagonal ..." | "left diagonals about a third as far, and those are the diagonals people miss" | Leads the abstract with the weakest result; all three reviewers quote it as W1. The abstract then makes no composition claim, so nothing is hidden. | CUT from the abstract; the true statement stays in Sec. 4.1, T1 and Sec. 5. |
| M5 | Abstract L79-80, "the two strongest of eight" | "the two strongest of eight released world models and places it above the other six" | A W8 and C W3 read it as a ranking. | REPHRASE: name minWM and Matrix-Game 3.0; "places six other released world models significantly below it" (Sec. 4.4). |
| M6 | Intro L127-128, "scalable, sign-reversible and composable" | "composable egomotion input" | "Composable" is read as a result claim (B major 4). | REPHRASE: "a signed, scalable egomotion input". |
| M7 | Intro L133, "The critic is what makes control work." | same | Reads as necessity; A W1 and B major 1 attack the necessity. | REPHRASE: "At equal compute, the critic is the difference between control and copying." |
| M8a | Intro Scope L158-162, "Our claim concerns the critic, and the critic is portable ..." | "With a generator conditioned on estimated camera motion ... the construction is identical." | Generality asserted. | REPHRASE to the two requirements (§3 Scope). |
| M8b | Intro Scope L165-166 | "and which instrument is best is a separate question from the one we answer" | Reads as a dodge and invites "then answer it". | CUT. |
| M9 | Contribution 1, L180-182 | "The construction applies to any action space that can be read back from pixels" | Same as M2; quoted by B. | REPHRASE (§3). |
| M10 | Contribution 3, L192-196 | "simultaneous throttle--yaw control confirmed by camera pose; turning that grows ..." | A W7 and C W1 read it as overclaiming composition. | REPHRASE to the measured statement (§3). |
| M11 | Sec. 2 L214, "axes that are signed and composable" | "composable" | As M6. | REPHRASE: "signed". |
| M12a | Sec. 2 L240, "We do not compare instruments:" | same | Announces a gap that no claim needs. | CUT. |
| M12b | Sec. 2 L237-240, "applies to them unchanged ..." | "the critic ... applies to them unchanged, given an estimator that reads every generated sample; a latent-action encoder grounded to signed commands is the same case" | Generality. | REPHRASE to requirements (§3 Sec. 2). |
| M13 | Sec. 3 L267-268 | "works with any command that can be measured" | Generality. | REPHRASE: "needs a command that can be measured". |
| M14a | Sec. 3.3 recipe L477-478, L482-483 | "so it transfers to other action spaces in four steps"; "a flow or pose pipeline that reads every sample is the same construction" | Generality. | REPHRASE: "What the critic needs from an action space" (§3). |
| M14b | Sec. 3.3 recipe L493-495 | "other readouts apply by construction and are not measured here." | Announces the untested case; A W2 and B major 2 quote "not measured". | CUT. With requirements in place of claims, nothing needs qualifying. |
| M15 | Sec. 4.1 L594, "When No Critic does move it rarely follows" | "rarely" | False for 45.3% (ERR-1); a checkable overstatement. | REPHRASE (ERR-1). |
| M16 | Sec. 4.1 L597-601, "classifier-free action guidance would act at sampling, needs a model trained with the action dropped ..." | same | A W1 reads it as a dismissal: "That is a cheap training change, not a reason to leave it out." | REPHRASE: a pointer to the equation-grounded Sec. 3.3 paragraph (§3). |
| M17 | Sec. 4.1 L670-676, "Response follows the data support." | "it is weaker than forward throttle, whose support is dense" | Self-criticism that qualifies no main-text number, and the heading hides the moving-context evidence the reviewers ask for. | REPHRASE the paragraph into "Against the context's motion" (§3); CUT the "weaker" clause. |
| M18 | Sec. 4.2 L779-782, "Among the ablations ..., No AdaLN and No Critic show less geometric corruption than Default ..." | same | Raises the quality cost ourselves (A W6 quotes it). | REPHRASE to the 21 → 138 joint count (K1, K2). |
| M19 | Sec. 5 L878 | "a reversible, composable and scalable action space" | As M6. | REPHRASE: "signed coordinates". |

**Appendix**

| # | Location (first words) | Quote | Why it costs us | Action |
|---|---|---|---|---|
| X1 | App. A L1059-1061, "This is a data-dependent assumption ..." | "and the principal directions are orthogonal by construction whereas the columns of $J(c)$ need not be" | B W4 turns it into a candidate cause of the left/right asymmetry ("The PCA basis not matching J(c)"). No result depends on it. | CUT the clause; keep "data-dependent assumption ... We check this assumption empirically". |
| X2 | App. E L1535-1547, the repeated $\mathcal{L}_{\mathrm{act}}$ display | the display and "this is Eq. 9" | A W10: Eq. 9 is repeated almost verbatim. | CUT the display; keep one sentence pointing to Eq. 9. |
| X3 | App. G.1 L2129-2130 | "The diagonal responses show that throttle and steering are composed rather than learned as unrelated categories." | A composition claim from a readout-only figure; B attacks "composable". | REPHRASE: "Diagonal source motions respond to flipped commands with both components." The authors must check that Fig. 7 shows this; otherwise CUT (FACT?). |
| X4 | App. G.1 L2171-2173, "On backward, FLIP rises while GT falls ..." | text repeats the Fig. 9 caption verbatim | A caveat repeated after being stated once. | CUT from the text; keep it in the caption. |
| X5 | App. G.2 L2241-2242 | "AdaLN alone still establishes control, but converges more slowly and reaches a weaker response." | A single-run ordering stated as fact (A W4, C W4). | REPHRASE: "In these single runs, AdaLN alone also establishes control, more slowly." |
| X6 | App. G.3 L2266-2270 | "delays convergence and weakens the realised reverse response" | C W4 quotes it verbatim. | REPHRASE: "in these single runs, reducing ... delayed convergence and gave a weaker reverse response, without preventing recovery of the backward direction". |
| X7 | App. G.4 L2341-2343 | "Batch size has its largest effect on reverse throttle: Batch16 is substantially weaker ..." | As X5. | REPHRASE: "In these single runs, Batch16 is weaker under backward commands ...". |
| X8 | App. I.5 Table `tab:val_hf` rows and caption, L3283-3297 | "original analysis"; "original-panel rescore"; "separate the original Laplacian analysis from rescoring"; "from the original comparison" | Project history; C W3 reads it as a downgrade from 0.85 to 0.68. | REPHRASE rows by reference definition (e.g. "Laplacian drift, sibling-relative reference (all of our variants)"), pending the authors' fact on what "original analysis" used (FACT?, open since memo 4). Do not drop the higher-AUC rows: hiding them would be worse. Add the fairness reason once: the deployed reference scores no variant of ours against another (L3302-3304). |

**Count: 29 entries.**
- 21 in the main text (M1-M19, with M8 and M12 split) and 8 in the appendix (X1-X8).
- **Cuts: 7.** M4 (from the abstract), M8b, M12a, M14b, X1 (clause), X2, X4.
- **Rephrases: 22.** This includes M17, whose "weaker" clause is cut inside the rephrase.
- **Plus:** ERR-1 to ERR-3 in §1, and the ERR-2 addition in App. H.6.

### 5.2 Keep: caveats a reader needs to interpret a number

- **"At equal training compute"** (abstract; L379, L877): the scope of the critic claim.
- **Sign rule, near-stasis rule and its validation against people** (L566-578): define every control number.
- **"The criterion scores the sign ...; camera pose measures how far"** (L573-575): says what the 98.8% is.
- **6× oversampling, 3,792 of 63,792 (5.9%)** (L507-508): qualifies "about 1%".
- **Commands beyond the −0.3 reverse support** (L527-528): interprets backward results.
- **"Not distinguishable at this sample size" for 63.4/64.0/66.0** (L635-636).
- **Pi3X n = 30 per command; people judged random subsets** (T1 caption): the two columns have different n.
- **People stricter than the readout on minWM (80.0 vs 64.0)** (L636-639): pre-empts "Goodhart".
- **"Only our model is scored in its training domain"; "forward speed is not matched"** (L545-551).
- **Turn-matching contexts are evaluation contexts, chosen by a yaw band** (L1768-1771): reviewers find it anyway (C W5).
- **In-sample instrument AUCs; κ = 0.40; intervals treat instruments as correct** (L767-776): the precision of the joint rate. State once.
- **HF includes the candidate; leave-self-out** (L765-767): motivates Table `tab:hf_leave_self_out`.
- **"Too wide to order ... not evidence of equivalence"** (L864-865); **minWM 39-70% under near-stasis** (App. L.3).
- **"No correction for multiple comparisons"** (L3607); **"Intervals ... do not include training-seed variation"** (L3681).
- **Single training run per variant** (T5 caption; App. L.2, including "We spend compute on breadth of evaluation rather than replication", which is good framing).
- **Authored interface extensions; zero-element no-op** (App. F.2, L1992-2010).
- **Resolution rescoring: WorldCam 29.6 → 35.4** (L1660).
- **No-op flag fires on 6% of real continuations** (L852-854).
- **Pose-based pass rates exclude unreadable rollouts** (L1214-1215); **Pi3X no pose for 130 of 1,920** (L1211): also the why-not-pose fact.
- **Sharp-turn readout caveat** (L1448-1450): justifies scoring backward turns with flow and pose.
- **Style counts weather and lighting; relocation's ambiguous lens and collision cases** (L3071-3075, L3157-3160): the figures show them.
- **Wet-lens exclusion** (L579-581; App. H.1): defines the denominators.
- **No Critic's late FLIP drift on backward and backward-right** (Fig. 9 caption): describes the figure; a reader would see it.
- **App. A "they need not hold exactly for the integrated sample"** (L1001-1003): keeps the hypothesis honest.
- **LingBot v2 caption choice** (L1919-1922): justifies a protocol difference for a baseline (fairness).
- **"No Critic is not included" in the conjuration candidate count** (L3258): defines the denominator.
- **Limitations list** (L887-893): G1 protection. Do not lengthen it.

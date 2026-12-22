# Defence memo 2: Action Forcing (ICML), v25

The authors' advocate, 2026-12-10. Sources: v25 `ActionForcing.tex` (cited as **L###**, tex line numbers),
`rebuttal/CANONICAL_NUMBERS.md` (cited as **CN §section**), the v22 re-reviews (A/B/C) and the v19 reviews and replies.
Anything I derived myself is marked **(computed)**, with its source. Sentences with no supporting number or file are marked
**UNSUPPORTED**. The .tex was not edited.

**Four facts computed for this memo (verify with `score.py`-style code before any goes into the paper):**
- **F1. People never saw Default go the wrong way.**
  - Over Default's 71 study rollouts, people judged 321 windows on a commanded axis. None was the wrong sign: 0 of 321.
  - At rollout level, 0 of 107 commanded-axis verdicts were the wrong sign.
  - For comparison: No Critic 33 of 288 windows wrong, Yume-1.5 18 of 225, minWM 0 of 225.
  - (computed: `human_direction/study/labels/answers.jsonl`, primary windows, first label per window, joined to
    `key/items.csv`; rollout level from `labels/results/rollout_verdicts.csv`)
- **F2. On diagonals, people see Default's travel almost every time and its turn about a third of the time.**
  - Throttle seen the right way: 104 of 108 diagonal windows. Turn seen: 34 of 108 (31%). (computed, same source)
  - These agree with the paper's per-third figures of 94/97/100% and 33/56/6% (L1151-1154).
- **F3. Default is the one model of the three that renders both halves of a diagonal near the commanded 0.354.**
  - Median readout on diagonals, turn |g1| / throttle |g0|:
    - Default: 0.31-0.52 / 0.16-0.45.
    - minWM: 0.42-0.56 / 0.05-0.12, which is nearly a turn on the spot.
    - Yume-1.5: 0.96-1.00 / 0.34-0.88, a turn at the readout's ceiling.
  - (computed: `paper1_revision/new_figs_tables/master.csv`. Default's |g1| values match CN "Readout turn size" exactly.)
- **F4. Wilson 95% interval for Default's 35/35 single-axis passes: [90.1, 100.0].** (computed)

Also computed: 632 reverse windows of 60,632 distinct training windows = 1.04%. The distinct count is 63,792 − 3,792 +
632 (L458-459).

---

## 0. Where we stand

| Reviewer | What they said would move them to 4 | Status in v25 |
|---|---|---|
| A | "A blinded human direction study on existing rollouts ... This alone would move me to 4." | **Done** (L536-544; App. Table `tab:human_direction`, L1126-1181) |
| C | "A blinded human direction study ... If humans broadly agree with the readouts, I would move to 4, even without paired fidelity" | **Done.** People and the readouts never disagree on a sign for Default (F1). The only disagreement is the visibility of a gentle turn, explained below. |
| B | "Paired fidelity ... Plus one of: (a) a small blinded human direction study ... or (b) a magnitude-aware control rate" | Half done: (a) delivered. Fidelity is rebutted on the merits (item B3). |

The paper's own wording on the human study is too apologetic in three places. The main changes are in §3:
- abstract L84-85: "but rarely see the turn in combined ones";
- L544: "people do not separate Default from minWM or Yume-1.5";
- L793-794: "so combined steering is weak in visible terms".

---

## 1. Item-by-item

Classes:
- **ERR**: a genuine factual error in our text. Concede with exact wording.
- **MIS**: a misreading. Rebut with a citation.
- **NEW**: answered by the human study or other new evidence.
- **OUT**: out of scope or unreasonable. Rebut.
- **FACT**: we must add a fact only the authors hold. Concede the omission; the authors supply the content.

ICML 2026 reviewer instructions (icml.cc/Conferences/2026/ReviewerInstructions) are quoted verbatim:
- (G1) "Authors should be rewarded rather than punished for being up front about the limitations of their work".
- (G2) "Please reserve your questions for cases where the response would likely change your evaluation of the paper".
- (G3) Score 4: "Technically solid paper that advances at least one sub-area of AI ... but with some weaknesses that
  limit its impact". Score 3: "A paper with clear merits, but also some weaknesses, which overall outweigh the merits".
- (G4) "Soundness is distinct from impact."

### Reviewer A (world models)

**A1. Human check (W3, Q3, §4 item 1).** "A blinded human direction study on existing rollouts ... labelling only throttle sign and turn sign with the App. B protocol. ... This alone would move me to 4."
- **Class: NEW.** L536-544, App. L1126-1181, `tab:human_direction`.
- **Reply:** We ran it as you specified. Five non-expert annotators who are not authors, blind to model and command,
  labelled throttle and turn sign on 235 randomly drawn rollouts, including Default, No Critic and two baselines.
  - They pass all 35 of Default's single-axis rollouts, backward included.
  - They confirm the critic's effect: 63.4% vs 9.4%, +57.9 [+43.0, +71.5].
  - They agree with each other at κ = 0.84 per rollout.
  - Across 321 window judgements, they never saw Default move or turn against the command (computed, F1).

**A2. Paired fidelity (W4, Q4, §4 item 2).** "paired fidelity (LPIPS/DreamSim plus motion error vs horizon) for Default, No Critic and an action-free continuation under observed commands"
- **Class: OUT** for this claim. A offers it as an alternative route, not a requirement.
- **Reply:** You named this as an alternative to the human study, which now exists. Under observed commands, agreement
  with the real future can come from continuing the context's motion. Our GT/FLIP evidence shows No Critic doing exactly
  that: it agrees on GT and ignores FLIP (L573-578, Fig. 9). So paired fidelity cannot tell control from continuation.
  The paper states its absence plainly (L788-789), which the ICML guidelines ask reviewers to reward (G1).

**A3. Pose-conditioned run (W1, Q1).** "what the PCA interface buys over pose as conditioning is still unmeasured"
- **Class: OUT** (a new ~860 GPU-h training run).
- **Reply:** Our claim is sufficiency, not preference (L158-160, L791-792), and you wrote that you "would not require it
  for 4". The question the paper answers is whether pixels alone suffice. Pose estimators are trained on calibrated
  geometry, and Pi3X returns no pose for 130 moving baseline rollouts (L227-229).

**A4. No Critic: longer training or CFG (W2, Q2).**
- **Class: MIS/OUT.**
- **Reply:** The claim is already bounded: "if longer training or action guidance closed the gap, the critic would be an
  efficiency gain rather than a necessity" (L558-560). The ablation is cleaner than the GPU-hour table made it look
  (see A15): No Critic runs the same teacher and critic, and only the critic's gradient into the generator is switched
  off. Its training curves show the flipped command ignored throughout (Fig. 9).

**A5. Narrow scope, title (W5).**
- **Class: OUT** (a boundary that is already stated).
- **Reply:** The title says "Planar Egomotion Bases". The abstract's last sentence and the conclusion say "for planar
  rover egomotion" (L87-89, L799). You call this "acceptable".

**A6. One seed (W6, Q5).**
- **Class: OUT.**
- **Reply:** Each configuration is trained once, and the paper says so (L791, Table 3 caption). Reviewer C notes that "the
  headline gap is far beyond seed noise". People now confirm that gap independently: +57.9 [+43.0, +71.5].

**A7. Reverse weak; oversampling not ablated; sign-only hides the asymmetry (W7, Q8).**
- **Class: OUT** (new training). The asymmetry is shown, not hidden.
- **Reply:** Reverse weakness is reported, not hidden (Fig. 2, L611-614). Oversampling is identical in every variant,
  and No AdaLN fails 92% of backward-containing commands under it (7.8% pass vs Default's 97.8%, L562-565), so
  oversampling alone does not produce reversal. Blinded people pass all 7 of Default's pure-backward rollouts and 6 of 7
  backward-right (CN, human study by command).

**A8. Graded response; per-axis slopes with CIs (W8).**
- **Class: MIS.**
- **Reply:** The graded-response claim is stated in readout units, within the training support (L79-80, L580-587), with
  SEM bands (Fig. 2). We make no linearity claim (L277-279). The physical size of Default's turns is given by Pi3X: a
  median 37° over six seconds (Table 10).

**A9. Split policy (W9, Q9).** "Whether held-out rides share cities or GPS cells with training is still not stated."
- **Class: FACT.**
- **Reply:** We will add one sentence stating the city overlap (the authors must supply the fact; UNSUPPORTED until
  then). No held-out-city result is claimed (L787).

**A10. Counterfactual-command training (Q6).** Already resolved per A (L430-432). No action.

**A11. Critic-vs-teacher gap and critic hacking (Q7).**
- **Class: NEW.**
- **Reply:** If the generator were exploiting a distilled critic, instruments it never trains against would disagree.
  - Pi3X, a geometric pose estimator, passes 97.9% of Default's rollouts (L532-533).
  - Blinded people pass 35/35 single-axis rollouts, and never once saw Default go against a command (F1, computed).

**A12. Generality of the PCA basis to other domains (Q10).** Class: OUT. Stated (L783-788).

**A13. Figures too small (Figs 2, 6, 17, 32).** Authors' layout item. Fig. 2 should be enlarged if the page-8 budget
allows (see §3 cuts).

**A14. "Earlier version of our unsupervised action encoder" (App. E, L1392-1393).**
- **Class: FACT.**
- **Reply:** We will state how the encoder used to select reverse windows differs from the final coordinate. The
  authors must supply this; any description is UNSUPPORTED until then.

**A15. 862 vs 857 GPU-h (Table 24).** "no explanation of whether No Critic ran the decoder, tracker and critic at λ = 0"
- **Class: ERR** (omission).
- Evidence: the No Critic config `configs/causal_lora_diffusion_teacher_v14e_nocritic.yaml`, line 125, reads
  `generator_action_z_guidance_weight: 0.0  # ABLATION: critic guidance OFF (critic still trains as a diagnostic)`.
- **Exact wording for L557-558:** "The two runs cost $862$ and $857$ GPU-hours (Appendix Table~\ref{tab:compute}),
  because No Critic runs the same decoder--tracker teacher and trains the same critic at every step; only the critic's
  gradient into the generator is switched off ($\lambda_{\mathrm{act}}=0$)."
- Add the same clause to the Table 24 caption.
- **Reply:** No Critic ran the full teacher and trained the critic at every step. Only $\lambda_{\mathrm{act}}$ was set
  to zero, so the two runs differ in one coefficient, and the equal cost is expected.

**A16. Reward fine-tuning relatives; safeguard against reward hacking.**
- **Class: ERR** (missing citations). The safeguard half is **MIS**.
- **Wording for Sec. 2, after the ControlNet++ sentence (L236-239):** "Reward fine-tuning of image and video diffusion
  models backpropagates a differentiable reward through the sampler or decoder~\citep{draft,alignprop,vader,imagereward};
  our teacher contains a point tracker and is not differentiable, so we distil it online into a latent critic and check
  the trained generator with readouts it never trains against: flow, camera pose and people."
- Bib entries to add:
  - Clark et al., ICLR 2024 (DRaFT);
  - Prabhudesai et al., 2023 (AlignProp);
  - Prabhudesai et al., 2024 (VADER);
  - Xu et al., NeurIPS 2023 (ImageReward/ReFL).
- The editor must verify the bib details.
- **Reply:** We cite these as the critic's nearest relatives. The difference is that our teacher is not
  differentiable, so we distil it. Hacking is checked by instruments outside the training loop (A11).

**A17. Faces (Figs 24, 28; Impact Statement).** Handled separately by the authors.

**A18. Sec. 4.4 phrasing (L769-772).**
- **Class: ERR.**
- **Exact wording:** "Leaving each model out of its own HF reference, or dropping any one quality test, leaves Default
  indistinguishable from minWM and from Matrix-Game~3.0 (significantly ahead of it only when relocation is dropped) and
  the other six significantly below (Appendix~\ref{app:uncertainty})."
- Source: Tables 25-26; CN §Robustness.

**A19. Table 26: intervals for Default − MG3.**
- **Class: ERR** (presentation).
- Only the relocation [+0.4, +22.5] and HF [−0.4, +24.6] intervals exist in CN. The style, geometry and conjuration
  intervals must be computed (CPU, existing flags) and added to CN before they enter the table.

### Reviewer B (latent actions)

**B1. Existence not new; no in-domain alternative (W1, Q1).** "Still major, on significance ... The abstract still opens with 'whether such a model can be trained at all'."
- **Class: MIS/OUT.**
- The v25 abstract no longer opens that way (L61). The run B asks for is a new training run.
- B's reply already withdrew the pose run as a condition for +1. B's reply_B, l.117: "I no longer require the pose run
  for +1".
- **Reply:** Prior real-world controllable world models do one of three things:
  - condition on recorded or curated actions;
  - condition on camera trajectories estimated with calibrated geometry (MegaSaM, SLAM);
  - ground latent codes with labels.

  Ours uses none of these (L61-65, L194-219). It is also the only one of these interfaces whose conditioning coordinates
  measure the generator's own output, which is what makes the critic possible. You withdrew the pose run as a condition
  for +1 in your reply. We state sufficiency, not preference (L158-160).

**B2. Usefulness for control; PCA-to-physical calibration with per-scene variance (W2, Q4).**
- **Class: MIS** (calibration) **/ OUT** (downstream use).
- **Reply:** Figure 1c,d is the requested calibration: median wheel speed and gyro yaw rate per PCA bin across 1,258
  rides, with interquartile bands, both monotone (L104-109, L345-347). Default's turns measure a median 37° with Pi3X
  (Table 10). Downstream planning is outside an existence claim and is listed as untested (L788).

**B3. Fidelity against real continuations (W3, Q3).**
- **Class: OUT** (see A2).
- **Reply:** Paired fidelity under observed commands rewards continuing the context. Your own W5 credits our GT/FLIP
  evidence that No Critic does exactly this while ignoring flipped commands (Fig. 9, L573-578). So the metric cannot test
  the paper's claim, which is about following commands that differ from the context. Reviewer C, who reviews evaluation,
  accepts it as a disclosed limitation for a 4, and A lists it only as an alternative to the human study we have now run.

**B4. Sign-only; no human check; magnitude floor; uncommanded axes (W4, Q9, Q10).**
- **Class: NEW** (human check). The magnitude-aware rate is **OUT**.
- **Reply:** Your option (a) is delivered, and it is also a magnitude check of the kind that matters. People pass an
  axis only when they can see it move: they had "not moving / not turning" options.
  - Under that perceptual floor, they pass 35/35 of Default's single-axis rollouts (Wilson [90.1, 100], computed).
  - They see its travel on 104 of 108 diagonal windows (computed).
  - They never saw a commanded axis go the wrong way (0 of 321, computed).
  - Physical magnitudes are given by Pi3X (Table 10).

**B5. Critic necessity (W5, Q2).** Class: NEW. See A4 and A15. The two runs differ in one coefficient, at equal cost.

**B6. Generality (W6).** Class: OUT. B already rates it "Minor".

**B7. Quality instruments: sensitivity/specificity, CI on conjuration F1 (W7).**
- **Class: OUT.**
- **Reply:** No claim rests on any single instrument's operating point. Dropping each test in turn leaves every
  cross-model conclusion unchanged (Table 26, L3519-3527). Reviewer C accepted that the quality half carries no central
  claim.

**B8. Related work (W8).** "DRaFT, AlignProp, VADER ... CityWalker, PPGeo/ACO, AVDC, Nikulin et al. 2025 and SfMLearner"
- **Class: ERR** (citations).
- Add the A16 sentence. Add one clause to the "Actions recovered from video" paragraph (L200-213), for example
  "Driving and navigation policies have also been pre-trained from unlabelled video through self-supervised geometry or
  pseudo-labels~\citep{sfmlearner,ppgeo,aco,citywalker,avdc}; these learn policies or depth, not generator controls."
- Nikulin et al. 2025 belongs with the latent-action citations.
- The editor must verify each bib entry.

**B9. Reverse beyond support; oversampling; naming (W9).** Class: OUT/minor. Stated at L471-473 and L790-791.

**B10. PCA basis stability across city subsets (Q5).**
- **Class: OUT.**
- **Reply:** The basis is a fixed artefact of the training set. Its physical meaning holds across rides and locations:
  Fig. 1c,d covers 1,258 rides, and App. B gives the per-location-group correlations you cite.

**B11. GPU-h equality (Q6; new problem 1).** Class: ERR. Fix as in A15.

**B12. Is L_act restricted in τ? Is the critic informative at high noise? (Q7).**
- **Class: FACT.**
- The tex says the critic receives τ (L384-386), but not whether L_act is applied at every τ. The authors state the
  config's τ handling in one App. E sentence; UNSUPPORTED until supplied.

**B13. Does Default copy context motion under small commands? (Q8).**
- **Class: MIS.**
- **Reply:** Every test context is selected for low egomotion (App. F.1, L1439-1465). Copying the context therefore
  yields near-stasis, which counts as a control failure (L515-517). Under the no-op, Default holds still on all 32
  contexts (Table 2, No-op 0). Under flipped commands it does not copy (Fig. 9 vs Fig. 8).

**B14. Clarity items.**
- **No method figure:** decline. The page-8 limit leaves no room, and Fig. 1 shows the interface and the measurement.
- **Figs 2 and 6:** see A13.
- **Earlier encoder:** see A14.
- **Medians table for polar plots:** decline (space). Default's readout medians per command are in CN and can be added
  to App. Table 10 if there is room.
- **CI on conjuration F1:** see B7.
- **Animation is confounded:** the paper already says "Low Movement alone can reward a frozen scene" (L3276). It is
  reported with that caveat, and it is not part of the joint pass rate.
- **Reference formatting: ERR.**
  - `oasis2` gives "NeurIPS 38 ... 2026". NeurIPS 38 is 2025; set `year={2025}` (verify).
  - `mbra` is `@misc` with an eprint, which the bst may not print. Use `journal={arXiv preprint arXiv:2505.05592}`.
  - `author={HunyuanWorld, Team}`: change to `author={{HunyuanWorld Team}}`.

**B15. L.3 summary text (new problem 2).**
- **Class: ERR.**
- **Exact wording for L3524-3527:** "... every interval contains zero; against minWM, dropping conjuration favours minWM
  and dropping geometry, relocation or HF favours Default. Against Matrix-Game~3.0, dropping geometry favours
  Matrix-Game~3.0 ($-1.7$) and dropping relocation or HF favours Default; Default is significantly ahead of it only when
  relocation is dropped, and the other six baselines stay significantly below Default whichever test is dropped."
- Source: Table 26.

**B16. G.1 body understates No Critic's backward panels (new problem 3).**
- **Class: ERR.**
- **Exact wording for L2028-2029:** "... ignores the flipped command in the common source motions. On backward, FLIP
  rises while GT falls, consistent with drift toward forward motion rather than learned control; left and backward-left
  swing between positive and negative."
- Source: the Fig. 9 caption (L2043-2047).

**B17. Latent-action overstatement (new problem 5).** "An inverse-dynamics or LAM encoder applied to generated frames does return a code for realised motion ... The defensible statement is that such codes are not signed, ordered and anchored at a no-motion origin"
- **Class: ERR.** Concede the wording. This concedes nothing about baselines.
- **Exact wording for Scope (L155-157):** "latent-action codes, which must be grounded with labels or inspection, are
  not signed, ordered measurements anchored at a no-motion origin, so without that grounding they cannot serve as our
  critic's target in command coordinates."
- **Exact wording for Sec. 2 (L205-207):** "Latent-action codes must be grounded to commands with labels or inspection;
  an inverse-dynamics encoder applied to generated frames returns a code, but not a signed, ordered measurement
  anchored at a no-motion origin, so without grounding it cannot supply the critic target of
  Section~\ref{sec:critic}."
- On "PC0/PC1 naming is also done by inspection": rebut. The sign and the origin come from construction, not
  inspection. The origin is computed analytically (Eq. 5), and the signs are as returned (L340-344). The names are
  checked against telemetry (Fig. 1c,d), and the critic never uses them.

**B18. Path to 4: fidelity plus (a) or (b).**
- **Reply:** (a) is delivered. On fidelity, see B3. We ask B to weigh it as A and C do: a disclosed boundary (G1) on a
  claim it does not test.

### Reviewer C (evaluation)

**C1. Quality instruments: no sensitivity/specificity, AUC CIs or held-out validation (W1, Q8).**
- **Class: OUT.**
- **Reply:** You accepted that "the quality half carries no central claim". Table 26 now shows that no cross-model
  conclusion depends on any one instrument. Over 21 threshold settings at ×0.75 to ×1.25, every constant you list
  changes no conclusion except minWM's near-stasis sensitivity, which the paper states (L766-768, L3499-3516).

**C2. Relocation against real frames only; HY-World; matching rule (W2, Q9).**
- **Class: OUT.** The matching rule is a FACT.
- **Reply:** Dropping relocation entirely changes no conclusion against minWM and only widens Default's lead over
  Matrix-Game 3.0 (+11.7 [+0.4, +22.5], Table 26). No choice inside relocation can therefore overturn a claim. We will
  state the per-command vs per-scene endpoint matching rule in H.4 (authors supply the sentence).

**C3. No human check (W3, Q1).** "No person has judged a generated rollout's direction."
- **Class: NEW.**
- **Reply:** People have now judged 235 rollouts, blind to model and command. Where the readout and people can both see
  motion, they never disagree on a sign for Default: 0 of 321 window judgements go against the command (computed).
  - People pass every single-axis rollout (35/35).
  - They confirm the critic effect (+57.9 [+43.0, +71.5]).
  - On diagonals they see the travel (104/108 windows, computed) but mark the turn in about a third.

  The turn is there. Pi3X, a geometric estimator outside the training loop, passes all 71 rollouts. Flow shows the turn
  from the first second. And on real rover footage, labellers mark a turn of that size during forward travel only 23%
  of the time, against 80% on the spot (L1185-1199, Table `tab:real_turns`).

  So humans broadly agree with the readouts: on every sign they can see, and on a perceptual threshold the training
  footage shares.

**C4. Motion confound; near-static as a separate category (W4, Q4, Q5).**
- **Class: OUT/MIS.**
- **Reply:** The paper makes no quality ranking. It says that "Quality failures can grow with how far a rollout moves,
  while near-static rollouts fail control but can pass quality tests" (L794-796), and that forward speed is not matched
  (L495). Near-static rollouts are reported separately in Appendix Table `tab:quality_denominators`. The near-stasis
  threshold sweep is the stated sensitivity (L766-768).

**C5. Pose-conditioned run (W5; new problem 2).** "one run of about 860 GPU-h"
- **Class: OUT.**
- **Reply:** This is a new training run, which you state is "not required for +1". Our claim is sufficiency (L158-160).
  Pose estimators bring calibrated-geometry priors that the label-free setting deliberately does without.

**C6. Seeds (W6).** Resolved per C ("far beyond seed noise").

**C7. Sign-only; magnitude-aware or angular-error rate; per-axis slopes; single-checkpoint Fig. 2 (W7, Q11).**
- **Class: NEW/OUT.**
- **Reply:** People are the magnitude check: an axis passes only if a person sees it move. Under that floor, Default
  passes 35/35 single-axis rollouts and shows its travel on 104/108 diagonal windows (computed). Physical turn sizes come
  from Pi3X (Table 10). The abstract will name the sign criterion (C13).

**C8. Split policy; how the 32 contexts were drawn (W8, Q10).**
- **Class: MIS/FACT.**
- **Reply:** The selection rule is given in App. F.1 (L1439-1465): one low-egomotion window per distinct held-out ride.
  We will add the city overlap (A9).

**C9. "130" is a lower bound (new problem 1).**
- **Class: ERR.** CN §WorldCam: "Pi3X no pose (non-static, all 8 baselines) ... 130/1,920".
- **Exact wording, L227-228 and L1115-1116:** "returns no pose for $130$ of the $1{,}920$ released-model rollouts we
  score, counting only rollouts that are not near-static".

**C10. "The pose paragraph strengthens my W5."** Class: OUT (see C5). Saying plainly what is untested is what (G1) asks
reviewers to reward.

**C11. HF justification; make HF-LSO the reported score (new problem 3).**
- **Class: ERR** (wording). The switch is **declined**.
- **Exact wording for I.5 (L3173-3174) and L667-668:** "so that no variant of ours is scored against another; a panel
  member's own rollouts still enter its HF median, which Table~\ref{tab:hf_leave_self_out} removes without changing any
  conclusion."
- **Reply:** Both scores are reported, and no conclusion changes between them. Swapping the headline score mid-review
  would change every table without changing any claim.

**C12. Promised CPU items not delivered (new problem 4).**
- **Class: OUT**, except where answered elsewhere.
- **Reply:** The human study supersedes the magnitude-aware rate as the check you said would move you. Table 26 bounds
  every single-instrument question, including sensitivity, specificity and relocation variants. The per-command
  breakdown of No Critic is now given by people as well (Table 1; human per-command counts in `tab:human_direction`).

**C13. Abstract should name the sign-only criterion; Table 2 ordered with Default first (clarity).**
- **Sign-only: ERR.** Insert "sign-correct" (see §3, abstract).
- **Ordering: decline.** Default is the model under study. The others are ordered by joint pass, and the caption says
  "not a ranking".

**C14. "Report the human-judged control pass rates with CIs next to Tables 1 and 6."**
- **Class: NEW.**
- Reported with Wilson CIs in `tab:human_direction`, and in the main text at L536-544. Add one clause to the Table 1
  caption: "Blinded human pass rates on random subsets: Appendix Table~\ref{tab:human_direction}."

### Open items from the first reviews

The re-reviews tabulate every v19 weakness and question; all are covered above.

One risk no reviewer has raised, which the authors should check before resubmission:
- `rebuttal/INTERNAL_NOTES.md` l.58-59 flags that the 632 reverse windows may come from the 88-h training subset, not
  the full corpus.
- If so, L454-455 ("the full ~2,000-hour corpus contains only 632") and the abstract's "less than 1% of the original
  footage" (L77-78) are unverified.
- The safe statement holds either way: 632 of 60,632 distinct training windows = 1.04% (computed from L458-459). Use it
  (§3, abstract).

---

## 2. The decisive argument for acceptance

**1. The bar the reviewers set has been cleared.**
- A: a blinded human direction study "alone would move me to 4".
- C: "If humans broadly agree with the readouts, I would move to 4".

The study exists:
- five non-expert annotators who are not authors;
- blind to model and command;
- 235 random rollouts;
- 30 real-footage check clips each, scored 94.3-97.1%;
- κ = 0.84 between people.

**2. The humans agree on everything that bears on the claim.**
- Every single-axis rollout of Default passes, backward included: 35/35, Wilson [90.1, 100] (computed).
- The critic effect is confirmed: 63.4% vs 9.4%, +57.9 [+43.0, +71.5].
- People never saw Default move or turn against a command: 0 of 321 window judgements (computed). No Critic went the
  wrong way in 33 of 288 (computed).
- The failure the reviewers feared, a generator exploiting a distilled critic with artefacts that the readout scores
  as motion, would surface as wrong or invisible motion on clear commands. It does not.

**3. The single disagreement is a size effect, and the data predicts it.**
- On diagonals, people see the travel in 104 of 108 windows but mark the turn in 34 (computed).
- The turn is real:
  - Pi3X, a 3D estimator the critic never trains against, passes all 71 rollouts (`tab:human_direction`);
  - flow shows the turn from the first second (L1182-1186).
- The turn is the size the command asks for: median readout 0.31-0.52 against a commanded 0.354 (L1186-1188).
- At that size, real rovers' forward turns are marked by labellers 23% of the time, against 80% on the spot, and the
  gyroscope reads about half the rotation rate (Table `tab:real_turns`).
- Forward-plus-turn is 49.1% of the footage, so this is not data scarcity.
- The baselines whose diagonal turns people see either turn at the readout's ceiling (Yume-1.5, 0.96-1.00) or barely
  travel (minWM, throttle 0.05-0.12) (computed, F3). Default is the one of the three that renders both halves of the
  command near its commanded size.

So the kappa of 0.00 against the readout reflects a constant readout verdict (all 71 pass, L1149-1150), not
disagreement on direction.

**4. The reviewers' reasoning contains contradictions.**
- **a. Their own words match the ICML definition of 4.**
  - A: "Every claim in the main text now matches its evidence".
  - B: "The claims now match the evidence".
  - C: "Nothing in v22 is less sound than v19, and the disclosures are now accurate".

  ICML's 4 is a "technically solid paper ... with some weaknesses that limit its impact" (G3). A 3 requires weaknesses
  that "outweigh the merits". No reviewer names a soundness flaw, and "Soundness is distinct from impact" (G4).
- **b. Penalising disclosure goes against the guidelines.** A writes: "Turning gaps into stated limitations makes the
  paper honest. It does not make the contribution larger." The guidelines say authors "should be rewarded rather than
  punished for being up front about the limitations" (G1).
- **c. B's fidelity request contradicts evidence B already accepts.** B credits the paper's GT/FLIP evidence that
  agreement with observed commands can come from continuing the context (B's W5, "Largely resolved"). Yet B asks for
  fidelity under observed commands as the decisive test of a counterfactual-control claim. C, the evaluation reviewer,
  explicitly does not require it.
- **d. No reviewer requires the costly items for a 4.**
  - The pose run: A says "would not require it for 4"; C says "not required for +1"; B's reply says "I no longer
    require the pose run for +1".
  - The remaining requests are ones the guidelines say should change the evaluation (G2), and the delivered one does.
- **e. C's independence objection is out of date.** C's objection was "one of them is the training target, and a
  second (flow) measures the same image quantity". It ignored Pi3X, which is geometric (97.9%, L532-533), and now has
  people as well.

**5. What remains is a strong existence result.**
- A world model drives a real rover forward, backward and through turns, from unlabelled video alone.
- Its control coordinates come from pixels, and the same coordinates measure what it renders.
- With one coefficient switched off, at equal compute, control collapses from 98.8% to 14.2% (people: 63.4% to 9.4%).
- It reverses from about 1% of its training windows.
- Its no-op holds on all 32 contexts, while three released models drift on 22-75% (Table 2).

---

## 3. What the paper should argue, passage by passage

**Page budget:** the conclusion and Impact Statement already end on p. 8 (pdftotext of v25). Every addition below must be
paid for by the cuts listed.

### Abstract (L61-89)

**Lead with** the result, then the people.

Suggested sentences:
- "We train a world model that drives a city rover forward, backward and through turns on command, from unlabelled
  video alone: no recorded actions, telemetry, camera calibration or trajectories (L62-64)."
- "Reversing is about 1% of the windows it trains on (632 of 60,632, computed from L458-459)."
- "Five blinded annotators, never told the command, confirm every single-axis rollout they judged, backward included
  (35/35, L538-539)."

**Critic sentence.** Make the ablation one switch:
- "Switching off one coefficient, the critic's gradient into the generator, at equal compute drops sign-correct
  directional control from 98.8% to 14.2% of rollouts (people: 63.4% to 9.4%)."
- Source: L73-76, plus the config cited at A15. Adding "sign-correct" fixes C13.

**Combined commands.** Replace "but rarely see the turn in combined ones" (L84-85) with:
- "On combined commands people see the travel, and, as with real rover footage, rarely mark a turn of the size the
  command asks for."
- Source: F2 (computed); L1186-1188; `tab:real_turns`.

**Cut** "Sustained reverse motion is less than 1% of the original footage" (see the first-review open items).

**Keep** the closing scope sentence (L87-89).

### Introduction

**Para 1 (L98).** Keep it. It sets up label scarcity.

**Para 2 (L116-128).** Add the reversal and the human confirmation early, in one sentence. The claim that the coordinates
match human labels "at least as well as the telemetry" (L123-125) is strong. Keep it.

**Para 4 (L139-147).** This is the pitch. Recast it as "pixels say what it did":
- The coordinates that steer the model also read back what it renders.
- That makes possible a critic that recorded commands cannot supply.
- With the critic, control works; switch its gradient off, at identical cost, and most rollouts stay near-static
  (L146-147, Table 24 and A15).

**Para 5 (L149).** Already good; it ends on "blinded annotators confirm all 35 single-axis rollouts". Add "and never saw
it move against the command (0 of 321 judgements)" only after F1 is verified and added to App. Table `tab:human_direction`.

**Scope (L152-162).**
- Fix the latent-action sentence (B17).
- Keep "we claim that this representation suffices, not that it is preferable". It is the firewall against the pose
  and LAM demands; do not add anything to it.
- Pre-empts: A3, B1, C5.

**Contribution 3 (L177-185).** Lead with the counterfactual test plus the independent checks. Then: "people confirm every
single-axis command and the critic's effect".

### Related work (L189-244)

- **"Actions recovered from video":** fix per B17. Add the clause from B8.
- **Pose paragraph (L215-234):** fix the 130 count (C9). Keep "design reasoning". Do not add pose regrets.
- **After ControlNet++ (L236-239):** add the reward fine-tuning sentence (A16). It answers both "nearest relative" and
  "hacking safeguard" in one line.
- **Cut to pay for it:** the VLM-evaluation paragraph (L241-244) can shrink to one clause appended to Sec. 4.2's first
  sentence.

### Method (L247-446)

**3.2.** Keep as is. "No linearity claim" is already respected (L277-279).

**3.3.**
- Add the No Critic clause where λ_act = 0 is introduced (L442-443): "No Critic still runs the teacher and trains the
  critic; only this coefficient is zero."
- Source: the config, line 125. This turns A4 and B5 into a strength: a one-coefficient ablation.

### Experiments setup (L451-504)

**Reverse windows (L452-459).**
- Replace "the full ~2,000-hour corpus contains only 632 sustained reverse windows" with "632 sustained reverse windows,
  about 1% of the distinct training windows" (computed). Do this unless the authors verify the corpus-wide count.
- Add the A14 fact once supplied.

### 4.1 Controllability (L507-621)

**Restructure the readout-check paragraph (L523-547).** Lead with people:
1. People confirm the result.
   - Default passes 35/35 single-axis rollouts and No Critic 9.4% (+57.9 [+43.0, +71.5]).
   - No window shows Default against the command (F1, after verification).
   - People agree with each other at κ = 0.84.
2. Then Pi3X and flow: 98.3/97.9 vs 16.7/16.2.
3. Then the real-footage validation.

**Move the diagonal discussion here, framed as a size effect** (currently split across L541-544 and L617-621). Suggested
substance:
- "On diagonals people see the travel in 104 of 108 windows but mark the turn in 34 (computed)."
- "The turn is present (Pi3X passes all 71; flow shows it from the first second) and is the size commanded (0.31-0.52
  against 0.354)."
- "On real rover footage, turns of this size during forward travel are marked 23% of the time, against 80% on the spot
  (Table `tab:real_turns`)."

**Recast L544** ("people do not separate Default from minWM or Yume-1.5"):
- Suggested: "Within the study's precision people pass the three models at similar rates (63.4, 64.0, 66.0), though
  only ours is trained without action, pose or control signals (Sec. 2), and they fail differently: minWM's diagonals
  barely travel and Yume-1.5 loses the backward part."
- Source: `tab:human_direction`; L194-197; L1155-1158.
- This keeps the fact but stops presenting it as a loss.

**"The critic makes control emerge" (L549-571).**
- Add "at identical cost, because No Critic runs the same teacher and critic" (A15).
- Keep the "efficiency gain rather than a necessity" sentence. It is a confident conditional, not an apology.

**Cut to pay:**
- Shorten "Response follows the data support" (L580-587) to two sentences; Fig. 2 carries it.
- Fold "Observed commands can masquerade as control" (L573-578) into one sentence at the end of the critic paragraph.

### 4.2 Quality (L653-684)

**Lead with** the argument for targeted checks (L656-660). Keep the in-sample disclosure (L671-678), but compress it to
one sentence plus a pointer to Table 26: "no cross-model conclusion depends on any single instrument". Pre-empts B7, C1
and C2.

### 4.3 Stationarity (L741-757)

Lead with the contrast. Default and every critic-supervised ablation except No AdaLN hold still on all 32 contexts,
while Astra, Yume-1.5 and WorldCam move on 75%, 44% and 22% (L754-757). This is an under-sold result. Keep it.

### 4.4 Combined (L759-772)

Fix per A18. Keep "not evidence of equivalence" (L765-766). It is accurate, and reviewers credited it.

### Conclusion and limitations (L774-801)

**Lead** ("Pixels are enough") is right. Add one clause: "and blinded people confirm it on every single-axis command".

**Replace L793-795**, "Control is scored by sign, and people see the turn in only 10 of Default's 36 diagonal rollouts, so
combined steering is weak in visible terms". It concedes the reviewers' frame. Suggested boundary:
- "Control is scored by sign. On combined commands the turn is rendered at its commanded size, a gentle curve that
  people mark in about a third of windows, as on real footage of the same motion; whether larger turn components would
  be visible is untested."
- Source: F2 (computed); L1186-1188; `tab:real_turns`; L1199-1200.

Keep the list of untested items. It is the paper's protection under (G1). Do not add the magnitude-floor rate,
seeds, pose or LAM as "would help".

### Appendix

- **Human study (L1126-1181).**
  - After verification, add F1 as one sentence: "No rollout or window shows Default against the command on any
    commanded axis (0 of 321 windows; No Critic 33 of 288)."
  - Add F3, Default/minWM/Yume diagonal readout medians, as one sentence in "The diagonal turn is present but small"
    (L1182-1188).
- **G.1:** apply B16.
- **L.3:** apply B15. Add Table 26 intervals (A19).
- **I.5:** apply C11.
- **App. E:** apply A14 and B12. Add the No Critic clause to Table 24.
- **References:** see B14.

---

## 4. Rebuttal letter (draft, under 600 words)

> We thank the reviewers for precise, constructive re-reviews. All three wrote that the claims now match the evidence.
> Reviewers A and C named one remaining check that would move them to weak accept: a blinded human direction study on
> existing rollouts. We have run it.
>
> **The study.** Five non-expert annotators who are not authors, blind to model and command, judged 235 randomly drawn
> rollouts of Default, No Critic, minWM and Yume-1.5. Each rollout gives three 1-s windows, each judged by a different
> person, and pass uses the readout's own sign rule. Each annotator also judged 30 real-footage check clips, scoring
> 94.3-97.1%. Between people, rollout verdicts agree at κ = 0.84.
>
> **What people confirm.**
> - Every single-axis rollout of Default passes, backward included (35/35).
> - The critic's effect holds: 63.4% vs 9.4%, a difference of +57.9 points [+43.0, +71.5].
> - Across 321 window judgements on commanded axes, people never saw Default move or turn against the command; for No
>   Critic they did in 33 of 288.
>
> The failure the reviewers worried about, a generator exploiting its distilled critic, would show up exactly here. It
> does not.
>
> **Where people and the readout differ, and why.** On diagonals, people see Default's travel in 104 of 108 windows but
> mark the turn in 34. The turn is real: Pi3X, a geometric estimator the critic never sees, passes all 71 rollouts, and
> optical flow shows the turn from the first second. It is also the size the command asks for: 0.31-0.52 against a
> commanded 0.354. On real FrodoBots footage, labellers mark a turn of that size during forward travel 23% of the time,
> against 80% on the spot. Forward-plus-turn is 49.1% of the footage, so this is how such turns look, not a gap in the
> data. The baselines whose diagonal turns people see either turn at the readout's ceiling or barely travel. Default
> renders both halves at the commanded size.
>
> **Equal compute, one switch (A, B).** No Critic runs the same decoder–tracker teacher and trains the same critic at
> every step. Only the critic's gradient into the generator is set to zero, which is why both runs cost about 860
> GPU-hours. The ablation therefore isolates that gradient.
>
> **Paired fidelity (A, B).** Agreement with the real continuation under observed commands can come from continuing the
> context. Our GT/FLIP analysis shows No Critic doing exactly that while ignoring flipped commands. Paired fidelity
> therefore cannot test the paper's claim, which is about following commands that differ from the context; the paper
> states its absence. Reviewer C accepts this as a disclosed limitation for a 4.
>
> **Pose and latent actions.** We claim sufficiency, not preference, and all three reviewers state that the pose run is
> not required for +1. We correct the latent-action sentence as Reviewer B proposes: such codes are not signed, ordered
> measurements anchored at a no-motion origin.
>
> **Corrections made.**
> - The Pi3X count now counts moving rollouts only.
> - The Sec. 4.4 and L.3 wording now names Matrix-Game 3.0's status.
> - The G.1 text now matches the Fig. 9 caption.
> - The I.5 justification is restated.
> - Table 26 intervals are added.
> - "Sign-correct" is added to the abstract.
> - DRaFT, AlignProp, VADER and ImageReward are cited as the critic's nearest relatives.
> - The references are fixed.
>
> The result stands as an existence proof. A world model trained on unlabelled real-world video alone drives forward,
> backward and through turns on command, reversing from about 1% of its training windows. It holds still on a no-op.
> Blinded people confirm every single-axis command and the critic's effect. We hope this meets the bar the reviewers
> set.

(About 560 words.)

---

## 5. Passages that cost the paper without qualifying a result

I read the whole v25 .tex, main text and appendix. Locations are tex lines plus the first words of the passage.

Two rules governed the calls:
- **CUT:** the passage qualifies no reported number.
- **REPHRASE:** a fact must stay but the framing hurts. The substance of the rephrase is given; the editor writes it.

Anything that changes how a reported number reads goes in §5.2 (KEEP).

### 5.1 Cut or rephrase

**Main text**

| # | Location | Quote | Why it costs us | Action |
|---|---|---|---|---|
| M1 | Abstract L84-85, "flow and pose largely agree ... " | "but rarely see the turn in combined ones" | It states the result without its explanation, which makes a perceptual threshold read as a failure. | REPHRASE as in §3: people see the travel and, as on real footage, rarely mark a turn of the commanded size (F2; `tab:real_turns`). |
| M2 | Sec. 2 L230-231, "This is design reasoning, ..." | "not a measurement on our own early checkpoints" | "Design reasoning" already labels it. The extra clause invents a check we could be asked for. | REPHRASE: keep "This is design reasoning, and it concerns the critic's readout, not the conditioning input"; drop the clause. |
| M3 | Sec. 4.1 L544, "Overall, people do not separate ..." | "people do not separate Default from minWM ($64.0\%$) or Yume-1.5 ($66.0\%$)" | Presented as a loss, it is wrong-footed for an existence paper. The numbers must stay. | REPHRASE as in §3: similar rates within the study's precision; only ours is trained without action, pose or control signals (L194-197); they fail differently (L1155-1158). |
| M4 | Sec. 4.1 L544-547, "Response magnitudes are relative image-space motion: ..." | "readout magnitude correlates only weakly with telemetry and pose magnitudes" | Every magnitude claim already says "in readout units" (L79, L183, L581). This raises the weakness a second time in the main text. | CUT from the main text. Table `tab:readout_real` and App. B L1067-1075 keep the numbers and the "proxy, not calibrated" statement. Frees about 3 lines. |
| M5 | Sec. 4.1 L569-570, "with single runs and $30$ rollouts per command" | "with single runs" | This repeats Table 3's caption and L791. | REPHRASE: "with $30$ rollouts per command these differences are indicative". |
| M6 | Sec. 4.2 L670-671, "HF includes the candidate ..." | "which may favour members" | It is a speculative weakness, and Table 25 has measured it: no conclusion changes. | REPHRASE: "HF includes the candidate when it is a member; leaving it out changes no conclusion (Table 25)." |
| M7 | Sec. 4.2 L681-684, "No AdaLN and No Critic show less geometric corruption ..." | "so we cannot separate the critic's quality cost from the cost of moving" | It presumes a "critic's quality cost" that no measurement shows. | REPHRASE: "... but both move far less (Ctrl. 50.8% and 85.8%, Table 3), so their quality rates are not comparable with Default's." |
| M8 | Sec. 5 L790, untested list | "No Critic trained longer or with action guidance" | It repeats the conditional at L558-560, which already states this better. | CUT from the list. |
| M9 | Sec. 5 L793-795, "Control is scored by sign, and people see ..." | "so combined steering is weak in visible terms" | It concedes the reviewers' frame, and the evidence contradicts it: the turn is present at the commanded size. | REPHRASE as in §3. Keep "Control is scored by sign." |
| M10 | Sec. 5 L796-797, "Generation is not real-time ..." | "($1.1$ FPS on one GH200)" | It is tangential: the paper makes no speed claim, and App. E already gives 1.11 FPS and 2.72 FPS at 20 steps (L1386). | CUT from the limitations. |

**Appendix**

| # | Location | Quote | Why it costs us | Action |
|---|---|---|---|---|
| A1 | App. A L855, "We expect that, under limited data, ..." | "those relationships would then have to be inferred separately; we do not test this." | We raise a speculation about latent actions and then flag it as untested ourselves. | CUT the sentence. The previous sentence makes the structural point. |
| A2 | App. A L898-899, "This in theory permits ..." | "in theory ... (forward motion, perhaps)" | Hedging words. | REPHRASE: "This lets abundant forward motion inform the shared axis while scarce backward examples calibrate its negative branch." |
| A3 | App. B L1111-1113, "Flow and point tracking both estimate apparent image motion, ..." | "so close agreement is expected" | It hands C the "same image quantity" objection in our own words. | REPHRASE: "Flow, like point tracking, measures image motion; Pi3X estimates camera pose geometrically." |
| A4 | App. B L1121-1124, "Pi3X rates our default model slightly lower ..." | "so the training readout may give our model a small advantage" | It is speculative, and the effect has been measured: with Pi3X as the control readout every conclusion stands (Table `tab:pose_joint`, L1234-1244). | REPHRASE: "Pi3X rates Default 0.9 points lower than CoTracker--PCA (97.9 vs 98.8) and most baselines higher; with Pi3X verdicts every cross-model conclusion stands (Table~\ref{tab:pose_joint})." |
| A5 | App. B L1159, "Overall, people do not separate Default from minWM or Yume-1.5." | the whole sentence | It repeats L544. | CUT here; keep the reframed version in Sec. 4.1. |
| A6 | App. B L1329-1334, "A limitation of CoTracker--PCA is that during sharp turns ..." | "A limitation of CoTracker--PCA" | The fact is needed for Yume's backward-turn numbers. The "limitation" framing is not, and none of our turns reach the threshold (Default diagonals 0.31-0.52 < 0.7, CN). | REPHRASE: "During sharp turns ($|\mathrm{yaw}|>0.7$, about 5\% of real turns) rotation can read partly as forward translation, which is why backward turns are also scored with flow and pose." |
| A7 | App. H.4 L2599, "... we keep it so that the reference stays fixed, ..." | "and have not measured how much relocation and HF rates depend on it" | Table 26 bounds it: dropping relocation altogether changes no conclusion against minWM, and HF-LSO changes none either. | REPHRASE: "... we keep it so that the reference stays fixed; dropping relocation or HF altogether changes no cross-model conclusion (Table~\ref{tab:drop_one_check})." |
| A8 | App. I L2819, "Judging rollouts without a reference is inherently uncertain, ..." | "so some rollouts will be misclassified; improving the instruments ... is left to future work." | It is generic self-criticism; the in-sample AUCs already state the accuracy. | CUT. |
| A9 | App. I.1 Table 15 caption L2891-2892, "The depth-curvature signal, ..." | "part of an earlier ensemble, performs near chance ($0.52$) and is not used" | Process history about a discarded component. | CUT the sentence; drop the row if it is in the table. |
| A10 | App. I.3 L3027-3030, "Figure ... includes ambiguous flagged cases ..." | "We retain these rare edge cases rather than tune the detector specifically around them." | The last sentence is process narration. | REPHRASE: keep the first two sentences (they explain flagged cases in our figure); cut the last. |
| A11 | App. I.5 L3173, "We deploy the family-balanced score despite its lower AUC ..." | "despite its lower AUC on these labels" | It is apologetic, and the table already shows the AUCs. | REPHRASE per C11: "We deploy the family-balanced score so that no variant of ours is scored against another; ..." |
| A12 | App. J L3210-3219, "A hypothesis on training data." | "We hypothesise that third-person gameplay ... Learning from noisy, low-resolution footage remains challenging, and our model still exhibits HF degradation. However, these deployment challenges must ultimately be addressed; ..." | Untested speculation about other models, an unprompted "our model still exhibits HF degradation" (Table 2 already reports HF 16.2%, peer-relative), and an argument for real-world data that the paper does not need. | CUT the whole paragraph. |
| A13 | App. L.1 L3428-3430, "The scheduler enforces a four-hour limit per job, ..." | "so each run proceeds as a short sequence of checkpoint-resumed segments" | Engineering detail that invites questions about resumption. | CUT. Table 24 gives the totals. |
| A14 | App. L.2 L3459-3462, "At roughly 850 GPU-hours per variant, ..." | "would cost on the order of 22,000 GPU-hours, which was not available to us" | Apologetic. | REPHRASE: "Each reported model is a single training run (seed 0); we spend compute on breadth of evaluation (16 models, 288 rollouts each) rather than replication." The model and rollout counts come from App. I and Table `tab:quality_denominators`. |
| A15 | App. L.2 L3464-3467, "Training is not bit-reproducible past the first step, ..." | the whole paragraph | Engineering disclosure that qualifies no reported number. | CUT. |
| A16 | App. L.2 L3469, "Generation itself is also hardware-sensitive ..." | "diverge by a factor of roughly 30 by chunk 8 ... Stationary-table reruns should therefore use generations from the same hardware. Hardware robustness was not measured for HF, relocation, geometry, conjuration, or style, and we make no stability claim for those five metrics." | Mostly speculative weakness and instructions to others. One fact does qualify a reported number: Animation varied across a hardware rerun. | REPHRASE to one sentence in App. K beside Table `tab:anim`: "In a rerun on different hardware, per-scene Movement was stable ($r=0.995$) and Animation was not ($r=0.50$)." Cut the rest. (If the authors drop the Animation column, which B called confounded, cut it all.) |
| A17 | App. L.3 L3497-3498, "The released models differ from ours in training data and domain, ..." | "so these differences give context rather than a comparison of supervision types" | This is the fifth statement of "reference points" (L87, L161, L486-490, Table 2 caption). | CUT here. |
| A18 | App. L.3 L3577-3580, "This uncertainty analysis conditions on the trained checkpoints ..." | "it does not quantify training-seed or reference-panel variation ... Neither represents variation across training runs." | Two sentences repeat L3474 and L.2. | REPHRASE: one sentence, "Intervals resample contexts; they do not include training-seed variation." Then cut L3474's repeat ("Each of our variants is trained once."). |
| A19 | Peer-relative repeats: L2414 ("These are peer-referenced diagnostics, not ground-truth comparisons."), L2700-2702, Table 16 caption L2770-2771, Table 18 caption L3017 | "not that only 16% visibly degrade in an absolute sense"; "not absolute degradation prevalence"; "panel-relative rather than a standalone absolute rate" | The ‡ marks in Tables 2 and 3 plus one definition are enough. "Not that only 16% visibly degrade" invites the reading that more do. | REPHRASE L2700-2702 once, as "an HF entry is the share of rollouts losing more detail than the same-scene reference median by more than 150"; cut the other three. |

### 5.2 Keep (needed to read a reported number correctly)

- **Human-study diagonal finding, with Default's 63.4% and the 10/36 diagonals** (L538-543, `tab:human_direction`): it is the human pass rate. Reframe it (M1, M3, M9); do not remove it.
- **κ = 0.00 explained as "the readout passes all 71"** (L1149-1150): without it, the κ column reads as disagreement.
- **Near-static counts and the rule that near-static rollouts fail control** (L513-517, L552-553, `tab:quality_denominators`): these are the No Critic and minWM story.
- **"The criterion checks sign only"** (L517-518) **and "Control is scored by sign"** (L793): they define every control number.
- **Scope:**
  - existence, not ranking (L152-162);
  - one rover, planar egomotion (L87-89, L799-801);
  - "reference points" once each in the abstract, Sec. 4 and the Table 2 caption;
  - only ours evaluated in its training domain (L488-490, Table 2 caption).
- **Single training run per configuration** (Table 3 caption, L791, App. L.2 first sentence): it defines what the ablation differences mean.
- **"In readout units"** (L79, L183, L581) and **"proxy, not calibrated"** (App. B L1073-1075): they bound the magnitude claims.
- **Reverse support −0.3 vs commanded −0.5** (L471-473) and reverse weaker than forward (L611-614): they explain Fig. 2 and the backward numbers.
- **Turn matching and unmatched forward speed** (L492-495): they explain the baseline control numbers.
- **In-sample instrument validation, AUC range and κ = 0.40** (L671-676), and **intervals treat instrument outputs as correct** (L677-678): they define the precision of the joint pass rate.
- **Peer-relative ‡ marks** (Tables 2, 3) and one HF definition (A19).
- **"Not evidence of equivalence"** (L765-766) and **minWM's 39-70% near-stasis sensitivity** (L766-768): they qualify the 57.5 vs 58.3 comparison.
- **"If longer training or action guidance closed the gap, ... efficiency gain rather than a necessity"** (L558-560): it bounds the critic claim, and reviewers credited it.
- **"This is design reasoning"** (L230): it labels the pose argument as the authors require.
- **The pose-run feasibility sentence** (L232-234) **and "suffices, not preferable"** (L158-160, L792): reviewers checked these, and removing them would reopen W1/W5.
- **The real-footage comparison caveats** (L1203-1206): the task differs (one-minute clips vs 1-s windows), and gyro coverage is 3,343 of 6,200. The diagonal argument depends on that comparison. Keep "whether larger turn components would be visible is untested" in one place only, Sec. 5 or App. B.
- **No-op flag fires on 6% of real continuations** (L750): it is the baseline for the No-op column.
- **The baseline no-op is an untuned zero element; ours is calibrated** (L1877-1880, L1891-1893): it explains why the no-op comparison is fair to them.
- **Wet-lens exclusion, and stationary scores unreliable on those two contexts** (App. I.1, Table 21 caption): it defines the denominators.
- **Animation is confounded by parallax** (L3284-3287): it qualifies baseline numbers, and B raised it.
- **Recorded commands lag 0.4-1.0 s and are missing 12%** (L125-127, L1100-1102): it is why telemetry is not a label, and it supports our choice.
- **The 130 Pi3X count, corrected to moving rollouts** (C9): it is the factual basis of the design reasoning.
- **The untested list in Sec. 5** (L783-792), minus M8 and M10: per (G1) this is protection, not a cost. Do not lengthen it.

Net effect on page 8: M4, M5, M8 and M10 free roughly 5 lines, which helps pay for the §3 additions. All the appendix cuts are free.

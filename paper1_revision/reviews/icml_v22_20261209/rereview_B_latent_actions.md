# Reviewer B (latent actions): re-review of v22

I read the whole revised PDF (48 pages) and checked each point against it. I skimmed the ruling to see what was decided, but every status below comes from the PDF itself. Page numbers are v22 PDF pages.

## 1. Status of each weakness and question in my review

### Weaknesses

| # | My weakness (v19 severity) | v22 status | Where I checked |
|---|---|---|---|
| W1 | Existence claim not new; no in-domain alternative such as pose conditioning (major, close to fatal) | **Partly resolved: the framing is fixed; the evidence is unchanged.** Sec. 2 now says the reliability argument concerns the critic's readout, not the conditioning input. It says the same critic could supervise a pose-conditioned generator, that this is untested, and that what PCA buys over pose is unmeasured. It calls the reliability argument "design reasoning". Contribution 1 is reworded ("the pipeline that produces them also measures the motion a generator renders, which the critic below needs"). The conclusion is narrowed to "a world model can learn to follow commands recovered and supervised in unlabelled video". No same-data alternative was run. The abstract still opens with "whether such a model can be trained at all". **Still major, on significance.** It is now an honestly stated limitation rather than an overclaim. | p. 3 (Sec. 2, pose paragraph); p. 2 (contribution 1, Scope); p. 8 (Sec. 5); p. 1 (abstract) |
| W2 | Usefulness for control not shown (major) | **Partly resolved: disclosure only.** Sec. 5 states there is no downstream planning or policy learning and no held-out-city result. App. B still gives only per-location-group r (throttle 0.56–0.91, yaw 0.24–0.61). There is no PCA-to-physical calibration with per-scene variance and no downstream use. **Moderate.** | p. 8; p. 14 |
| W3 | No fidelity or pose error against real continuations under observed commands (major) | **Open; now disclosed.** Sec. 4.2 is narrowed correctly ("we do not report this paired fidelity, so accuracy against real futures is untested"), and Sec. 5 repeats it. No LPIPS/DreamSim or ATE/RPE numbers. **Still major** for a paper titled "Controllable World Models". | p. 7 (Sec. 4.2); p. 8 (Sec. 5) |
| W4 | Weak sign-only criterion and no human check of direction on generated video (major) | **Partly resolved: disclosure only.** Sec. 4.1 now says "On generated video, direction is judged by these readouts, not by people", and Sec. 5 adds it as a limitation. There is no magnitude-aware control rate, no bound on uncommanded-axis motion, no per-chunk consistency and no human labels. **Moderate to major.** It is honestly scoped but unverified. | p. 6 (Sec. 4.1); p. 8 (Sec. 5) |
| W5 | Critic necessity rests on a budget-limited ablation (major) | **Largely resolved within the budget.** The new App. Fig. 9 shows No Critic GT/FLIP curves for all eight panels, with provenance stated in G.1 ("from the same training run whose step-5,000 checkpoint is scored"). The caption is accurate: FLIP is flat and negative on forward, forward-right, right and forward-left. On backward, FLIP rises while GT falls, i.e. forward drift. On backward-right both end positive. Left and backward-left swing. Sec. 4.1 adds equal compute (862 vs 857 GPU-h) and the "efficiency gain rather than a necessity" sentence. Longer training and action guidance are still untested, which is stated. **Minor.** | p. 6; p. 22 (G.1 "No Critic"); p. 24 (Fig. 9) |
| W6 | Generality and scalability unsupported (major for significance) | **Mostly resolved by narrowing.** The title now says "Planar Egomotion Bases". Sec. 5 drops "scale and diversity" and says "whether it holds on more diverse footage is untested". "Rover" is still not in the title, but the abstract's last sentence and the conclusion are scoped to planar rover egomotion. **Minor.** | p. 1 (title); p. 8 |
| W7 | Quality instruments complex, self-referential, weakly validated (moderate) | **Largely resolved for what they are used for.** The paper adds leave-self-out HF (Table 25) and drop-one-instrument joint pass (Table 26), and the conclusions are unchanged. Reloc. and HF are marked peer-relative in Tables 2/3. The Table 2 caption says our models are trained toward the control readout, not the quality tests. Table 3 says single runs, indicative. HY-World 1.5 is cited and its presence explained (H.4). The choice of the lower-AUC family-balanced HF is explained (I.5). Still missing: sensitivity/specificity at the deployed thresholds, and a CI on the conjuration F1. **Minor.** | p. 8 (Tables 2, 3); p. 28 (H.4); p. 33 (I.5); p. 36 (Tables 25, 26) |
| W8 | Modest novelty; missing related work (minor to moderate) | **Partly resolved.** It now cites Hirose et al. 2025 (MBRA/LogoNav, same dataset), CameraCtrl v1 and MotionCtrl. Still uncited: the critic's nearest relatives, differentiable-reward fine-tuning of diffusion and video models (DRaFT, AlignProp, VADER). Also uncited: CityWalker, PPGeo/ACO, AVDC, Nikulin et al. 2025 and SfMLearner. No guard against reward hacking is discussed beyond the three-readout agreement. **Moderate** for how the critic is positioned. | p. 3; references pp. 10–12 |
| W9 | Minor points (reverse extrapolation; oversampling; naming) | The "<1%" point was withdrawn in my reply. Reverse commands at −0.5, beyond the −0.3 support, are unchanged and stated (p. 5). Oversampling is not ablated, which is stated (p. 8). "Action Forcing" stays in the title. **Minor, open.** | p. 1, 5, 8 |

### Questions

| # | Question | v22 status |
|---|---|---|
| Q1 | In-domain alternative (pose, oracle, LAM) | **Open.** Stated as a limitation (p. 3, p. 8). |
| Q2 | No Critic with longer training or CFG; direction among moving rollouts with a magnitude floor | **Partly.** Training curves added (Fig. 9). No longer run, no CFG, no magnitude-floor split. |
| Q3 | Fidelity against real continuations under observed commands | **Open.** Stated as a limitation (p. 7, p. 8). |
| Q4 | Downstream use | **Open.** Stated as a limitation. |
| Q5 | Stability of the PCA basis across city subsets | **Open.** No refit is reported. |
| Q6 | Why Default and No Critic cost the same GPU-h | **Open, and now more pressing.** Sec. 4.1 uses "862 and 857 GPU-hours" as the equal-compute argument (p. 6) without saying whether No Critic still ran the decoder, tracker and critic with λ_act = 0. |
| Q7 | Is L_act restricted in τ? Is the critic informative at high noise? | **Open.** |
| Q8 | Does Default copy context motion under small commands? | **Open.** |
| Q9 | Rates with a magnitude floor | **Open.** |
| Q10 | Human direction labels on generated rollouts | **Open.** Now an explicit limitation. |

### Clarity items from my review

- **Resolved:**
  - Observed-command-only sentence in Sec. 3.3 (p. 5).
  - Eq. 9 written as two explicit MSE terms (p. 5).
  - Notation linked, y = (g_0, …, g_7) (p. 4).
  - Joint-pass caption flag (p. 8).
  - Family-reference explanation in Sec. 4.2 (p. 7).
  - "In readout units" in the abstract and contribution 3 (pp. 1, 3).
  - Fig. 2 caption now gives the pooling and the different contexts per branch (p. 7).
  - Calibration contexts are stated to be evaluation contexts (p. 19).
  - The training-data hypothesis is marked untested (p. 33).
- **Open:**
  - No method figure.
  - Fig. 2 and Fig. 6 are still too small to read (pp. 7, 21).
  - The "earlier version of our unsupervised action encoder" for reverse-window selection is still unexplained (p. 16).
  - No medians table for the polar plots.
  - No CI on conjuration F1.
  - Animation is kept despite being confounded.
  - Reference formatting: Xiao et al. "NeurIPS 38 … 2026"; Hirose et al. has no venue or arXiv id; "HunyuanWorld, T.".

## 2. What the revision made worse, or new problems it introduced

1. **The equal-compute argument rests on an unexplained number.** Sec. 4.1 (p. 6) now presents 862 vs 857 GPU-h as the reason the comparison is fair. Running the VAE decoder, CoTracker and a 59M-parameter critic at every step should cost something. If No Critic ran them with λ_act = 0, say so. Otherwise explain why the critic is nearly free.
2. **Table 26 summary text is imprecise** (p. 36). "Dropping geometry, relocation or HF favours Default" is true against minWM, but against Matrix-Game 3.0, dropping geometry moves Default − MG3 from +3.3 to −1.7. The table is correct; the sentence is not.
3. **G.1 body text (p. 22) understates the No Critic backward panels.** It says they are "noisy", while the Fig. 9 caption (p. 24) correctly describes directional drift on Backward. Make the text match the caption.
4. **Faces (carried over, not fixed).** Fig. 24, top row (p. 41), still shows a pedestrian near the camera, and Fig. 28, bottom row (p. 45), a child on a tricycle a few metres away. The Impact Statement (p. 9) still says "no figure or example in this paper shows an identifiable face". At PDF resolution I cannot judge identifiability. The two must be reconciled, ideally by replacing the windows, as the paper's own exclusion policy says.
5. **Overstatement about latent actions, unchanged and in my area.** Sec. 2 (p. 3) and Scope (p. 2) say latent-action codes "do not measure the motion a generated video realises" and "cannot supply the critic target". An inverse-dynamics or LAM encoder applied to generated frames does return a code for realised motion; LAPO-style IDMs do exactly this. The defensible statement is that such codes are not signed, ordered and anchored at a no-motion origin, so they cannot serve as the critic's target in the same coordinates without grounding. The paper's own PC0/PC1 naming is also done by inspection.

Nothing else got worse. The Sec. 2 pose paragraph, the conclusion and the Fig. 9 caption are clearly better and now match the evidence.

## 3. Score for v22

**Score: 3 (weak reject). Confidence: 4.**

The revision does what a text-and-CPU pass can do, and does it honestly:
- The claims now match the evidence.
- The critic result is supported within the budget by a correctly described training curve.
- The quality comparisons are shown to be robust to the instrument choices.

But the evidence on the questions that decide whether this is a useful world model is unchanged. These are now stated limitations, not answered ones:
- no accuracy against real continuations;
- no human check of direction on generated video;
- no magnitude-aware control rate;
- no same-data alternative;
- no downstream use.

In my reply I said the text concessions alone would leave me at the upper edge of 3. Nothing in v22 goes beyond them on W3 or W4, so the score stays. This is not consistency for its own sake. W5 and W7 did improve, and that is why I place v22 at the top of 3 rather than in the middle. It does not reach 4.

## 4. What would move me up one point

Either of the following pairs, both cheap (inference, annotation or CPU only, no training), would move me to **4**:

1. **Paired fidelity under observed commands** on the held-out rides: LPIPS or DreamSim and Pi3X ATE/RPE against the real continuation, for Default, No Critic and an action-free continuation.
2. **Plus** one of:
   - (a) a small blinded human direction study on existing rollouts, using the App. B protocol (for example 20 per command for Default and No Critic); or
   - (b) a magnitude-aware control rate (a magnitude floor and a bound on uncommanded axes) next to the sign-only rate in Table 1.

Separately, explaining the 862 vs 857 GPU-h equality, citing differentiable-reward fine-tuning as the critic's nearest relative, and fixing the faces and the latent-action overstatement are needed whatever the score.

# Re-review of v22: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

Reviewer A (world models). v19 score: 3 (weak reject), confidence 4. In my reply to the defence brief I said 3, borderline.

I read the full v22 PDF: the main text and the whole appendix. I compared it against my v19 review and my reply. I skimmed the area chair's ruling for context, but every status below comes from the v22 PDF.

## Correction of my own earlier error

In my reply (point P3) I said Table 6 gives Matrix-Game 3.0 a pose n of 240, which would contradict Table 7. That was wrong. I misread the v19 table: it says **228**. The v19 and v22 counts are consistent: Table 6's implied missing rollouts plus Table 7's "Unread." column both give 130. I withdraw P3.

---

## 1. Status of each weakness and question

### Weaknesses

| # | v19 weakness | v22 status | Where I checked |
|---|---|---|---|
| W1 | "Can it be done at all" overstates novelty; no same-data alternative | **Partly resolved.** The framing is fixed. The Sec. 5 final line is narrowed to "For planar rover egomotion ... without camera trajectories or recorded action labels". Contribution 1 now says the pipeline "also measures the motion a generator renders, which the critic below needs", which is no longer a mechanism claim. Sec. 2 now states my D4 point correctly: "the critic's target is the real chunk's code (Eq. 9), so the same critic could supervise a pose-conditioned generator. We have not trained one, so what our coordinates buy over pose as an input is unmeasured." The reliability argument is labelled "design reasoning". CameraCtrl v1 and MotionCtrl (He et al. 2024a; Wang et al. 2024) and MBRA (Hirose et al. 2025) are cited. The pose-conditioned run is **not** done, so the significance half remains. It is now an honestly stated limitation (Sec. 5: "We do not compare against estimated-pose ... conditioning on the same data"). | p. 1 abstract; p. 2 contribution 1; p. 3 Sec. 2, second and third paragraphs; p. 8 Sec. 5 |
| W2 | Critic necessity rests on a possibly under-trained No Critic | **Mostly resolved.** Fig. 9 (p. 24) adds No Critic's GT/FLIP training curves, all eight panels, stated to be from the same run as the scored checkpoint (G.1, p. 22). The caption describes the figure accurately, including the parts that do not help the authors: Backward FLIP rises while GT falls, Backward-Right turns positive late, and Left and Backward-Left swing. Sec. 4.1 (p. 6) adds equal compute (862 vs 857 GPU-h) and "if longer training or action guidance closed the gap, the critic would be an efficiency gain rather than a necessity." CFG and longer training are not run, and Sec. 5 says so. What remains is minor. | p. 6 Sec. 4.1; p. 22 G.1; p. 24 Fig. 9; p. 8 Sec. 5 |
| W3 | Control metric equals the training target; no human check on generated video | **Still open, but stated honestly.** Sec. 4.1 now says "On generated video, direction is judged by these readouts, not by people", with flow and pose pass rates for both Default and No Critic. Sec. 5 repeats it: "judged by readouts validated against human labels on real footage, not by people, and by sign only". No human study. Pi3X yaw in physical units per command is not added (Table 10 gives only Default's median turn of 37°). Severity: moderate, unchanged from my reply. | p. 6; p. 8; p. 15 Table 6 caption and text; p. 19 Table 10 |
| W4 | No fidelity against real futures | **Still open, but disclosed.** Sec. 4.2 is narrowed: "Under observed commands a real continuation exists ... we do not report this paired fidelity, so accuracy against real futures is untested." Sec. 5 lists it. No new numbers. Severity: moderate to major for a paper titled "World Models". | p. 7 Sec. 4.2; p. 8 Sec. 5 |
| W5 | Narrow scope (one rover, 2-DoF, one backbone) | **Partly resolved in wording; unchanged in substance.** The title now says "Planar Egomotion Bases". The "scale and diversity of real-world footage" claim is replaced by "whether it holds on more diverse footage is untested". Sec. 5 lists no held-out city, no downstream planning, one dataset and one backbone. There is no second domain. The title still says "Controllable World Models on Unlabelled Video" without "rover". That is acceptable given the abstract and Sec. 5, but it is not the full narrowing I asked for. | p. 1 title; p. 8 Sec. 5 |
| W6 | One seed; ablation quality swings uninterpretable | **Disclosed, not resolved.** Table 3's caption now says "Each is a single training run, so differences are indicative". Sec. 5 says "each configuration is trained once". Minor. | p. 8 Table 3; p. 8 Sec. 5; p. 35 L.2 |
| W7 | Reverse weak; oversampling not ablated; sign-only criterion hides the asymmetry | **Open (minor), disclosed.** There is no magnitude-aware control rate and no oversampling ablation. Sec. 5 states both. | p. 6 Sec. 4.1; p. 8 Sec. 5 |
| W8 | Graded response only weakly supported | **Partly resolved.** "In readout units" is added in the abstract, contribution 3 and Sec. 4.1. The Fig. 2 caption now says the curves pool evaluations from the final 1,000 training steps and that the two branches use different contexts. Per-axis slopes with CIs are not given. | p. 1; p. 3; p. 6; p. 7 Fig. 2 caption |
| W9 | Split policy | **Partly resolved.** Contexts come from "distinct held-out FrodoBots rides" (F.1). The four turn-calibration contexts are now stated to be evaluation contexts (F.2). Sec. 5 says there is no held-out-city result. Whether held-out rides share cities or GPS cells with training is still not stated. | p. 16 F.1; p. 19 F.2; p. 8 Sec. 5 |

### Questions

| Q | v22 status |
|---|---|
| Q1 Same-data pose / telemetry runs | Not done. I withdrew the telemetry request in my reply. The pose run is stated as untested, and the paper now correctly says the same critic would apply (Sec. 2). |
| Q2 No Critic curves; longer training / CFG | Curves added (Fig. 9). Longer training and CFG not done; listed in Sec. 5. |
| Q3 Human direction labels on generated video | Not done; stated in Sec. 4.1 and Sec. 5. |
| Q4 Fidelity under observed commands | Not done; stated in Sec. 4.2 and Sec. 5. |
| Q5 Seed variance of ablation quality | Not done; Table 3 is now labelled indicative. |
| Q6 Counterfactual-command training with the critic | Not tried. Sec. 3.3 now states that training uses observed commands only (p. 5: "no counterfactual command is used in training, and following commands that differ from the context's motion is tested only at evaluation"). That was the clarity point behind Q6. |
| Q7 Critic-vs-teacher gap over training (critic hacking) | Not reported. |
| Q8 No oversampling | Not done; stated in Sec. 5. |
| Q9 Held-out split / city | Partly (see W9). |
| Q10 Generality of the PCA basis to other domains | Not done. |
| Q11 HY-World in the relocation reference | **Answered.** H.4 (p. 28) cites it and explains that it is kept so the reference stays fixed. It also says "have not measured how much relocation and HF rates depend on it", which is honest. The new HF leave-self-out (Table 25) and drop-one-test (Table 26) analyses (p. 36) show that the Sec. 4.4 conclusions survive. I checked the arithmetic in both tables and it is consistent. |

### Clarity items from my review

- **Resolved:**
  - Eq. 9 is now written as the two MSE terms, matching App. E (p. 5, p. 16).
  - Sec. 3.3 states the observed-command target.
  - Notation is unified as y = (g_0, ..., g_7).
  - The peer-relative HF and Reloc. columns are marked with ‡ (Tables 2 and 3).
  - The models behind the Pi3X failures are named (Sec. 2; App. B, p. 15).
  - The fps handling has a pointer ("common-rate rescoring: Appendix F.1", p. 5).
  - Forward speed is now stated as unmatched (p. 6).
- **Still open:**
  - Figs. 2, 6, 17 and 32 (formerly 2, 6, 16 and 31) are unchanged and still too small to read. Fig. 2 carries the reverse-response claim in the main text.
  - App. E still does not say how the "earlier version of our unsupervised action encoder" used for reverse-window selection differs from the final coordinate (p. 16).
  - Table 24 still shows Default and No Critic at nearly identical GPU-h (862 vs 857) with no explanation of whether No Critic ran the decoder, tracker and critic at λ = 0. This matters a little now that Sec. 4.1 leans on "equal compute".
  - The differentiable-reward relatives of the critic (DRaFT, AlignProp, VADER, ImageReward/ReFL) are still not cited or discussed, and neither is any safeguard against reward hacking.

## 2. Anything the revision made worse, or new problems

- **Faces and the Impact Statement.** This was flagged in v19 and is unchanged. Fig. 24 (top row, formerly Fig. 23) still shows a pedestrian close to the camera in the real context frame. Fig. 28 (bottom row, formerly Fig. 27) still shows a child on a tricycle a few metres away. The Impact Statement (p. 9) still says "no figure or example in this paper shows an identifiable face, and windows with visible faces were excluded by manual review". Both figures and the statement survived a round in which the problem was raised explicitly. The windows should be replaced, or the statement corrected, before publication. It does not affect my score, but it is a required fix.
- **Small phrasing ambiguity (Sec. 4.4, p. 8).** "leaves Default indistinguishable from minWM and the other six significantly below; only dropping relocation puts Default significantly ahead of Matrix-Game 3.0". This leaves Matrix-Game 3.0's status in the other rows implicit. Table 26 is clear, but the sentence should name it ("indistinguishable from minWM and Matrix-Game 3.0").
- **Table 26 presentation.** The Default minus Matrix-Game 3.0 column gives point estimates only. Its intervals appear only in the caption, and only for two rows. Please add the intervals to the column, as for minWM.
- I found no new numerical errors. I rechecked:
  - Table 25 and Table 26 arithmetic;
  - the Sec. 4.1 flow and pose figures against Table 6;
  - the 130 count against Table 7;
  - the Fig. 9 caption against the figure.
- Nothing I had credited as a strength was weakened.

## 3. Score and confidence for v22

**Score: 3 (weak reject), at the borderline. Confidence: 4.**

**What improved:**
- v22 is a clearly better paper than v19. Every claim in the main text now matches its evidence:
  - the critic claim is bounded by budget, with training curves described as they are;
  - the pose paragraph is now correct;
  - the novelty framing is accurate;
  - the response claims are in readout units;
  - the limitations section is complete and candid.
- The new robustness analyses (Tables 25–26) are real evidence and strengthen the cross-model context statements.

**Why the score does not move:**
- The changes since my reply are disclosure plus Fig. 9. I had already counted Fig. 9 in my "3, borderline" assessment.
- The evidence base for the claims I rated most important is otherwise unchanged:
  - direction on generated video is still verified only by automatic readouts, two of which measure the same image motion, under a sign-only criterion;
  - prediction fidelity against real futures is still unmeasured;
  - what the PCA interface buys over pose as conditioning is still unmeasured;
  - everything rests on one rover dataset, one backbone and one seed per configuration.
- Turning gaps into stated limitations makes the paper honest. It does not make the contribution larger or better verified.
- I am not holding the score for consistency. If the human direction check had been done, I would now be at 4, as I said in my reply.

## 4. What would still move me up one point

Any one of these, given everything else in v22:

1. **A blinded human direction study on existing rollouts.** For example, about 30 contexts x 8 commands for Default and No Critic, plus a few for two baselines, labelling only throttle sign and turn sign with the App. B protocol. It needs no training and no generation, and it closes the main remaining verification gap (W3). This alone would move me to 4.
2. **Two cheaper, generation-only results together:**
   - paired fidelity (LPIPS/DreamSim plus motion error vs horizon) for Default, No Critic and an action-free continuation under observed commands on the held-out rides; and
   - No Critic sampled with action guidance from the existing checkpoint.

   Together these would address W4 and finish W2, and would also move me to 4.

A same-data pose-conditioned run with the same critic would strengthen significance further, but I would not require it for 4.

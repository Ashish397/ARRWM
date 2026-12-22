# Veteran reframe: change log (2026-12-09)
Pre-edit backup: backups/ActionForcing.tex.before_veteran_pass1 (pass 2 backup: ...before_veteran_pass2).
Final PDF: builds/ActionForcing_icml_20261209_v14_veteran.pdf (build: no errors, no undefined refs, 46 pp; conclusion ends p8, Impact Statement p9).

Number audit (token diff, pre-edit backup vs final .tex): no number changed in value.
- New occurrences (all copied from existing paper text): 57.5 / 58.3 / 54.2 (abstract), 85.8, 70, 97, 87, 77, 90, 77, 97, 93 (No Critic column, copied from Appendix Table tab:control_ablation), 8.8 (Section 4.4, copied from Table 4). "10" and the dropped "9" are the tabular column count.
- Removed occurrences: 54.6, 24.6, 15.8, 57.5 and "Batch64" (cut sentence in 4.2; all values remain in Table 4); "\mathbf{0}" (cut sentence in 3.2).

| # | Section | Old (short) | New (short) | Reason |
|---|---|---|---|---|
| 1 | Abstract | "...alongside eight released world models on held-out rover footage. Ultimately," | appended ": the share of our rollouts that pass control and all quality checks (57.5%) is statistically indistinguishable from those of the two highest-scoring released models (58.3% and 54.2%)." | The abstract stated an evaluation but no result; parity without labels is the existence evidence an AC repeats. No ranking claim. |
| 2 | Intro (figure) | Fig. 1 (basis + telemetry) defined after Related Work, landed on p4 | Moved source into the Intro; now top of p2 | First figure a reader sees is the recovered axes and their agreement with sensors not used in training: pre-empts "are PCA axes physical / circular?" |
| 3 | Fig. 1 caption | "Recovered action axes. (a,b)..." / "(c,d) Median rover wheel speed..." | "Action axes recovered from unlabelled video. The same coordinates condition the generator and measure the motion it renders. (a,b)..." / "(c,d) Rover sensors never used in training: median wheel speed..." | Caption carries the paper's two ideas and states that telemetry is independent of training. |
| 4 | Intro, new para after instantiation | (none) | "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels. Alongside eight released world models, the share of our rollouts passing control and all quality checks is statistically indistinguishable from those of the two highest-scoring ones (Section 4.4)." | States the existence scope up front so the missing matched-label baseline (AAAI ruK1, GnTf) reads as out of scope, not as a hole. Does not call alternatives bad. |
| 5 | Contribution 3 | "...through counterfactual action forcing, independent motion readouts and targeted quality diagnostics, demonstrating directional control, command scaling, ..." | "...through counterfactual action forcing and targeted quality diagnostics. Because training targets and the control readout share one pipeline, we check the readout against blinded human annotations, rover telemetry, optical flow and camera pose, demonstrating directional control, command scaling within the training support, ..." | Names the circularity and its answer in the contribution list (top AAAI objection from 4 of 5 reviewers); "within the training support" matches the abstract and limits. |
| 6 | Related Work, VLM para | "Recent metrics use multimodal models or learned evaluators ... We instead use narrow reference-conditioned probes ... and validate each instrument against human annotations." | "Unlike general multimodal or learned evaluators [same cites], we use narrow probes for specific world-model failures, each validated against human annotations." | Space; same content and citations. |
| 7 | Related Work, recovered actions | "...action space of a generator. The same representation can be recovered from generated video and used to supervise realised motion through our critic. ControlNet++..." | sentence cut | Space; repeats Intro para 3. |
| 8 | 3.2 | "...original encoded values. Throughout the geometric discussion, $\mathbf{0}$ denotes this semantic no-egomotion command." | sentence cut | Space; the symbol is only used in Appendix A, which defines it again ("semantic no-op command 0"). |
| 9 | 3.3 opening | "...with an online critic; Section 4.1 shows that, at the same training budget, removing the critic-based action loss severely impairs command following." | "...with an online critic (removing it severely impairs command following, Section 4.1)." | Space; claim and pointer kept. |
| 10 | 4 Comparisons | "...held constant. ... the others run at release settings. Because command units differ, we compare realised direction, asymmetry and composition rather than control gain (Appendix F)." | pointer moved: "...held constant (Appendix F)." last sentence cut | Space; 4.1 opens with the same point ("Command units differ across models, so we compare realised direction..."). |
| 11 | 4 Experiments, Table 1 placement | Quality-instrument table* defined before 4.1 (appeared p6, before control results) | Source moved to just before 4.2 (now appears p8, after the control results; renumbered Table 2) | Control evidence comes first, as the core claim; instruments sit with the quality section. |
| 12 | 4.1 | readout paragraph had no heading | "\paragraph{Independent checks of the readout.}" | Lets a skimming reviewer find the answer to the circularity question. |
| 13 | 4.1 | "The test checks the sign of each commanded axis; magnitudes are reported separately as response curves." | cut | Space; repeats the section's first sentence. |
| 14 | 4.1, ablation para | Ablation paragraph sat after the external failure table text, unheaded; "removing AdaLN or critic supervision raises ... to 50.8% and 85.8%" | Moved up to directly follow the readout checks, headed "\paragraph{Control depends on the critic.}"; reads "removing critic supervision or AdaLN raises ... to 85.8% and 50.8%, respectively"; cites Table 1 as well as Appendix table | The critic is the mechanism of the existence claim; its ablation now comes first among results. Same numbers, order swapped to lead with the critic. |
| 15 | Table 1 (control by command) | Default + 8 external models; header "Command" | Added a "No Critic" column (values copied from Appendix Table tab:control_ablation); header "Cmd." (keeps table within column width); caption: "for Default, the same model trained without critic supervision (No Critic), and the external baselines" | Puts the critic ablation side by side with Default in a main-text table, so the causal evidence is visible without the appendix. |
| 16 | 4.1, external control | Two paragraphs ("Control under compound commands", "Control failure by command") repeating the same baseline facts | Merged into one "Control under compound commands" paragraph; every baseline sentence kept (WorldCam sentences verbatim) | Space; removes the duplicated reverse/diagonal description. |
| 17 | 4.1, response | "Steering responds approximately linearly (Appendix Figure 7)" | "Steering response grows steadily up to the largest tested commands (Appendix Figure 7)" | Vocabulary rule: no claim that the generator's response is linear. |
| 18 | 4.2 | "Batch64 is close to Default's joint pass rate (54.6% versus 57.5%), with less relocation and HF degradation but more geometric corruption (24.6% versus 15.8%), a difference from single runs." | cut | Space; all values are in Table 4. |
| 19 | 4.3 | "We use the motion readout rather than frame matching because geometric corruption can break correspondences without moving the viewpoint." | cut | Space; design detail. |
| 20 | 4.4 | "...its lead over Matrix-Game 3.0 is also not statistically significant." | + "Trained without the critic, the same model reaches 8.8% (Table 4)." | Ties the joint pass rate back to the critic, the paper's mechanism. |
| 21 | Conclusion | "...despite scarce backward footage. Crucially, this approach can exploit..." | "...despite scarce backward footage. Because these coordinates also measure rendered motion, a latent critic can supervise it, and reliable control depends on this supervision. This approach can exploit..." | The conclusion never named the critic, the second half of the contribution; drops "Crucially". |
| 22 | Conclusion, limitations | "We evaluate rollouts only up to six seconds and demonstrate..." | "We evaluate rollouts only up to six seconds, without downstream planning or policy learning, and demonstrate..." | AAAI ruK1 asked for downstream use; stating it as a limitation (no promise) heads that off. |

---

# Pass 3, after reviews (ICML v15 reviews R1-R3, author replies, reviewer responses)
Backup before this pass: backups/ActionForcing.tex.before_veteran_pass3. Final PDF: builds/ActionForcing_icml_20261209_v17_veteran2.pdf (47 pp, no errors, no undefined refs; conclusion ends p8, "recorded action labels" on p8, Impact Statement starts p9).

## Diagnosis: why pass 1/2 framing still invited each objection

1. **Same-data comparison of action sources.** My scope sentence ("We ask whether such a model can be trained at all...") came after a results preview and after the parity number, so all three reviewers read it as a hedge, not as the research question. The paper also kept giving them reasons to ask:
   - The first mention of telemetry ("we deliberately exclude them") gave no reason, so it read as a free labelled baseline.
   - Contribution 1, the intro and Sec. 2 defined the method by what it avoids (latent actions, pose) and argued against those alternatives, including the "pose breaks" statistic, which is measured on the wrong population (generated baseline video).
   - Sec. 4 and App. L.3 ("does not isolate the effect of action supervision") read as an admitted gap.

   **Change:** a separate Scope paragraph before the contributions; the telemetry reason at its first mention; positive properties in Sec. 2 and Contribution 1; one line on why latent actions are not comparators; pose scoped to the author's argument (reliability on generated video); "isolate" sentences replaced by the in-domain disclosure; a sufficiency line in Sec. 2, Sec. 4, Limitations and App. A.

   **What text cannot fix:** whether pose-derived actions would do as well on the same data. The paper now says so plainly.
2. **Circularity of the control readout.** I wrote "independent checks", but the human check is on real footage only. Pi3X rates Default lower and most baselines higher, which contradicted App. B's "not systematically favouring our model".

   **Change:** the paragraph is now "Checks of the readout". It states what is checked where, states the Pi3X pattern and its likely meaning, and states that no human judged generated video and that No Critic was not rescored. The App. B sentence is corrected.

   **What text cannot fix:** a human study on generated rollouts; No Critic under flow and pose; a joint pass rate with Pi3X as the control readout.
3. **Parity.** I moved "statistically indistinguishable" into the abstract and intro, which made a failure to reject the headline claim.

   **Change:** removed from the abstract and intro. Sec. 4.4 and App. L.3 now give the CIs, say the evaluation cannot order the top three, and say this is not an equivalence test. Released models are presented as reference points, and the in-domain asymmetry and reference-panel membership are disclosed.
4. **No Critic is mostly near-static and may reflect the training budget.** The 98.8 to 14.2 figure was presented as showing that the critic is necessary.

   **Change:** the abstract, intro, 4.1 and conclusion now scope this to the training budget and the training readout, give 165/240 near-static, and say No Critic was not trained longer or run with action CFG. The ablation is described as testing the role of measuring realised motion (same representation with and without it), not the choice of representation.

   **What text cannot fix:** a longer No Critic run, action CFG, and No Critic FLIP curves.
5. **Quality instruments (R3) and usefulness (R2).**

   **Change:**
   - State the AUC range and label-set sizes, and that the bootstrap treats instrument outputs as correct.
   - State that quality is confounded with how much a rollout moves, and that the critic's quality cost cannot be separated from moving.
   - Mark the single-run ablation orderings as indicative.
   - The conclusion is scoped to planar egomotion; downstream use is already listed as untested.

## Changes by section (pass 3)
- **Title:** unchanged (coordinator's version).
- **Abstract:**
  - Added a scope clause.
  - Critic ablation is scoped to the training readout, with the near-static explanation.
  - "scales its response" became "its measured response grows".
  - Readout checks are split into real footage and generated video.
  - The parity sentence is removed; released models are described as reference points, not a ranking.
  - The final sentence is scoped to planar rover egomotion.
- **Introduction:**
  - The telemetry sentence now gives the reason (independent check; target is video without such signals; match vs telemetry; lag and gaps). The MBRA sentence added earlier in pass 3 was removed again.
  - "The central advantage" became "A useful property".
  - The critic sentence notes the near-static failure mode.
  - New separate **Scope** paragraph before the contributions.
  - Contribution 1 states the positive property.
  - Contribution 3 separates checks on real footage from checks on generated video, and says "calibrated null command".
  - The pass-1 parity paragraph is removed.
- **Related Work:**
  - The latent-action paragraph states the aim (signed, origin, readable on generated video) and why latent-action models are not comparators.
  - The pose paragraph gives the author's argument (reliability on generated video, early model) as the design reason, says pose failures were measured on released-model rollouts only, and adds the sufficiency claim.
  - Cut: the "without calibration, depth..." clause and the "These systems demonstrate..." sentence.
- **Section 4:**
  - Setup: the reverse-window description is reconciled with App. E, and "action forcing" is defined.
  - Comparisons: reference points, in-domain disclosure, sufficiency, telemetry used only for validation.
- **Section 4.1:**
  - The pass criterion states that near-static rollouts count as failures and that sign only is checked.
  - "Checks of the readout" rewritten as above.
  - Critic paragraph: budget scope, 165/240 near-static, not trained longer and no CFG, tests the role of measurement.
  - Ablations beyond critic and AdaLN marked indicative.
  - FLIP paragraph shortened.
  - Response paragraph says "in readout units"; the per-variant tail values were cut.
  - Compound commands: reverse motion stated as weaker than forward. The wedge figure moved to Appendix G.6 (Table 1 carries the same information and reviewers found the wedges unreadable).
  - Fig. 2 enlarged from 0.72 to 0.8 column width.
  - Cut: the sharp-turn sentence (it remains in App. B) and the "Command units differ..." sentence.
- **Section 4.2:**
  - The instrument table moved to the appendix (now Table 13, at the start of App. H).
  - Added: panel-membership disclosure; AUC range and label-set sizes; uncertainty not propagated; motion confound; the critic's quality cost cannot be separated from moving.
  - Cut: the per-baseline failure-profile sentence (pointer to App. J instead) and the single-run ablation quality ordering.
- **Section 4.4:** CI statement instead of "statistically indistinguishable"; only our model in domain; not an equivalence test; App. J removed from the threshold citation (R3 flagged it as a wrong cite).
- **Cross-model table caption:** "the table gives reference points, not a ranking".
- **Conclusion:** critic claim scoped "within our training budget"; "reliable backward control" became "backward control"; added the sufficiency limitation line; last line scoped "For planar egomotion, ...".
- **App. A:** the latent-action sentence is now an expectation ("We expect...; we do not test this").
- **App. B:** the "not systematically favouring our model" sentence replaced by the honest Pi3X pattern.
- **App. L.3:** "statistically indistinguishable" scoped; the "minWM is trained with action labels..." clause replaced by the domain disclosure.

## Number audit (pass-3 backup vs final)
No number changed in value. New occurrences are copied from existing text:
- 0.4–1.0 s and 12% (App. B);
- 0.996 and 0.901 (Table 5);
- 165 and 240 (Table 14);
- −0.8 [−15.4, +13.8] and 3.3 [−8.3, +15.0] (App. L.3);
- AUC 0.68/0.78, 97–112, 37, F1 0.89 (instrument table).

Removed from the main text (all remain in figures, tables or appendix): 57.5 and 58.3 (the abstract parity sentence), the response-curve readings −0.2 and −0.1, the sharp-turn 0.7 and 5% (still in App. B), and the Batch16/Batch64 and pca4/pca2 quality sentence.

## Required sentences (exact text as written)
- **Abstract, scope clause**: "we ask whether such a model can be trained at all, not whether it outperforms models trained with labels."
- **Abstract, released models**: "We evaluate action-forced rollouts on held-out rover footage with targeted control and quality diagnostics, and report eight released world models, trained on other data, as reference points rather than as a ranking."
- **Abstract, critic ablation**: "under a fixed training budget, removing it lowers directional control, scored with the same readout, from $98.8\%$ to $14.2\%$ of rollouts, mostly because the model then stays near-static."
- **Abstract, readout checks**: "On real footage, human annotations, rover telemetry, optical flow and camera pose agree with the direction of the recovered coordinates; on generated rollouts, optical flow and camera pose largely agree with the control verdicts."
- **Sec 1, telemetry reason (first mention)**: "Although FrodoBots also provides recorded commands and telemetry, we deliberately exclude them from training so that they remain an independent check on the recovered actions (Appendix~\ref{app:readout_validation}): our target is video for which no such signals exist. Against blinded human labels, the recovered coordinates match motion direction at least as well as the telemetry does, and the recorded commands lag the realised motion by $0.4$--$1.0$\,s and are missing for about $12\%$ of driving time."
- **Sec 1, critic sentence**: "Under a fixed training budget, this critic raises directional control from $14.2\%$ to $98.8\%$ of rollouts; without it, most rollouts stay near-static."
- **Sec 1, Scope paragraph (before contributions)**: "\textbf{Scope.} The setting is video without action labels, and we ask whether a controllable world model can be trained in it at all, not whether unlabelled video outperforms recorded labels. Models trained on recorded labels fall outside this setting, and latent-action codes must be grounded with labels or inspection and do not measure the motion a generated video realises, which our critic needs. Camera trajectories estimated from video can also serve as actions~\citep{yume,gem}. We do not train pose-conditioned or latent-action variants on the same data: we claim that this representation suffices, not that it is preferable. The released world models in Section~\ref{sec:eval} are reference points under a shared protocol, not controlled comparisons of action sources."
- **Sec 1, Contribution 1**: "with no learned action model. The same coordinates serve as the control interface and as a measurement of the motion a generator renders, which makes the critic below possible."
- **Sec 1, Contribution 3**: "Because training targets and the control readout share one pipeline, we check the readout against blinded human annotations, rover telemetry, optical flow and camera pose on real footage, and against flow and pose on generated rollouts. We find directional control, a measured response that grows with command magnitude within the training support, simultaneous throttle--yaw control, and a stable no-op under a calibrated null command."
- **Sec 2, latent-action fit**: "Our aim differs: we want axes that are signed and composable, have a defined origin, and can be read back from generated video with the same pipeline that labels the training data. Latent-action codes must be grounded to commands with labels or inspection and are not measurements of realised motion, so they cannot supply the critic target of Section~\ref{sec:critic}; we therefore do not treat them as comparators."
- **Sec 2, pose (author's argument) + sufficiency**: "Estimated pose is a viable action source on real footage: on our annotated clips, Pi3X~\citep{pi3} agrees with human direction labels as well as our coordinates do (Appendix~\ref{app:readout_validation}). The deciding point for us is reliability on generated video. The critic supervises the model's own rollouts throughout training, including those of a poor early model, so its readout must return a result on every clip, however bad the video. Pi3X returns no pose for $127$ of the $1{,}920$ released-model rollouts we score, whereas point tracking and optical flow return a readout for every rollout. We have not measured pose on our own early checkpoints, and we do not compare the two as training labels: we claim that PCA coordinates suffice, not that they are preferable to pose or latent actions."
- **Sec 4, action forcing defined**: "We evaluate by \emph{action forcing}: each context is continued under a fixed command, whatever the motion in the context."
- **Sec 4 Setup, reverse windows**: "found automatically with an earlier version of our recovered throttle coordinate rather than by telemetry, commands or manual inspection (Appendix~\ref{app:implementation})."
- **Sec 4 Comparisons, reference points / domain / sufficiency / telemetry**: "They are reference points under one shared protocol, not controlled comparisons: they differ from ours in training data and control interface, and the test contexts are held-out FrodoBots rides, so only our model is scored in its training domain (style, HF and relocation in particular reward staying close to the rover's appearance). Our claim is that our representation suffices, not that it is preferable. FrodoBots telemetry is used only for validation (Appendix~\ref{app:readout_validation})."
- **Sec 4.1, pass criterion**: "near-static rollouts therefore count as control failures. The criterion checks sign only: it does not require a minimum magnitude or bound motion on uncommanded axes."
- **Sec 4.1, Checks of the readout (incl. human vs telemetry)**: "\paragraph{Checks of the readout.} Because the training labels come from the same readout and the critic distils it, the generator is optimised towards the control measurement itself. On real footage, the readout agrees with blinded human annotations of 56 one-minute rover clips (AUC $0.996$ for forward versus backward and $0.980$ for left versus right), at least as well as the rover's own telemetry does (AUC $0.996$ and $0.901$; Table~\ref{tab:readout_real}), and it tracks telemetry across rides (Figure~\ref{fig:basis}c,d). On generated video we have only automatic checks. Farneback flow~\citep{farneback2003} measures image motion like the training readout; Pi3X camera pose~\citep{pi3} does not. Default passes in 98.3\% and 97.9\% of rollouts under them, against 98.8\% with CoTracker--PCA. Pi3X rates Default slightly lower than CoTracker--PCA and most baselines higher (Appendix Table~\ref{tab:readout_generated}), consistent with a small advantage for the model trained on the readout. No human has judged command direction on generated rollouts, and No Critic has not been rescored with flow or pose."
- **Sec 4.1, magnitudes**: "We interpret response magnitudes as relative image-space motion: on real footage, readout magnitude correlates only weakly with telemetry and pose magnitudes (Table~\ref{tab:readout_real})."
- **Sec 4.1, critic paragraph (budget, near-static, tests the role of measurement)**: "\paragraph{Within our budget, control depends on the critic.} Among the ablations (Table~\ref{tab:control_external} and Appendix Table~\ref{tab:control_ablation}), removing critic supervision or AdaLN raises overall control failure from $1.2\%$ to $85.8\%$ and $50.8\%$, respectively. Most No Critic failures are near-static ($165$ of $240$ rollouts, Appendix Table~\ref{tab:quality_denominators}): trained for the same $5{,}000$ steps without the critic, the model largely ignores the command. We did not train it longer or apply classifier-free guidance to the action, so this shows that the critic makes control emerge within this budget, not that flow matching alone cannot learn it. The two models share the same action representation and differ only in whether it is also used to measure and supervise realised motion, so this ablation tests the role of that measurement, not the choice of representation."
- **Sec 4.1, ablations indicative**: "These are single runs scored on $30$ rollouts per command, so we treat such differences as indicative."
- **Sec 4.1, reverse weaker than forward**: "Our model reverses in sign under both pure and diagonal backward commands, but, reflecting the severe forward--backward data imbalance, its realised reverse motion is weaker than its forward motion (Figure~\ref{fig:response_flip})."
- **Sec 4.2, panel membership**: "LingBot~v2, Matrix-Game~3.0 and ABot-World-0 are scored against this reference without entering it; HF includes the candidate when it is a member, which may favour members."
- **Sec 4.2, instrument uncertainty + motion confound**: "AUCs range from $0.68$ (HF, Appendix~\ref{app:val_hf}) to $0.78$ on $97$--$112$ labelled videos each (conjuration: $F_1$ $0.89$ on $37$), and the bootstrap intervals in Section~\ref{sec:combined} treat instrument outputs as correct, so they understate uncertainty. Relocation, HF and style failures can also grow with how far a rollout moves, while near-static rollouts fail control but can pass quality tests; we do not report quality at matched realised motion."
- **Sec 4.2, critic quality cost**: "No AdaLN and No Critic show less geometric corruption than Default, and No Critic also relocates less, but both move far less, so we cannot separate the critic's quality cost from the cost of moving."
- **Sec 4.4, scoped parity + in-domain**: "Table~\ref{tab:quality_all} places our model alongside released world models that differ in training data, domain and control interface; only ours is scored in its training domain. It gives context for our label-free model rather than ranking forms of action supervision. Default's joint pass rate ($57.5\%$) differs from minWM's ($58.3\%$) by $-0.8$ points (95\% interval $[-15.4, +13.8]$, context-level bootstrap) and from Matrix-Game~3.0's ($54.2\%$) by $3.3$ points ($[-8.3, +15.0]$). These intervals are too wide to order the three models, and not finding a difference is not evidence of equivalence. Across 21 threshold settings, Default's joint pass rate stays within 55--60\%, while minWM's ranges over 39--70\% with the near-stasis threshold (Appendix~\ref{app:uncertainty}). Trained without the critic, the same model reaches $8.8\%$ (Table~\ref{tab:quality_ablation_main})."
- **Table (cross-model quality) caption**: "Models differ in training data, domain, backbone and supervision, and only ours is evaluated in its training domain; the table gives reference points, not a ranking."
- **Sec 5, critic within budget**: "Because these coordinates also measure rendered motion, a latent critic can supervise it, and within our training budget control depends on this supervision."
- **Sec 5, limitations sufficiency line**: "We do not compare against estimated-pose or learned-latent-action conditioning on the same data; our claim is that this representation suffices, not that it is preferable."
- **Sec 5, last line**: "For planar egomotion, controllable world models can be trained from video without recorded action labels."
- **App A, latent-action sentence (expectation)**: "but its action space does not provide an intrinsic notion of neighbourhood, magnitude, addition, or inverse. We expect that, under limited data, those relationships would then have to be inferred separately; we do not test this."
- **App B, pose pattern**: "Pi3X rates our default model slightly lower than CoTracker--PCA and most baselines higher, so the training readout may give our model a small advantage."
- **App L.3, parity**: "so this evaluation cannot distinguish the two; this is not an equivalence test, and the interval is wide."
- **App L.3, domain**: "The released models differ from ours in training data and domain, and only ours is evaluated in its training domain, so these differences give context rather than a comparison of supervision types."

## Missing numbers (not written; what is needed)
- Human direction labels on generated rollouts (Default, No Critic, baselines): blinded annotation of a stratified sample of existing rollouts.
- No Critic under Farneback flow and Pi3X pose (Table 7 row): rescoring existing No Critic rollouts.
- Joint pass rate with Pi3X as the control readout, with missing poses counted as failures and also excluded: rescoring existing rollouts.
- Pi3X valid-pose rate on real training windows, including the 632 reverse windows: run Pi3X on the real windows.
- Pi3X pose rate on our own early checkpoints: rescoring early-checkpoint rollouts (the author's design argument is stated as a reason, not a measurement).
- Compute cost per window, CoTracker+PCA vs Pi3X: timing on the same hardware. The paper does not claim PCA is cheaper.
- Pose vs telemetry rows in Table 5 (R2): from the existing 56-clip analysis.
- Quality failure rates binned by realised motion magnitude (R1 W3): from existing rollouts and readouts.
- HF with a leave-self-out median for every model (R2, R3): recompute from the released reference tables.
- Off-axis leakage under pure commands (R2, R3): from existing readouts.
- No Critic GT/FLIP curves: `Figures/following_nocritic_by_REALdir.png` exists but is not in the paper and its values are not canonical; it needs checking before use.

## Facts to verify (not written)
- Whether the 632 mined reverse windows or turn-calibration contexts 1, 7, 16 and 23 overlap the evaluation rides (R1 Q4, R3 Q6).
- Which corpus the "less than 1% of the original footage" in the abstract refers to: 55 min of the 88 h subset is about 1.04%, so the denominator should be stated.

## Pass 4 (2026-12-09): reviewer-requested readout checks

Decision: incorporate. R1/R3 asked for exactly these checks; the paper said No Critic had not been rescored. Numbers from CANONICAL_NUMBERS.md "Readout checks requested by reviewers" (including the later No Critic Pi3X lines). Quality-by-motion bins NOT used or mentioned.
Backups: backups/ActionForcing.tex.before_veteran_pass4 (pre-pass-4), backups/ActionForcing.tex.before_veteran_pass4b (before the No Critic pose follow-up).
Output: builds/ActionForcing_icml_20261209_v18_veteran3.pdf (vet_build31).

Additions
- Sec 4.1 "Checks of the readout": replaced "and No Critic has not been rescored with flow or pose." with "Recomputing the joint pass rate with Pi3X control verdicts changes no conclusion of Section 4.4 (Appendix Table 7). No human has judged command direction on generated rollouts."
- Sec 4.1 "Within our budget, control depends on the critic": "Most No Critic failures are near-static (165 of 240; Appendix Table ...), and of its 75 moving rollouts only 45.3% pass (53.3% under Farneback flow, 52.0% under Pi3X), against 99.2% of Default's 239: trained for the same 5,000 steps without the critic, the model largely ignores the command."
- App B, Table 6 (tab:readout_generated): new row "No Critic 14.2 / 16.7 / 16.2 / 240".
- App B: new paragraph "Joint pass rate under pose" (Pi3X replaces CoTracker-PCA for the control verdict; near-static rule and quality flags unchanged; unreadable non-static = failure or excluded; Default-minWM -1.2 [-15.8, +13.8], Default-MG3 +2.9 [-8.8, +15.0], both not significant; the other six baselines remain significantly below Default; ablations pca4 42.1, pca2 32.9, Batch64 54.6, Batch16 21.7, No Act Tok 32.1, No AdaLN 15.0, No Critic 11.2).
- App B: new Table 7 (tab:pose_joint): Model | PCA | Pi3X Fail | Pi3X Excl. | Unread. for Default and the eight baselines; placed after Table 6 so numbering follows citation order.

Cuts to keep the conclusion on page 8 (no numbers removed except one duplicate)
- 4.1: dropped "Trained without the critic, the same model reaches 8.8% (Table 3)." (8.8 remains in Table 3); "(165 of 240 rollouts, ...)" -> "(165 of 240; ...)"; "Ablation wedges appear in Appendix G.4." -> "(wedges: Appendix G.4)".
- 4.2: "distributional metrics such as FVD assess aggregate realism without testing whether" -> "do not test whether"; "Combining the five quality instruments, the presence of at least one flagged failure" -> "At least one flagged failure across the five instruments"; "This is an in-sample check, not an independent validation." -> ", an in-sample check."; "HF score distributions are given in Appendix" -> "(HF distributions: Appendix ...)".
- 4.3: "Stationary quality and residual animation are evaluated in Appendix K." -> "(full stationary results: Appendix K)".
- 4.4: "only ours is scored in its training domain. It gives context for our label-free model rather than ranking forms of action supervision." -> "only ours is scored in its training domain, so it gives context, not a ranking."
- Sec 5: removed "rather than restricting world-model training to simulated environments or videos collected within games"; "While our model interpolates well within the support provided, extrapolation beyond this support remains challenging, as shown in Fig. X." -> "Extrapolation beyond this support remains challenging (Fig. X)."

Number audit vs before_veteran_pass4: nothing removed (the dropped "8.8%" is offset by the new "-8.8" interval bound; 8.8 stays in Table 3). All added tokens are canonical values from the new section or table formatting/model names.
Page check (vet_build31): "recorded action labels" on page 8; page 9 starts with Impact Statement. Overfull-box count unchanged from pass 3 (9, all appendix, pre-existing). No undefined references.

## Deep clean (2026-12-10)

Brief: remove repetition, stacked hedges and clunky phrasing; then (author) write with confidence, headline phrasing, limitations stated once in the Limitations paragraph. Advocate (ad4b140298177562a) consulted on the framing.
Backup: backups/ActionForcing.tex.before_veteran_clean. Build: cln_b3 -> builds/ActionForcing_icml_20261210_v25_clean.pdf (48 pages).
Page check: page 8 has "Conclusion & Limitations", "recorded action labels" and also the Impact Statement (main text now ends with slack); page 9 starts with References. Undefined references 0; overfull boxes 9 (unchanged, appendix). No labels removed.
Number audit vs before_veteran_clean: no value gone, no new value. Duplicates removed: 63.4 (second copy in the same Sec. 4.1 paragraph), "5,000 steps" (Sec. 4.1; still in Setup), "Matrix-Game 2.0 and 3.0" list in Sec. 2 (names elsewhere), one "2" and one "0" (Sec. 2 list / refs). Added instances: "35" twice (abstract and intro: "all 35 single-axis rollouts ... that they judged", as in Sec. 4.1).

Main changes
- Abstract: opens with the result (a world model that drives forward, backward and through turns on command from unlabelled video alone, steered by coordinates found in the pixels); "At equal training compute, the critic is what makes control work" (bound kept, advocate's wording); "in readout units" once for both response and combination; "learns to drive backward"; people "confirm all 35 single-axis rollouts of our model that they judged, backward included"; "reference points, not a ranking" kept; "recover only motion axes represented in the data" moved to Limitations.
- Intro: paragraphs tightened; "Recorded commands say what a robot was told to do; pixels say what it did." opens the critic paragraph; critic sentence bounded by equal compute; results paragraph adds the 35/35 human confirmation; Scope paragraph kept once (suffices, not preferable); contribution 3 adds the GT-vs-FLIP lesson (from App. G.1: observed commands can hide a model that merely continues its context); "in readout units" once.
- Sec. 2: baseline list replaced by "the first eight serve as reference points"; latent-action and flow/track sentences tightened; pose paragraph keeps 130/1,920, design-reasoning scope and "same critic could supervise a pose-conditioned generator"; repeated "unmeasured ... suffice, not preferable" removed (kept in Scope and Limitations).
- Sec. 3: double "therefore", tanh/scaling, null-command and PCA-sign sentences tightened; duplicate auxiliary-component sentence and "no counterfactual command" restatement removed; critic parenthesis bounded by equal compute.
- Sec. 4 Setup/Comparisons: oversampling, training and action-forcing sentences merged; "suffices, not preferable" and telemetry-only-for-validation duplicates removed from Comparisons (intro states both).
- Sec. 4.1: heading "Checking the readout against people, telemetry, flow and pose"; critic heading "The critic makes control emerge at equal compute", with "when it does move it rarely follows the command ... The critic supplies direction, not just motion"; the "did not train longer / not that flow matching cannot" sentence moved to Limitations, efficiency-gain sentence kept; "tests the role of that measurement, not the choice of representation" kept; GT/FLIP paragraph retitled "Observed commands can masquerade as control" (content from App. G.1); compound-command paragraph reordered so the diagonal "consistent with a gentle curve" evidence closes it; "approximately" reduced.
- Sec. 4.2: one paragraph; in-sample disclosure, AUCs, F1 and kappa kept in one sentence; "paired fidelity untested" and motion-confound caveats moved to Limitations.
- Sec. 4.4: "In Table 2, which gives context rather than a ranking" -> "In Table 2" (ranking caveat stays in abstract, intro, Comparisons and Table 2 caption).
- Sec. 5: opens "Pixels are enough."; one Limitations paragraph listing everything untested once (previous items plus the moved ones); last line unchanged.
- Appendix: App. B generated-rollouts and pose paragraphs tightened, duplicate pose-coverage sentence cut; style-instrument weather sentence rewritten; App. J "We hypothesise, without having tested it," -> "We hypothesise".

Declined from the advocate: abstract "largely agree" -> "agree" (WorldCam's readouts differ: 68.8/60.4/66.7); new latent-action wording "not signed or anchored at zero" (a new claim about other methods).
Not changed: Figures 24 and 28, \icmlcorrespondingauthor placeholder, human-study method text. Pre-existing appendix bitrate mentions (App. on stationary results: Spearman 0.185, p=0.003, n=256; "partly confounded by native bitrate") left in place, because removing them would remove numbers.

## Memo 2 (2026-12-10): advocate memo reviews/icml_v25_20261210/defence2_memo.md

Backups: backups/ActionForcing.tex.before_veteran_memo2, backups/ActionForcing.bib.before_veteran_memo2. Build: memo2_b1 -> builds/ActionForcing_icml_20261210_v26_memo2.pdf (49 pages).
Page check: p8 has "Conclusion & Limitations", "recorded action labels" and the Impact Statement; p9 starts with References. Undefined references 0; overfull 9 (unchanged).
Number audit vs before_veteran_memo2: gone only via 5.1 cuts: 0.52 (A9, row and caption), 850 and 22,000 (A14), 13.08, 0.43, 2.2, r07/r17 values, 10^-3, 0.09 (A15/A16), 1.1 FPS (M10). New, all from CANONICAL_NUMBERS.md: 60,632 (reverse windows), 321, 288, 225 (with 0, 15, 31: human judgements against the command). "2025" is the nikulin2025 cite key.
Coordinator corrections applied: No Critic 31 of 288 (not 33); minWM 0 of 225 and Yume-1.5 15 of 225 listed in App. B so Default is not implied unique; GPU-h equality explained by the one-coefficient ablation (Sec. 3.3, Sec. 4.1, Table 24 caption); "less than 1%" -> "about 1%" (abstract, intro), and the setup's "full ~2,000-hour corpus contains only 632" corrected to "the training set contains only 632 ... about 1% of its 60,632 distinct windows" (INTERNAL_NOTES and DECISIONS.md: all 632 come from the 88-h subset); intro "The full corpus holds only about 55 minutes" -> "Those 88 hours hold only about 55 minutes ..., about 1% of the footage".

Section 3 arguments (own words)
- Abstract: "drives a city rover"; "The critic is the switch: turning off its gradient into the generator, at equal training compute, drops sign-correct directional control ..."; people "never see it move against a command"; combined commands: "they see the travel but rarely mark the turn, consistent with how rarely people mark turns of that size during forward travel in real rover footage".
- Intro: critic paragraph as one switch at identical cost; results paragraph adds "never see it move against a command"; Scope latent-action sentence per B17; contribution 3 leads with counterfactual action forcing and people confirming every single-axis rollout and the critic's effect.
- Sec. 2: B17 latent-action wording; nikulin2025 added to LAM cites; B8 sentence (sfmlearner, ppgeo, aco, citywalker, avdc); C9 "counting only rollouts that are not near-static"; M2; A16 reward-fine-tuning sentence (draft, alignprop, vader, imagereward), worded as "distil rather than backpropagate through" (not "not differentiable").
- Sec. 3.3: "No Critic still runs the teacher and trains the critic, so this coefficient is the only difference."
- Sec. 4.1: new lead paragraph "People confirm every single-axis command." (people, then flow/pose, then real footage; 0 of 321 vs 31 of 288); new paragraph "The diagonal turn is gentle, not missing." (94/97/100% travel, 10 of 36 turns, Pi3X passes all 71, flow from first second, 0.310-0.523 vs 0.354, real-footage 23% vs 80%, "consistent with"; M3 reframe: similar rates within the study's precision, fail differently); M4 cut; critic paragraph adds the GPU-h reason; M5; diagonal sentence removed from compound-commands paragraph (now in the diagonal paragraph).
- Table 1 caption: pointer to human pass rates (C14).
- Sec. 4.2: M6, M7, pointer to drop-one table. Sec. 4.3 leads with the no-op contrast. Sec. 4.4: A18 wording.
- Sec. 5: adds people confirming every single-axis rollout; M8, M10 cut; M9 rephrased; "whether larger turn components would be visible is untested" kept here only (cut from App. B).
- Appendix: A1-A18 applied as listed (A9 row dropped; A16 one sentence in the tab:anim caption); A19 three repeats cut, HF definition once; B15; B16; C11/A11 in I.5; F1 counts sentence in App. B human results.
- Bib: oasis2 year 2025; mbra as @article with arXiv journal; {{HunyuanWorld Team}}; new entries draft, alignprop, vader, imagereward, sfmlearner, ppgeo, aco, citywalker, avdc, nikulin2025.

Declined
- F2-F4 (104 of 108, 34 of 108, minWM/Yume diagonal medians, Wilson [90.1, 100]): not in CANONICAL_NUMBERS.md.
- A19 Table 26 Default-MG3 intervals for style, geometry, conjuration: not in CANONICAL_NUMBERS.md.
- "only ours is trained without action, pose or control signals" (M3 suggestion): an unverified claim about the baselines.
- "our teacher ... is not differentiable" (A16): CoTracker is a network; wrote "distil rather than backpropagate through".
- A14's "16 models, 288 rollouts each": numbers not used; sentence kept without them.
- Optional space cuts (VLM paragraph fold, shorter response paragraph): not needed for page 8.
- FACT items (A9 city overlap, A14 earlier encoder, B12 tau handling, C2 matching rule): need the authors. Table 2 ordering: declined per memo.
To verify: citywalker and nikulin2025 author lists (entered as first author + others); all new bib details.

## Facts (2026-12-10): four facts for reviewer questions (CANONICAL_NUMBERS.md "Facts for reviewer questions")

Backup: backups/ActionForcing.tex.before_veteran_facts. Build: facts_b1 -> builds/ActionForcing_icml_20261210_v27_facts.pdf (50 pages).
Page check: p8 has "Conclusion & Limitations" and "recorded action labels"; p9 starts with "Impact Statement". Undefined references 0; overfull 9 (unchanged).
Number audit vs before_veteran_facts: no value gone or new (city counts 10, 9, 6, 5, 1 and 2,577, 29, 30, -0.15 already occur).

1. Test cities: abstract "held-out rover rides, nearly all from cities never seen in training"; Sec. 4 evaluation "nearly all in cities never seen in training" plus "No test ride is among the 2,577 training rides, and 29 of the 30 scored contexts come from five cities absent from training (Wuhan, Manila, Taipei, Muncie and Fort Pierce); the last is a different ride in Stockholm ... Every control and quality number we report is therefore measured almost entirely in unseen cities."; Sec. 5 para 1 "measured almost entirely in cities the model never saw"; "held-out cities" removed from the untested list; App. F.1 lists training and test cities with counts.
2. Reverse windows: Sec. 4 Setup and App. E now "found by scanning the training rides" with the -0.15 averaged-throttle criterion and "no telemetry or recorded commands"; "earlier version of our throttle coordinate / unsupervised action encoder" and "manual inspection" removed. Counts unchanged.
3. App. E critic paragraph: L_act applied at every training noise level; timesteps uniform over the scheduler's training timesteps, shared within each three-frame block, no restriction; critic conditioned on the block's noise level.
4. App. H.4: relocation matching is per command (same context, same command, eligible reference endpoints plus four real frames of the conditioning span).

## Memo 3 (2026-12-10): advocate memo reviews/icml_v27_20261210/defence3_memo.md

Backup: backups/ActionForcing.tex.before_veteran_memo3. Build: memo3_b3 -> builds/ActionForcing_icml_20261210_v29_memo3.pdf (50 pages).
Page check: p8 has "Conclusion & Limitations" and "recorded action labels"; p9 starts with "Impact Statement". Undefined references 0; overfull 9.
Number audit vs before_veteran_memo3: no new value. Gone only via section-5 items: 2.72 (X4), Animation column values incl. 1.4, 6.2, 2.8 (X10); reduced counts from X5, X6 (4-18 deg history), X10 caption (n=31/30/25, r=0.50). Ablation reversal numbers (20-30%, 0%, 30 rollouts) moved from Sec. 4.1 to App. G.3, not removed.

Section 3 arguments
- Abstract: S1 critic sentence ("without the critic the model mostly stands still, and when it moves it follows the command in 45.3% of rollouts against 99.2%"); S2 diagonal sentence ("see the commanded travel in 94-100% of windows and, consistent with real rover footage, rarely mark a turn that gentle").
- Intro: generalisation clause (trained only on commands its footage implies, follows commands chosen regardless of the context's motion, never seen in training); "nearly all in cities it never saw"; impact sentence after Scope ("The recipe asks only that egomotion dominate the tracked motion of a corpus; given that, it supplies a control interface, a motion critic and a counterfactual test without a single label"); contribution 3 adds the visible-motion floor.
- Sec. 3.2: 85.7% of sensor-confirmed reversing windows marked reverse. Sec. 3.3: S3 "generalisation, not fitted behaviour".
- Sec. 4 Setup: fixed noise sequence seed(b)=1234+b reused for every context and command, so the command is the only changing input.
- Sec. 4.1: visible-magnitude floor sentence; diagonal paragraph restructured (travel first, every disagreement a turn not marked, 10 of 36 without "only", Pi3X/flow/size evidence, "consistent with" real footage, minWM readout 80.0 vs people 64.0, people pass our label-free model at the same rate within the study's precision as minWM (camera poses) and Yume-1.5 (commands from estimated camera trajectories), different failure modes); E1 "Most No Critic rollouts are near-static"; S6 response paragraph leads with extrapolation beyond -0.3, no "nonlinearly"; compound commands reduced to one summary ("fails at most 7% of any backward command") plus backward-turn readouts 96.7/98.3/95.0; baseline-by-baseline sentences moved to App. F.2; minor-ablation reversal sentence moved to App. G.3.
- Sec. 4.2: Default never flagged for conjuration; conjuration flags none of 32 real continuations. Sec. 4.3: method sentences moved to App. K; 6% stated as the real-continuation flag rate against Default's 0 of 32; "Directional control does not automatically bring stationarity" cut for space.
- Sec. 5: adds "never saw it move against a command"; S8, S9, S10 cut.
- Appendix: X1-X14, X16, X17 applied (X10: Animation paragraph, column and caption sentences removed; Movement kept); E2 (ORB + RANSAC bold as deployed, DINOv2 unbolded); kappa explanation moved into the tab:human_direction caption; App. F.1 selection rule (32 non-moving windows with the lowest mean egomotion from rides never in the training manifest, one per distinct ride).

Declined / not used
- "the only model with 35/35" and any ranking over minWM or MG3 (coordinator override).
- Code or model release sentence (author's decision).
- Table 26 Default-MG3 intervals for style, geometry, conjuration (do not exist).
- K1 Wilson [90.1, 100] and the "26 disagreements" count: not in CANONICAL_NUMBERS.md (used the paper's "every disagreement is a diagonal").
- X15 (relabel tab:val_hf rows): needs the authors to state what "original analysis" used.
- "Against command" column in tab:human_direction and Fig. 2/6/17/32 enlargement (A12): no page room in main text; counts are in App. B text.
- §3.0(b) one-sentence evaluation-strength summary and (d) threshold-not-tuned clause: no page room.

## Round 2 (2026-12-10; defence memo 4, sections 3 and 5 plus genuine errors; build v30_round2)
Backup: backups/ActionForcing.tex.before_veteran_round2.
- Abstract (366 -> ~300 words): human parity as a headline result (63.4 vs minWM 64.0 and Yume-1.5 66.0, "as often as ... within the study's precision"); critic switch with readout and people; composition "as camera pose confirms" ("in readout units" kept for magnitude only); diagonal sentence now says the rarely marked diagonals turn by about the commanded amount; cut the decoder-tracker detail, the real-footage sentence and "targeted control and quality diagnostics". The 45.3 vs 99.2 clause was cut for space (still in Sec. 4.1).
- New main-text Table (tab:control_evidence): readout/flow/pose over 240 and people pass [Wilson CI], single-axis, diagonal, against-command counts for Default, No Critic, minWM, Yume-1.5. Paragraph numbers that the table carries were removed from the text.
- Sec. 4.1: the "efficiency gain rather than a necessity" sentence is replaced by the guidance fact (no action dropout, so no unconditional branch for CFG) and the four-common-direction training-curve evidence (FLIP negative from step ~1,000 to 5,000 while GT stays positive). Diagonal argument: FL 0.354 / BL 0.310 vs commanded 0.354, 1 of 21 passed; FR/BR 0.523/0.507, 9 of 15 (marked as computed); gyroscope at half the rotation rate. Near-static rule against people (AUC 0.967; no Default rollout flagged; stricter than people on minWM) added to the criterion; full numbers (88.9%, 56/36/33, minWM 10 flagged with motion seen in all 10, No Critic 45/34/33) in a new App. B paragraph. Criterion and people sentences rephrased (S8, S9). Retitled the people paragraph.
- Pose argument recast as a principle (Intro Scope and Sec. 2): readout must return a value in command units on every generated sample from the first step; defining the action as the measurement guarantees both; 130 of 1,920 from converged released models; "design principle, not a measured comparison"; "same critic could supervise a pose-conditioned generator, given a pose readout that succeeds on every sample". Cut the "Estimated pose is a viable action source" sentence (S3). Added the precondition check (PCA spectrum and component fields before training).
- Sec. 3: "how far" rephrased (S16); added that L_act reaches the generator only through x_clean because y is data.
- Setup/Comparisons: ERR-4 (60,632 distinct windows; "about 1% of them"); FPS bookkeeping moved to App. F.1 (S5); "Default and No Critic share" the noise sequence; cut S6 and S7.
- Conclusion: composition confirmed by camera pose; parity clause; cut S11-S14. Impact: "including of recognisable public places".
- Genuine errors: ERR-1 (Fig. 2 caption to Fig. response_steer), ERR-2 (Sec. 4.2 and App. H.4 drop-one wording), ERR-3 (sigma scale vector, nu command norm, e_max threshold), ERR-4.
- Appendix: X1, X2, X4, X5, X8 cut; X3, X7, X9, X10 rephrased; A-W6 single-run wording in four places (G.1, G.2, two figure captions); per-diagonal readout medians added to App. B.
- Declined: X6 (HF row relabel needs the authors to confirm what "original analysis" used); contribution-2 "action is the measurement" clause, intro parity clause, Sec. 4.4 near-stasis clause, LingBot 86/90 and the Still-rate clause (page budget/optional); "confirm all 35 ... Wilson [90.1,100]" not added (not canonical).
- Checks: main text ends on page 8; 0 undefined references; 9 overfull boxes (unchanged). Number audit: removed only 0.10, 3,600, 42 (X5), 0.995 (X8), 1.11 (X1); added only canonical 0.507, 0.967, 88.9.

## Round 3 (2026-12-10; defence memo 5, all sections; critic-led rewrite; build v31_round3)
Backups: backups/ActionForcing.tex.before_veteran_round3_20261210, backups/ActionForcing.bib.before_veteran_round3_20261210.
Build: builds/v31_round3/src/ActionForcing.pdf (copy: builds/ActionForcing_icml_20261210_v31_round3.pdf). Main text ends on p8 (Conclusion & Limitations and "recorded action labels" on p8, Impact Statement on p9); 0 undefined references or citations; 9 overfull boxes (unchanged).
- Critic as the paper: new title "Action Forcing: A Latent Egomotion Critic Makes World Models Controllable from Unlabelled Video"; abstract rewritten critic-first (286 -> ~210 words): the critic is the result; the construction applies to any action space measurable on generated video; PCA is the label-free instance; ablation led by pose 97.9 -> 16.2 and people 35/35 vs 5/32; parity sentence, readout-unit magnitude and "reference points, not a ranking" removed (M1-M3); joint-test sentence "cannot separate it from the two strongest of eight ... above the other six".
- Intro: "one idea" = supervise rendered motion in command units; critic paragraph leads with "The critic is what makes control work" plus the teacher-forcing copycat mechanism (new citations dehaan2019causal, wen2020copycat; authors please verify bib entries); A-W4 sentence (standstill + held-out moving windows). Scope rewritten as portability (M6-M8). Contributions reordered: 1 drop-in critic, 2 training-free action space, 3 counterfactual evaluation (turning grows with commanded turn under pose).
- Sec. 2: pose/latent-action paragraph recast as generality ("applies to them unchanged, given an estimator that reads every generated sample"; "We do not compare instruments"); M9, M10 cut; ControlNet++/reward fine-tuning novelty contrast. Pi3X 130/1,920 now only in App. B.
- Sec. 3: method opening; "The critic is the core of the method"; new paragraph "Using the critic with your own action space" (readout, target, critic step, generator step; other readouts applicable by construction, not measured); M11 rephrased; gradient-path argument moved before input shuffling (M12); inductive-bias paragraph shortened.
- Sec. 4: from-rest rationale; ERR-3 (pose measures turn size, people test visibility); critic paragraph first, retitled "The critic turns copying into control", with GT/FLIP definition merged in; M16 replaced by the training/sampling complement sentence (CFG doubles denoiser evaluations; neither model uses guidance); M17 "the ablation isolates the critic". People paragraph retitled "People and camera pose agree on what the model renders"; ERR-1 wording (right 0.69 vs commanded 0.71, 9/15; left 0.34, 1/21); stratified parity (diagonals 10/36, 8/25, 11/25; overall 63.4/64.0/66.0 not distinguishable). New Table tab:dose (Pi3X median turn per turning command, people passes; pure turns "all"). Fig. 2 moved to App. F.3 (response protocol). Table 1 transposed (models as rows). "Observed commands can masquerade" paragraph folded into the critic paragraph; real-footage AUC sentence and "three models fail differently" sentence removed from Sec. 4.1 for space (both remain in App. B).
- Sec. 4.2: first sentence tied to copying. Sec. 5: critic-led opening; composition "in proportion on the right, about a third as far on the left, as camera pose shows"; M21 parity -> joint-test sentence; M22, M23 cut; added "actions that leave the camera still, such as manipulation"; "supervised" emphasised.
- ERR-2: No Critic diagonals 0/32 -> 1/32 in tab:control_evidence and tab:human_direction (no prose said 0). ERR-4 duplicate sentence cut. App. B: ERR-1 replacement (Pi3X per-command turns, readout squashing explanation, asymmetry description), X1 clause cut, X2 rephrased (yaw r=0.72 pose, 0.85 flow), X4 cut, X8 rephrased. X6 caption single-run wording.
- Declined: Wilson [90.1,100] and reweighted 63.9 (computed, not canonical); "roughly +-15 points" (computed); X7 HF row relabel (needs authors' fact); critic noise-level sentence (A W9) and the Sec. 2 copycat sentence (space; the intro carries the citations); pure-turn people counts 12/12 and 6/6 (not canonical; table says "all", from 35/35).
- Numbers added (all from CN "Two-point dose-response" or the corrected human-study line): 0.69, 0.71, 0.34, 55.8, 52.8, 48.4, 28.3, 18.1, 17.7, 1/32. Removed from main text only (still in appendix): 0.310, 0.507, 0.523, 0.980, 0.901, 56 (clips), 130, 1,920, minWM 44%. No number removed from the paper entirely.

## Round 4 (2026-12-10; defence memo 6, all sections; build v32_round4)
Backups: backups/ActionForcing.tex.before_veteran_round4_20261210 (+ .bib). Build: builds/v32_round4/src/ActionForcing.pdf, copied to builds/ActionForcing_icml_20261210_v32_round4.pdf. "Conclusion & Limitations" and "recorded action labels" on p8, Impact Statement on p9; 0 undefined references; 9 overfull boxes (unchanged).
- Claim form everywhere: "at equal compute, the critic is the difference between control and copying" (abstract, intro, contribution 1); necessity wording removed (M7). Title: "... A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model" (M1).
- Generality replaced by the critic's two requirements (a reading on every generated sample from the first step; commands in the readout's units): abstract (M2), Scope (M8a/b), contribution 1 (M9), Sec. 2 (M12a/b, with Pi3X 130 of 1,920 as the fact that a pose estimator does not always read), Sec. 3 opening (M13), recipe retitled "What the critic needs from an action space" (M14a/b; ERR-3 step 4 now lambda_act L_act).
- "Composable" dropped as a claim about the model (M6, M11, M19); contribution 3 now states the measured result (pose 97.9%, turning grows with the commanded turn, null command holds still) (M10). Abstract diagonal sentence cut (M4); joint-test sentence names minWM and Matrix-Game 3.0 (M5). ERR-3 abstract: "Switch off the critic's gradient into the generator".
- New Sec. 3.3 paragraph "What the critic adds over other remedies for copying": teacher-forcing copying as a low-loss solution of Eq. 1 (labelled design reasoning); CFG (same L_flow, rescales the learned action dependence of Eq. 11, extra denoiser pass at sampling, can be combined with the critic); flip augmentation (command is again the chunk's own motion; throttle unchanged); context noise; longer training (same objective); direct decoder/tracker gradient and offline regressor as other estimators of the critic's signal. Eq. 1 now labelled eq:flow_loss. Sec. 2 adds that the critic uses the measurement's values only.
- Intro: B's inversion ("Labels do not prevent this ..."); action forcing defined; moving-context evidence incl. forward-moving windows told to reverse. Sec. 4.1: ERR-1 ("rarely" removed); CFG sentence replaced by a pointer (M16); inversion sentence; "confirm all 35"; "(0 of 321; No Critic 31 of 288)"; "Response follows the data support" replaced by "Against the context's motion" (Figs. response_flip, response_steer, following_nocritic), "weaker than forward throttle" cut (M17).
- Sec. 4.2: M18 replaced by "21 to 138 of 240" and 165 near-static. Sec. 4.4 second half compressed (threshold/HF-LSO/drop-one: other six stay significantly below; details App. L.3). Sec. 5: "signed coordinates"; joint-test clause names minWM and Matrix-Game 3.0. Compound-commands paragraph: backward-turn readout percentages removed for space (still in App. B).
- Appendix: ERR-2 (HF frames resized to 832x448); X1 clause cut; X2 Eq. 9 display cut; X4 repeated caption text cut; X5-X7 "in these single runs".
- Not applied (blocked/open): X3 Fig. 7 diagonal sentence, X8 HF row history, quality-set labellers, 100-rollout subset; Wilson [90.1,100], x6.6, "below six of eight" (computed, not canonical); "only model people confirm on every single-axis rollout". Optional items skipped for space: critic noise-level clause (A-W5), K4 note in the dose-table caption, qualitative strip.
- Numbers: added to main text 138 (and 21 reused as No Critic's joint count), 130 and 1,920 (moved up from App. B). Removed from main text (all still in the appendix): -0.7, 39-70 and 55-60 (threshold ranges), 21 threshold settings, 96.7/98.3/95.0 (backward-turn readouts), one each of 98.8/14.2 (intro parenthetical). No number added to or removed from the paper as a whole.

## Round 5 (2026-12-10; defence memo 7, all sections, with coordinator corrections; build v33_round5)
Backups: backups/ActionForcing.tex.before_veteran_round5_20261210 (+ .bib). Build: builds/v33_round5/src/ActionForcing.pdf, copied to builds/ActionForcing_icml_20261210_v33_round5.pdf. "Conclusion & Limitations" and "recorded action labels" on p8, Impact Statement on p9; 0 undefined references; 9 overfull boxes (unchanged).
- Abstract (ERR-1): parity sentence first (63.4 vs minWM 64.0 and Yume-1.5 66.0; minWM conditioned on camera poses, Yume-1.5 on commands quantised from estimated camera trajectories, as the paper states), then the joint test with the out-of-domain condition for the six below.
- Sec. 3.3 paragraph replaced ("Why the critic removes copying, and what other remedies change"): No Critic as the L_flow-only member with the same a, critic and cost; L_act read from Eq. 9 and labelled as a reading, not a measurement; guidance/flip/noise/longer training all train L_flow alone; No Critic's FLIP agreement negative from about step 1,000 to 5,000 on the four common source motions (named); Default follows the flipped command by the end of training, confirmed by the step-5,000 benchmark (1.2%). No Fig. 8 step numbers. Regressor/decoder-gradient as other estimators; No Critic not cited as a regressor test.
- Sec. 4.1: every No Critic FLIP statement now says "on the four common source motions" (critic paragraph names them; "Against the context's motion" paragraph). Six-run sentence (critic + AdaLN runs fail at most 7.5%; No Critic the only run without the critic's gradient). Parity sentence ("the study cannot order the three"; minWM diagonals carry full yaw, people miss their travel). Compound paragraph "Under the readout". Table 2 caption readout-only + pointer that people cannot order Default, minWM, Yume-1.5. Table 3 caption "rollouts treated as independent".
- Sec. 4.2 (ERR-2, ERR-3): opens with what people judged (style 20/100, geometry 36/100, relocation 18/97, conjuration 15/37 enriched, HF 13/112; 97 rollouts for any visible error), then instrument agreement (AUC 0.68-0.78, F1 0.89, any-flag vs any-visible-error 74% of 97, kappa 0.40, in-sample); drop-one stated as an invariance ("never places Default significantly behind minWM or Matrix-Game 3.0"). Annotator identity for the quality set not added.
- Table 4 gains the No Critic row; caption "differences hold for this protocol" and points to the human checks. Table 5 moved to App. G (after tab:control_ablation), labels kept. Sec. 4.4 "so the test cannot order the three models". Sec. 5: parity with minWM; "in eleven cities"; one evaluation-limits sentence.
- Cuts for space: intro "Blinded annotators confirm all 35" line (abstract and Sec. 4.1 carry it); Sec. 2 self-supervised geometry/pseudo-label sentence; intro telemetry lag/missing-time detail (0.4-1.0 s, 12%; in App. B); Ablations learning-rate clause; Sec. 4.2 conjuration-on-real-continuations sentence; LingBot/MG3/ABot reference-membership clause; dose-table caption ratios (still in text) and the "35 single-axis" caption clause.
- Not applied: App. H.6 HF "agrees less than the original reference" (touches the unconfirmed HF row history); optional readout-asymmetry sentence (0.48/0.76 are computed, not canonical).
- Numbers: added to main text: 20/100, 36/100, 18/97, 15/37, 13/112 and 97 (quality annotations, from Appendix Table 18), 63.4/64.0/66.0 in the abstract, 1.2% in Sec. 3.3, 7.5% in the six-run sentence. Removed from main text (still in the appendix): 0.4-1.0 s, 12%, the ablation rows of Table 5 (now App. G), "32 real continuations". No number added to or removed from the paper as a whole.

## Round 6 (2026-12-10) -> v34 (clarity pass; builds/ActionForcing_icml_20261210_v34_round6.pdf)
Backup: backups/ActionForcing.tex.before_veteran_round6_20261210 (+ .bib).
- Abstract rewritten: 180 words, 4 numbers (1.2% vs 85.8% control failure with/without the critic; people 63.4% vs 9.4%). Leads with the critic; no minWM/joint test/sign-correct/conjuration; keeps the reverse-footage hook in words ("almost never reverses in its training video"); parity clause "conditioned on camera poses or on commands quantised from estimated camera trajectories".
- Algorithm 1 (Sec. 3.3): one training step, sample -> one-step estimate -> teacher readout (Eq. 6) -> critic update (Eqs. 7-8) -> generator update through the frozen critic (Eqs. 9-10), No Critic sets lambda_act=0. Uses the paper's symbols (x_t, t = tau, T_8, sg, D_phi, D_phibar). Lead-in sentence: L_act applies at every training noise level and the critic is told the level through tau (canonical "Facts for reviewer questions").
- Table tab:control_evidence rebuilt as the compact Default-vs-No-Critic check table (Tracks/Flow/Pose over 240; people pass; single-axis counts), minWM and Yume-1.5 kept as reference rows; now cited first ("The critic turns copying into control"). Merged, not added.
- Coined terms: copying defined at first use in the intro ("continuing the motion of the input frames instead of following the command"); action forcing defined in intro; near-static replaced by "stands still" in Sec. 4 and both captions; conjuration and HF defined in plain words at first use in Sec. 4.2; "Peer-relative" replaced in the Table 4 caption; "joint test" in Sec. 5 replaced by "joint pass rate"; family-balanced and sign-correct no longer appear in the main text.
- Plain facts added: pass rule paragraph ("Pass rule."); critic loss at every noise level (Sec. 3.3); kappa = 0.00 because the readout passes all 71 of Default's study rollouts; contexts = lowest-mean-egomotion windows from rides never used in training, one per ride; "We wrote the mapping from each compass command to each model's released ... interface, extending some interfaces, for example with backward pose sequences for Astra"; wet-lens exclusion stated in Setup.
- Intro phrasing (B): "Pixel-measured action labels on every training chunk do not prevent this: No Critic, our model without the critic, has them and still copies."
- Sec. 4 appendix pointers: at most one per paragraph; appendix tables cited in order (Table 4 caption now points to the ablation appendix section instead of tab:quality_ablation).
- Figures 31/32 enlarged: Fig. 31 now full-width with the two panels side by side; Fig. 32 recomposed from the same image as a 5x3 grid (Figures/stationary_wedges_5x3.png, panels cropped from stationary_wedges.png, no new data) at 0.92 textwidth.
- \clearpage before the Impact Statement so it starts on p9 (main text now ends with space on p8).
- Numbers moved out of the main text (all still in the appendix): Setup 3,792/63,792 windows, batch-size epoch equivalents (1.25/2.5/5), seed(b)=1234+b, 256 directional rollouts, -0.354 diagonal backward component, city names; No AdaLN backward 7.8% vs Default 97.8% and No Critic moving-rollout flow/pose rates 53.3%/52.0% (added to App. G "Batch-Size and Critic-Supervision Ablations" together with 45.3%/75/99.2%/239, which remain in the main text too); people overall difference +57.9 [+43.0, +71.5]; 0/321 and 31/288 window judgements; 94-100% diagonal travel; gyroscope half rate; Wilson intervals and diagonal/against columns of tab:control_evidence (App. Table tab:human_direction); minWM 8/25, Yume 11/25 diagonals; HF leave-self-out pointer. No number removed from the paper as a whole (audit: only the \hphantom artefacts 04.4/09.4 differ; 4.4/9.4 remain in App. Table tab:human_direction).

## Round 6d (2026-12-10) -> v34d (parity wording + label lag; builds/v34d_parity_lag)
Backup: backups/ActionForcing.tex.before_parity_lag_20261210 (v34c state).
- Abstract: "People pass our rollouts at a rate not distinguishable from minWM and Yume-1.5, which train for over twice as many steps with explicit camera-pose or command labels."
- Sec. 4.1 "Overall" sentence: short form naming minWM (camera poses of reconstructed and rendered scenes) and Yume-1.5 (keyboard and mouse commands derived from camera trajectories), over twice as many steps; pointer to Appendix app:baseline_controls (the subsection that holds the minWM and Yume-1.5 interface paragraphs; app:evaluation_protocol is its parent section).
- App. baseline interfaces: minWM 11,200 steps at batch 32 (5K + 4K + 2K + 200) [minwm]; Yume-1.5 10,000 iterations at batch 40 + 600 Self-Forcing [yume]; Default 5,000 steps at batch 32, LoRA on frozen Wan2.1-1.3B.
- Conclusion: "...not distinguishable from minWM and Yume-1.5, both trained for over twice as many steps with explicit camera-pose or command labels, and its joint pass rate cannot be separated from those of minWM and Matrix-Game 3.0."
- Intro: two data-cleanliness problems of the recorded commands (variable 0.4-1.0 s lag; drop out for about 12% of driving time; App. readout validation), pixel coordinates have neither.
- No cuts needed (p8 had space). Numbers: added 11,200 and 10,000 (coordinator-verified facts); 0.4-1.0 s and 12% copied into the main text from the appendix; none removed.

## Round 6f (2026-12-10) -> v34f (confident scope; builds/v34f_confident)
Backup: backups/ActionForcing.tex.before_confident_scope_20261210 (v34e state).
- Intro Scope paragraph replaced with the defender's text ("The critic needs no action labels, and most video has none. ... without a single label.").
- Limitations paragraph replaced with the defender's text ("Tracked-pixel PCA recovers the egomotion axes ... each model is a single training run.").
- Tone echoes recast: Sec. 3 opener "Section~\ref{sec:pca} gives the label-free instance we use." -> "Section~\ref{sec:pca} builds one from tracked pixel motion, with no labels."; Conclusion last paragraph "a world model can learn to follow commands" -> "a world model learns to follow commands". No other echoes of "fall outside this setting", "not whether unlabelled video outperforms" or "the instance we evaluate" remain in the main text (those were only in the old Scope paragraph). Appendix untouched.
- Numbers: none lost (set and count audit against the backup); none added.

## Round 6g (2026-12-10) -> v34g (Related Work rewrite; builds/v34g_related)
Backup: backups/ActionForcing.tex.before_related_work_20261210.
- Replaced "Actions recovered from video" through "...flow, camera pose and people." with the defender's two paragraphs (rw_new.tex) verbatim: "Actions recovered from video" (neutral survey, one positioning sentence) and "Perception models as training signals" (one critic contrast). All 23 citation keys kept.
- Numbers: Pi3X "130 of 1,920" leaves Related Work; still in App. readout validation (now L1148). Count drops only 130 (2->1) and 1,920 (3->2); nothing else lost or added.
- Page: Conclusion & Limitations and "recorded action labels" still on p8; Impact Statement on p9.

## Round 6i (2026-12-10) -> v34i (Sec. 3.3 cleanup; builds/v34i_sec33)
Backup: backups/ActionForcing.tex.before_sec33_cleanup_20261210 (v34h state).
- (1) Conditioning paragraph rewritten formally (conditional regressor of rendered motion given commanded motion; y is data so the loss reaches the generator only through x_clean; shuffling 91-96% vs 2-6%).
- (2) Eqs. latent_action_loss and generator_objective merged into one: L_gen = L_flow + underbrace{lambda_c MSE(y_hat_{1:2}, y_{1:2}) + lambda_s MSE(y_hat_{3:8}, y_{3:8})}_{L_act}, lambda_c = 0.3, lambda_s = 0.1 (config: guidance weight 0.3 x extra-dim weight 0.3333 = 0.1). Label kept: eq:generator_objective; eq:latent_action_loss removed. Repointed refs: conditioning paragraph, Algorithm 1 step 5, copying paragraph, App. implementation (critic regression). All lambda_act replaced (main text, Algorithm 1, App. implementation now states 0.3 and 0.1, Table compute caption lambda_c = lambda_s = 0).
- (3) Post-3.3 paragraphs rewritten as three point-first paragraphs: "What a readout must provide.", "Why the critic stops copying.", "Other remedies train L_flow alone." CFG formula dropped; eq:action_flow_difference ref kept.
- (4) "Action guidance" replaced by "Classifier-free guidance"; plain clause added: "We use no classifier-free guidance; it could be combined with the critic, which acts only in training."
- Numbers: 0.3333 leaves the paper (intended; replaced by 0.1); nothing else lost; nothing new.

## Round 6l (2026-12-11) -> v34m (Figure 2 integration; builds/v34m_fig2_place)
Backup: backups/ActionForcing.tex.before_fig2_integration_20261211.
- fig:critic_step moved to the start of Sec. 3.3 ([t]); lands top of p4 right column, directly above the 3.3 heading. Referenced in the first paragraph ("Figure 2 shows one training step."); late "Figure 2 summarises one training step;" removed (noise-level clause kept).
- Teacher paragraph condensed (frozen-teacher motivation + T_8 step list folded into one sentence); one-step estimate notation aligned with Eq. 1 (v_theta(x_t,t,c,a)).
- Removed duplicate "No gradient passes through the decoder or the readout, and nothing runs at inference." (facts kept in teacher paragraph and in "Teacher and critic are used only during training and add no inference-time cost.").
- "Other remedies": "the critic needs neither a decoder gradient nor a differentiable readout, and is fitted online..." -> "the critic is instead fitted online..." (non-differentiability kept in "What a readout must provide").
- Numbers: none lost, none added. Page: C&L and "recorded action labels" on p8, Impact on p9.

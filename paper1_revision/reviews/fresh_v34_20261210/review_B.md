# Review: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

## 1. Summary

The paper fine-tunes a pretrained video DiT (Wan2.1-T2V-1.3B with LoRA) into an action-conditioned, autoregressive world model using about 88 hours of FrodoBots city-rover video, with no recorded actions, telemetry or camera poses. It makes two linked contributions.

First, an action space that needs no training. CoTracker tracks a fixed 10x10 grid over each 0.6 s chunk, and PCA is run on the stacked 200-dimensional displacement vectors. The two leading components (58.2% and 20.2% of variance) work as signed "throttle" and "yaw" coordinates, after per-component scaling and tanh squashing. The paper checks them against rover wheel speed, gyroscope readings, blinded human labels, optical flow and Pi3X pose (Sec. 3.2, Fig. 1, App. B, Tables 5-6).

Second, and this is the main methodological claim, a "latent egomotion critic" (Sec. 3.3, Alg. 1). At every training step, the generator's one-step clean estimate is decoded, tracked and projected onto the eight leading PCA components. That frozen, non-differentiable readout is the target of a 3D-CNN critic, which is trained online on the latent, the flow time and the real chunk's code. The generator is then trained through the frozen critic toward the real chunk's code (Eq. 9, lambda_act = 0.3). The paper argues that under teacher forcing a conditioned generator can lower its loss by continuing the context's motion ("copying"). Supervising the motion the generator actually renders removes that shortcut.

The evaluation, "action forcing", takes 32 low-egomotion held-out contexts (29 of the 30 scored ones come from cities absent from training) and continues each for 6 s under eight compass commands and a no-op. Control is scored by the sign of the CoTracker-PCA readout, cross-checked with Farneback flow, Pi3X pose and five blinded annotators. Quality is scored by five instruments validated against human labels (style, geometry, relocation, conjuration, high-frequency loss). The paper also compares against eight released world models through their native interfaces.

The central result is an equal-compute ablation (Table 1, Table 3). Removing only the critic's gradient into the generator (No Critic) raises control failure from 1.2% to 85.8%, and humans pass 63.4% vs 9.4% of rollouts. Against external models, the joint pass rate (57.5%) cannot be separated from minWM (58.3%) or Matrix-Game 3.0 (54.2%), and is well above the other six (Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

- **A clear, well-isolated main finding.** Default and No Critic share data, action coordinates, teacher, critic training and cost (862 vs 857 GPU-h, Table 28). Only the critic's gradient into the generator differs. The effect is large (control failure 1.2% vs 85.8%, Table 3), and four readouts that use different machinery agree on it: tracks, flow, pose (97.9% vs 16.2%) and people (Table 1, Table 9).
- **The diagnosis of copying is convincing.** The GT-vs-FLIP training-time probes (Figs. 7-9, 12) show the failure mode directly. Under No Critic, agreement with the observed command rises while agreement with the sign-flipped command stays negative on the common source motions (Fig. 9). The tokens-only ablation (Fig. 10) shows that GT agreement alone can pass continuation off as control. For the latent-action and world-model community this is a useful and transferable methodological point: agreement with observed commands under teacher forcing is not evidence of control.
- **A sensible, signed, origin-anchored action space.** For the critic, it matters that the action space can be read back from generated video by the same pipeline that labels the training data, with a defined zero (Eq. 5). That is a real advantage over discrete latent-action codes or IDM embeddings, which lack ordering and an origin (Sec. 2, App. A). The validation against telemetry and people is thorough: AUC >= 0.96 for direction on both axes (Table 5), and 85.7% of sensor-confirmed reversing windows map to negative throttle (App. B).
- **Generalisation from scarce data.** Reverse motion is about 1% of the data (632 windows, Sec. 4). The model still reverses on held-out contexts with 0% backward failure under the readout (Table 3), and response curves extend beyond the reverse training support (Fig. 5, Fig. 17a).
- **Careful, honest evaluation reporting.** The paper states its circularity risk, that the readout is also the training teacher (Sec. 5). It reports where people and the readout disagree (Table 7, kappa 0.00 for Default). It reports bootstrap intervals and threshold sweeps (App. L.3, Tables 29-30), and it states that the instruments are validated in-sample and that each model is a single run. The baseline-interface mappings, turn-matching and text-prompt neutralisation are fully specified (App. F.2, Tables 13-15). I would trust the reported numbers.

### Weaknesses

- **(Major) The critic is not compared with the most obvious non-online alternatives, so its necessity is argued rather than shown.** The paper says (p. 5, "Why the critic removes copying...") that a motion regressor fitted to real latents, a gradient through decoder and tracker, classifier-free guidance on the action, flip augmentation, context noise and longer training either supervise something else or leave the copying solution intact. None of these is run. The two that matter most for the novelty claim are:
  - (a) A frozen latent inverse-dynamics regressor trained on real latents and used as the action-reconstruction loss. This is the standard "action/IDM consistency" remedy used in action-conditioned video generation.
  - (b) Action CFG on the No Critic model.

  Without (a), it is unclear how much of the gain comes from *online* distillation on the generator's own one-step estimates, which is the claimed novelty, and how much from simply adding any rendered-motion loss on x_hat_clean. Related work on reward fine-tuning (Sec. 2) is positioned only against differentiable rewards. Latent reward models and auxiliary IDM losses on generated frames are not discussed.
- **(Major) Control is clearly established for single axes, less so for combined commands. The headline readout numbers overstate it.** The readout passes 100% of Default's study rollouts, while people pass 63.4% (Table 7), and every disagreement is a diagonal (10/36 human passes, Table 1). The paper argues convincingly that people under-perceive turns during forward travel (Table 8). But pose shows a real left/right asymmetry: left diagonals turn 17.7-18.1° against 52.8° for a pure left turn, while right diagonals turn 28.3-48.4° (Table 2, App. B). Combining throttle with steering is therefore partial on the left side. The readout is sign-only, so the 1.2% failure rate (Tables 3-4) does not capture this. "Combines throttle with steering in the commanded directions" (p. 2) should be qualified in the abstract and the contributions, not only in Sec. 4.1 and Sec. 5.
- **(Major) The benchmark contexts start from rest, which makes it easy to separate copying from control but leaves redirection from motion out of the benchmark.** By design, the 32 contexts are the lowest-egomotion windows (App. F.1), so copying shows up as standing still (165/240 near-static for No Critic, Table 19). The harder and more relevant case is a moving context told to reverse or turn. It is shown only with training-time probes on held-out windows over the final 1,000 steps (Figs. 5-6, 8), through the training readout, without pose, people or the quality checks. The claim "against the context's own motion on held-out windows" (p. 2, Sec. 4.1) would be much stronger with a step-5,000 benchmark on moving contexts scored the same way as Tables 1-4.
- **(Major) The critic appears to cost quality, and this is not analysed.** In Table 4, Default has geometry 15.8% vs 2.5% and relocation 20.0% vs 1.7% for No Critic. The likely reason is that No Critic mostly stands still, and a static continuation trivially keeps geometry and scene. The comparison is therefore uninformative either way, and the paper gives no quality comparison on rollouts that actually move: for example, No Critic's 75 moving rollouts, or held-out moving windows continued under their observed command. Without it, readers cannot tell whether training through the critic damages the generator's visual prior (as adversarial-style signals often do). About 40% of Default's rollouts fail some quality check (joint 57.5% vs control 98.8%).
- **(Minor) The evaluation of quality and of the external comparison is weak by construction, and the paper concedes this.** The quality instruments reach AUC 0.68-0.78 and are selected in-sample (Table 18, Sec. 4.2). HF and relocation use a reference panel that includes a representative of the scored family (App. H), although Table 29 shows that leaving it out changes nothing. Only the authors' model is evaluated in its training domain, with mapped interfaces for the others (Table 4 caption). The external comparison is therefore a sanity reference, not evidence that the method beats released systems. The paper's wording ("cannot order the three") is appropriately modest.
- **(Minor) Single run per variant.** App. L.2 states this. It is not a problem for the main effect (an 84.6-point gap, with a context-bootstrap interval of [+43.0, +71.5] on human pass, App. B). But the ablation ordering (pca2/pca4/Batch16, Tables 16-17) cannot be interpreted, and the paper says so.
- **(Minor) Scope and significance for latent-action learning are narrow.** There are two degrees of freedom (planar throttle and yaw), one robot platform, one dataset and one backbone (Sec. 5). The PCA action space depends on egomotion dominating tracked motion, which is checkable but will not hold for manipulation, ego-centric human video with head motion, or scenes dominated by independently moving objects. The critic itself is general (Sec. 3.3, "What the critic needs from an action space"), but the paper offers no second instance. In particular, there is no learned latent-action space (Genie/LAPA-style) or recorded-command space with and without the critic. Such an instance would show that the critic, not the PCA space, is what generalises.
- **(Minor) Training cost.** Running decoder, CoTracker and PCA on every training step's one-step estimate costs about 860 GPU-h for 5,000 steps (Table 28). There is no breakdown of how much of this is the teacher, nor any discussion of how the method scales to longer training or larger backbones. Also missing is a check that CoTracker readouts on high-noise one-step estimates (blurry x_hat_clean at large tau) are meaningful enough to be useful targets, beyond the critic being told tau.
- **(Minor) Presentation.** The main text is very dense with numbers and parenthetical qualifications (e.g., Sec. 4.1-4.4). Several claims in the introduction rely on appendix figures (Figs. 5, 6, 9). Key definitions ("copying", "action forcing", "joint pass rate") are scattered. Equations, Algorithm 1 and the appendices are clear and reproducible in detail (App. E, F, H). A schematic figure of the training loop (teacher -> critic -> generator) would help readers.

### Ratings justification
- Soundness is **good**: the central ablation is clean and triangulated. The remaining gaps are the missing offline-regressor/CFG controls, the moving-context benchmark and a quality comparison on moving rollouts.
- Significance is **fair**: the copying diagnosis and the online-critic remedy are valuable. But the evidence covers one 2-DoF rover domain, and the result is parity with, not improvement over, the strongest released models.
- Originality is **good**: PCA of image motion for egomotion is classical (cited, Sec. 2), and auxiliary motion losses exist. Distilling a non-differentiable rendered-motion measurement online into a latent critic, and using it specifically to break teacher-forcing copying, is a new combination.

## 3. Scores

- Soundness: 3 (good)
- Presentation: 3 (good)
- Significance: 2 (fair)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **Offline vs online critic.** Can you train a frozen latent regressor of the same CoTracker-PCA code on real latents (no generator samples) and use it in Eq. 9 in place of the online critic, at the same compute? Separately, does action CFG on No Critic recover any control?
   - If the offline regressor gives comparable control, the contribution reduces to "add a rendered-motion reconstruction loss", and I would lower originality.
   - If it fails (e.g., because one-step estimates are off-distribution for a regressor trained on real data), the online design is justified, and I would raise soundness and originality.
2. **Moving-context benchmark.** Can you report Table 1/3/4-style results (readout, flow, pose, people, quality) at step 5,000 for held-out *moving* contexts given sign-flipped or orthogonal commands, especially forward-moving contexts told to reverse? Strong results would remove my concern that the benchmark's low-egomotion contexts make copying easy to detect and control easy to show.
3. **Quality cost of the critic.** What are the geometry, relocation and HF failure rates for Default vs No Critic on rollouts that move? For example, use both models continued under the observed command on held-out moving windows, or restrict to rollouts that are not near-static. If Default is comparable, my concern about quality damage goes away. If it is clearly worse, the paper should present a control-quality trade-off and tune lambda_act accordingly.
4. **Left-diagonal asymmetry.** Pose shows left diagonals turning about 18° against 53° for pure left turns, while right diagonals turn 28-48° (Table 2). Is this traceable to the critic target? Possibilities include the tanh squashing (Sec. 3.2), the data balance of forward-left vs forward-right motion (Fig. 8 panel durations), or the 1/3 weight on components 3-8. A diagnosis, or a fix such as a magnitude-aware loss, would strengthen the claim about combining commands.
5. **Generality of the critic.** Have you tried the critic with any other action space, for example recorded FrodoBots commands (with a readout in those units) or a learned latent-action model? Even a small positive result would substantially raise my assessment of significance, because it would show the critic is a general fix for action-ignoring in latent-action world models.

## 5. Limitations

Largely yes. Sec. 5 names the untested axes (lateral motion, pitch, other platforms, backbones, datasets, longer horizons, downstream planning), the sign-only readout, the single runs, in-sample instruments and out-of-domain baselines. The Impact Statement covers misuse and the exclusion of visible faces by manual review. Suggestions:
- state the training-time cost of the per-step decoder-tracker teacher (Table 28) as a limitation;
- state the observed quality gap to No Critic (Table 4) as an open question rather than leaving it in the table;
- move the left-diagonal under-turning (Table 2) into the abstract-level caveats.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4**: confident but not absolutely certain.

## 8. Ethical concerns

None beyond what the paper addresses. The data is public CC BY-SA street footage, windows with visible faces are excluded from figures and evaluation by manual review, and the misuse potential is acknowledged.

## 9. Three main reasons for the recommendation

1. **For:** a clean, equal-compute ablation shows that an online latent critic turns a copying, teacher-forced conditional generator into a controllable one (control failure 85.8% -> 1.2%; human pass 9.4% -> 63.4%). Flow, camera pose and blinded people independently confirm it (Tables 1, 3, 7, 9), and the training-time FLIP probes clearly expose the copying failure (Figs. 7-10).
2. **Against:** the necessity of the *online* critic is argued but not tested against simpler rendered-motion losses: a frozen regressor on real latents, or action CFG (Sec. 3.3). The benchmark only starts from rest, so redirection of moving contexts lacks pose, human and quality evaluation. The critic's apparent quality cost (geometry 15.8% vs 2.5%, relocation 20.0% vs 1.7%, Table 4) is not analysed on moving rollouts.
3. **Limits impact:** the evidence covers one 2-DoF planar rover domain with one backbone and single runs. Combined commands are only partly realised (left diagonals about a third of a pure turn; people pass 10/36 diagonals). The result reaches parity with, not improvement over, the strongest released world models.

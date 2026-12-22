# Action Forcing: paper changes from the AAAI-27 rebuttal


## How to use this list

Every change below is something a rebuttal box told a reviewer we would do, or a number that changed under the protocol we adopted. Each item names the reviewer(s) it answers: R1 = ruK1, R2 = cUmd, R3 = 6tm1, R4 = GnTf, R5 = bxvi, AI = the AI review.

- **Source of truth:** the final submitted rebuttal boxes, plus `~/ARRWM/rebuttal/CANONICAL_NUMBERS.md` for every number.
- **One protocol everywhere:** per-axis sign test, ORB>600 stillness, one reference seat per model family, 240 feature-valid rollouts. Never mix in submitted-reference numbers without labelling them.
- **Framing:** the paper shows a world model can learn control from unlabelled video, not that ours is best. Claims of superiority over minWM and MG3 must go.

## Evaluation protocol and headline results (Tables 1-3)

Every results table must be recomputed under the protocol the rebuttal adopted. Our legitimacy falls from 72.5% to 57.1%, and our lead over minWM falls from 13.3 to 0.4 points.

- [ ] **Control test:** replace the 90-degree cosine test with the per-axis sign test (each commanded axis must move in its commanded direction). Apply it to every table. (AI W3, R2)
- [ ] **Scene references:** use one reference seat per model family, for every model. (R2 Q2)
- [ ] **Stillness:** keep ORB>600 and state it. (R5 Q1)
- [ ] **Turn matching:** WorldCam, Astra and Matrix-Game 3.0 have their turning scaled to match ours. Every other baseline runs at its release settings. Say why: larger turns cause most quality failures. (R3 Q3, R5 Q3)
- [ ] **Baselines:** drop WorldPlay. Add LingBot v2, Matrix-Game 3.0 and ABot-World-0. (R2 Q4)
- [ ] **Significance:** report each lead with its context-bootstrap 95% CI (30 contexts). (R4, R5)

New headline numbers (one seat, per-axis PCA, ORB>600, 240 rollouts per model):

| Model | Direction % | Backward % | Legitimacy % | Ours minus model [95% CI] |
| --- | --- | --- | --- | --- |
| Ours (Default) | 98.8 | 97.8 | 57.1 | — |
| minWM | 77.5 | 71.1 | 56.7 | +0.4 [-14.2, 15.0], not significant |
| Matrix-Game 3.0 (turn-matched) | 67.5 | 85.6 | 45.8 | +11.2 [-0.4, 23.3], not significant |
| Yume-1.5 | 70.8 | 24.4 | 32.5 | +24.6 [15.0, 34.2] |
| WorldCam (turn-matched) | 68.8 | 38.9 | 31.2 | +25.8 [15.0, 35.8] |
| LingBot v2 | 86.2 | 95.6 | 22.1 | +35.0 [24.2, 45.8] |
| Astra (turn-matched) | 50.8 | 28.9 | 14.6 | +42.5 [32.9, 51.7] |
| ABot-World-0 | 86.7 | 70.0 | 13.3 | +43.8 [33.8, 53.8] |
| Matrix-Game 2.0 | 90.8 | 77.8 | 2.1 | +55.0 [44.6, 65.0] |

The No-Critic row has no one-seat legitimacy yet. Under the submitted references it is 9.2% legitimacy with 85.8% control failure; compute the one-seat value before it goes in a table.

## Abstract, introduction and claims

The headline claim changes from "13 points above the strongest baseline" to "on par with the best label-trained baseline, without action labels".

- [ ] **Headline comparison:** say we are significantly above six of eight baselines (by 25-55 points) and on par with minWM (57.1% vs 56.7%) and Matrix-Game 3.0 (45.8%). Remove any "best" or "outperforms all" wording. (R3 Q3, R4 Q3, R5 W3)
- [ ] **Abstract scope:** state that results are on rover footage through each baseline's released interface. Recast "baselines fail to reverse / struggle to remain still" as findings on this distribution, not capability claims. (R5 Q4)
- [ ] **Out-of-domain reversal:** note that reversal is achievable out of domain (LingBot v2, not trained on FrodoBots, reverses 96% of backward rollouts). (R5 Q4)
- [x] **"Recorded commands destabilise training":** replace with measured noise. Logged commands lag 0.4-1.0 s (steering median 0.47 s, throttle 0.76 s) and drop out in 12% of driving. (R1 Q2, R2 Q3, R4 Q3) DONE: intro l.131-136 (lag, dropout, MBRA cite; MBRA bib entry still missing).
- [ ] **Why not recorded commands:** add that the critic reads labels from generated video, which PCA allows and recorded commands do not without an extra video-to-command model. Removing the critic raises control failure from 0.4% to 77% (supp. §I.3). (R1 Q2, R4 Q3, AI W5)
- [ ] **PCA vs pose labels:** narrow the claim. We have not shown PCA labels train a better model than pose-derived labels. (R2 Q3)
- [ ] **Text-quoted gap:** the submitted "13 points" was 13.3 (72.5 - 59.2), with Tables 1 and 3 on the same checkpoint. Under the new protocol the gap is 0.4, so rewrite the sentence rather than round it. (R5 Q5, AI minor)

## Method section

Two equations need correcting and several constants need to move from the supplement into the main text.

- [ ] **Eq. 14:** add the action input. The critic receives a in both updates (the generator update calls `critic_mod(pred_x0, chunk_t, chunk_actions)`); the omission is a typo. (R4 Q2, AI W2)
- [ ] **Eq. 5:** define v_θ(z_t) as the true velocity field, the field of motion vectors the true generating function would give. (AI minor)
- [ ] **Critic target:** say it is the motion the generator rendered, not the command. Add the shuffle test: 91-96% of the critic's prediction is attributable to the latent, 2-6% to the command. (R4 Q2, AI W2)
- [ ] **Action space:** throttle and yaw are the two leading components, ranked by variance, signed as PCA returns them (§B). State the sign convention. (R4 Q1)
- [ ] **Squashing constants:** tanh(PCA_top8 / s) with s = 93.7, 57.7 for throttle and yaw (then 22.5, 21.2, 18.1, 14.5, 12.6, 10.8 for the auxiliary components). (R5 minor, AI minor)
- [ ] **Loss weights:** W_c weights throttle and yaw 2:1 over the other six components, W_g 3:1; λ_act = 0.3. (R5 minor, AI minor)
- [ ] **Critic architecture and the choice of eight components:** reviewer R5 asked for both in the main text. The plan notes a 4-block 3D CNN with 128 channels; confirm before writing.
- [ ] **Reverse oversampling:** state that reverse is 5.9% of optimiser samples after oversampling, and that no run omits oversampling. No-AdaLN, on the same data, reverses in 8% vs 98%. (R4 Q4)
- [ ] **"GT" wording:** say "GT" means the recorded command. (AI minor)
- [ ] **Computation graph:** add a figure of the training computation graph. (AI minor)

## Evaluation section (§4)

The main change is a probe table in §4.2 plus the validation and sensitivity results the boxes quoted.

- [ ] **Probe table in §4.2:** each probe's definition, threshold, population and human agreement, moved up from the supplement (Table 7, Tables 8-12). (R5 W1/Q1, R4)
- [ ] **Quality-check agreement:** the combined quality check agrees with blinded "any visible error" labels on 75% of 97 rollouts (κ = 0.47, in-sample). Label it as the quality check, not full legitimacy. (R5 Q1)
- [ ] **Threshold sensitivity:** each threshold ±25% (21 variants). Quality thresholds keep us at 55-59% and minWM at 54-59%. Only stillness moves minWM widely (38-68%; us 54-57%), as it moves 4× slower and 22% of its rollouts barely move. Six baselines stay significantly below us in all 21 variants; Matrix-Game 3.0 only in 4. (R5 Q1)
- [x] **Readout validation on real footage:** on 56 one-minute clips with blinded human labels, PCA direction AUC (throttle/yaw) is 0.996/0.980 vs humans and 0.978/0.961 vs wheel speed and gyro. Optical flow and Pi3X pose against humans: 0.996/0.989 and 0.997/0.989. (R1 Q1, R3 Q1, R4 Q1, AI W1) DONE: ActionForcing.tex App. `app:readout_validation` (l.1021), Table `tab:readout_real`; main-text pointer l.599.
- [x] **Independent re-scoring of rollouts:** Farneback flow and Pi3X pose agree with PCA's direction verdicts on 91-92%. Our direction pass rate is 98.3% (flow), 97.9% (pose), 98.8% (PCA). Pi3X fails on up to 16% of generated videos. (R2 Q1, R3 Q2, R5 Q2) DONE: Table `tab:readout_generated` (l.1124-1170), all models incl. turn-matched (analysis/control_matched/).
- [ ] **Backward turns:** reversal under PCA/flow/pose is ours 97/98/95, Yume 5/30/45. Explain Yume: it barely translates on backward turns (+12% of forward speed), so SIFT's contraction comes from the turn (21 vs 22 of 32 on its right turn). (R2 Q1)
- [x] **Perspective bias:** in very fast turns, grid points leaving the frame speed up through perspective and read as slight forward motion. The readout is reliable up to |yaw| 0.7, which covers 95% of real turns. (R3 Q2, AI W1) DONE: end of App. readout validation (l.~1172).
- [x] **Magnitude:** direction is reliable but strength agrees less (r 0.29-0.56 against sensors), as image motion depends on scene depth. (R1 Q1) DONE: App. readout validation, strength paragraph + `tab:annotator_agreement` (l.1082-1110).
- [x] **PCA to rover motion:** a monotonic map (wheel rpm and gyro rate per throttle and yaw bin), with per-location correlations PC0-wheel r 0.56-0.91 and PC1-gyro r 0.24-0.61 over 1,258 rides in 9 locations. (R1 Q3, R3 Q1) DONE: App. readout validation, para "Relation to rover motion" + fig:readout_map (l.~1075-1110); per-location as one sentence.
- [ ] **Failures by command:** add a breakdown of failures per command and the supported command range. (AI minor, R5 W4)
- [ ] **Backbones:** say 5 of the 8 baselines share our 1.3B Wan2.1 architecture and the others use Wan2.2-5B. (R3 Q3)

## Related work (§2)

Three works need adding, each with the distinction the rebuttal drew.

- [ ] **LAOF** (Bu et al., CVPR 2026): learns latent actions under optical-flow constraints. Ours is a fixed, signed PCA control interface with no learned action encoder. (AI W4)
- [ ] **Yume:** quantises MegaSaM poses into discrete moves with no strength. (R2 Q3)
- [ ] **GEM:** needs metric trajectories from calibration, depth and SLAM. Ours is signed, continuous and composable, with no calibration, depth or trajectory. (R2 Q3)

## Limitations and scope

The limitations paragraph must name everything the boxes conceded.

- [ ] **No navigation or closed-loop claim:** the contribution is an action-conditioned world model, not a controller. (R1 Q3)
- [x] **Horizon:** nothing evaluated beyond 6 seconds. (R1 Q3) DONE: Conclusion & Limitations l.1029.
- [x] **Untested axes and platforms:** lateral motion, pitch, other platforms. (R1 Q3) DONE: Conclusion & Limitations l.1027-1028.
- [ ] **Single run:** each model is one training run, no seed replicates (supp. §J.2). (R4, AI W6)
- [x] **One dataset, one backbone:** reversal and composition are shown within training support in one configuration. (R5 W4) DONE: Conclusion & Limitations l.1029-1030.
- [ ] **No recorded-action twin:** we did not train on recorded commands; point to the No-Critic ablation instead. (R1 Q2, R4 Q3)

## Supplement changes

The supplement must hold the new analyses the boxes cited, under the same protocol as the main tables.

- [ ] **New evaluation protocol:** describe the per-axis sign test, one-seat references and turn matching, including how each matched model's turn scale was set.
- [ ] **New baselines:** settings and command mappings for LingBot v2, Matrix-Game 3.0 and ABot-World-0 (§D.2).
- [x] **Human-label study:** 56 clips, three blinded labellers; AUC tables for PCA, flow and pose against humans and sensors. DONE: App. readout validation (l.1021-1110).
- [x] **Independent re-scoring:** flow and pose verdicts on every rollout, agreement with PCA, Pi3X failure rates per model. DONE: `tab:readout_generated`; Pi3X failures shown as pose n, not a separate per-model rate.
- [ ] **Threshold sweep:** the 21-variant table with every baseline's lead and CI.
- [ ] **Critic shuffle test** and **command lag analysis** (lag per ride, 12% dropout).
- [ ] **Batch64 geometry:** Batch64 shows more geometric corruption than Default (59 vs 38 of 240); report it as a single-run difference, not a trend. (R5 minor)

## Open items to check before camera-ready

These are numbers or facts in the rebuttal I could not fully confirm, or that conflict between boxes.

- [ ] **No-Critic control failure:** §I.3 says 77.3% (submitted rule, 256 rollouts); the per-axis rule gives 85.8% on 240. Pick one protocol and use it everywhere.
- [ ] **No-Critic one-seat legitimacy:** not yet computed.
- [ ] **Ride count:** the R1 box said 1,272 rides; the analysis used 1,258.
- [ ] **Yaw-rate map:** the R1 box said ±21-30°/s; net of the gyro's +2.7°/s standstill offset it is -24/+27°/s at |yaw| 0.75-1.
- [ ] **"6 cities":** check how the 56 clips are spread across locations.
- [ ] **Strength correlation:** some drafts said r 0.29-0.85; the analysis gives 0.29-0.56.
- [ ] **Logged-steering AUC (0.87 vs 0.98):** never verified on all 56 clips.
- [ ] **Matrix-Game 3.0 environment on Isambard:** untested since the folder move; check before any rerun.

# Rebuttal boxes (latest text)

These are the latest versions of each box from the drafting session. Check them against what OpenReview actually holds, as you may have edited after the session. Each box ends with any fix suggested but not confirmed.

## R1 ruK1

**Title:** PCA actions match blinded humans and rover sensors in direction; recorded commands lag and cannot drive our critic, which needs labels read from generated video; actions map monotonically onto wheel speed and yaw rate

```latex
Thank you; we've adopted your recommendations.

Q1. On 56 1 minute clips, PCA direction agrees with three references independent of CoTracker (AUC throttle/yaw): blinded human labels 0.996/0.980; the rover's wheel speed and gyro 0.978/0.961; and Farneback optical flow 0.994/0.981. Magnitude agrees less (strength r 0.29-0.85), as image motion depends on scene depth. On generated rollouts, optical flow and Pi3X pose agree with PCA's direction verdicts on 91\% of rollouts.

Q2. Frodobots actions lag variably (0.4-1.0 s) \& drop out in 12\%. Our critic reads labels from the generated video, which cotracker-PCA allows but pre recorded commands don't; without the critic (our No-Critic setting), the model fails control on 77\% of rollouts (supp.~\S I.3). A latent-action model could supply a critic target, but its codes would be learned alongside the generator, a non-stationary target, \& it must itself be trained, whereas our readout is fixed and training-free.

Q3. Over 1,272 rides, PCA actions map monotonically onto rover motion: throttle near 0 is a stopped rover, $+0.1$ to $+1$ gives a median 87-116 rpm wheel speed and $-0.1$ to $-0.5$ gives $-32$ to $-51$ rpm ($r = 0.72$); yaw of $\pm$0.75-1 gives about $\pm$21-30$^\circ$/s ($r = 0.52$). As our contribution is an action-conditioned world model, not a controller, we make no navigation or closed-loop claim; we haven't evaluated beyond 6 seconds and will list this, with lateral motion, pitch and other platforms, as limitations.
```

Open fixes: 1,272 rides should be 1,258; strength r 0.29-0.85 should be 0.29-0.56 unless 0.85 is a labelled different measure; 91% should be 91-92%; yaw ±21-30°/s is raw (net of the +2.7°/s gyro offset it is -24/+27°/s). The flow AUC is already corrected from 0.970/0.989.

## R2 cUmd

**Title:** Flow and pose confirm PCA's direction verdicts, including backward turns; with one-seat references we are on par with minWM and ahead of the other baselines; PCA labels versus pose-based labels; new LingBot v2, MG3 and ABot results

```latex
Thank you; we've adopted your recommendations.
Q1. Independent of PCA, Farneback optical flow and Pi3X pose agree with its direction verdicts on 91-92\%; on real footage, both match blinded human direction labels (AUC $\geq$ 0.98). Backward-turn reversal (\%, PCA/flow/pose): ours 97/98/95, Yume 5/30/45. Pose explains the Yume case: it barely translates on backward turns (+12\% of its forward speed) so SIFT's contraction comes from the turn (21 vs.\ 22 of 32 on its right turn); PCA reads such fast turns as slightly forward. Pi3X fails on up to 16\% of generated videos.

Q2. One reference seat per model family, applied to every model, lowers our legitimacy from 71.7\% to 57.1\% and minWM's from 59.2\% to 56.7\%, so our lead over minWM falls from 12.5 to 0.4 (neither significant). We lead the other baselines by 11-55 points, significantly for all but Matrix-Game 3.0 (MG3, +11.2).

Q3. Yume quantises MegaSaM poses into strength-free discrete moves; GEM needs metric trajectories from calibration, depth and SLAM. Our action space is signed, continuous and composable. Not yet shown: that PCA labels train a better model than pose labels; we will narrow this claim and add both to \S2. ``Destabilise'' was preliminary; we replace it with measured noise: logged commands lag 0.4-1.0s and drop out in 12\%.

Q4. New baselines (direction/backward/legitimacy \%, one seat): ours 98.8/97.8/57.1; LingBot v2 86.2/95.6/22.1; MG3 (turn-matched) 67.5/85.6/45.8; ABot-World-0 86.7/70.0/13.3.
```

## R3 6tm1

**Title:** PCA actions match blinded humans and rover sensors across locations; flow and pose re-scoring confirms our direction results; baselines share our backbone and are turn-matched where possible; we match or exceed them without action labels

```latex
Thank you, we've adopted your suggestions.

Q1. On 56 1 minute clips from 6 cities, PCA matches blinded (new) human labels (direction AUC 0.996 throttle, 0.980 yaw); its correlation with wheel speed (r 0.56-0.91) and gyro (r 0.24-0.61) holds in all locations. Pedestrians and objects move only parts of the tracked grid; egomotion dominates the leading components.

Q2. We re-scored every rollout with two independent readouts: Farneback optical flow \& Pi3X camera pose. Our direction pass rate is 98\% under flow, 98\% under pose and 99\% under PCA; our result remains robust. This exposed a bias variance tradeoff: we chose CoTracker as it follows pixels outside the frame, giving a larger motion bank and reducing variance. In very fast turns grid points leaving the frame speed up through perspective and read as slight forward motion; our readout is reliable up to 0.7 yaw units. 

Q3. 5 of the 8 baselines share our 1.3B Wan2.1 architecture \& the others Wan2.2-5B. Each command is translated into the model's native interface and the readouts score only the realised direction; where that interface permits (WorldCam, Astra, MG3) we scale turning to match ours, as larger turns generate more of the view and raise most quality failures. Against 6 of the 8 baselines our legitimacy is significantly higher, by 25-55 points; against the other 2 (minWM (57.1 vs.\ 56.7\%) and MG3 (45.8\%)) the difference is not significant but we show that we can match them while training on unlabelled video.
```

Open fixes: the per-location r ranges come from the full corpus (1,258 rides, 9 GPS clusters in 6 cities), not the 56 clips. Title: "baselines share our backbone" is true of 5 of 8 only.

## R4 GnTf

**Title:** Details are in Appendices D-J; PCA labels match humans and sensors; the critic sees the action but predicts rendered motion; without the critic, control fails; we match minWM without action labels; oversampling alone does not explain reversal

```latex
Thank you. Appendices D-J in the Technical Supplement cover your requests: control mappings (\S D.2), probe thresholds \& populations (\S F, Table~7), probe human agreement (\S G, Tables~8-12), no-op drift (\S I), No-Critic ablation (\S I.3, Table~16), single-run disclosure (\S J.2), and Wilson intervals and tests (\S J.3, Table~19).

Q1. Throttle \& yaw are the 2 leading components, signed as PCA returns them (\S B). On 56 real clips, PCA direction AUC (throttle/yaw) is 0.996/0.980 vs.\ blinded human labels \& 0.978/0.961 vs.\ wheel speed \& gyro. On generated rollouts, flow \& Pi3X pose agree with PCA's direction calls on 91-92\%.

Q2. The critic receives $a$ in both updates; Eq.~14 omits it in error. Its target is the motion the generator rendered, not the command; a shuffle test on held-out latents attributes 91-96\% of its prediction to the latent \& 2-6\% to the command.

Q3. With the same backbone, data \& compute, removing the critic raises control failure from 0.4\% to 77\% (\S I.3). Without action labels, our legitimacy (57.1\%) exceeds 6 of the 8 baselines by 25-55 points (significant) and is on par with minWM (56.7\%), which trains on labelled camera poses, and MG3 (45.8\%). Our critic reads labels from the generated video, which PCA allows but recorded commands do not; these also lag 0.4-1.0 s \& drop out in 12\%.

Q4. Reverse is 5.9\% of optimiser samples; no run omits oversampling, but No-AdaLN, same data, reverses in 8\% vs.\ 98\%.
```

## R5 bxvi

**Title:** Probe thresholds and human agreement are in the supplement; our legitimacy is robust to thresholds; independent flow and pose confirm our control; baselines use native interfaces, turn-matched where possible; results are rover-specific

```latex
Thank you; we've adopted your suggestions. The Technical Supplement covers: probes \& thresholds (\S F), human agreement (\S G), command mappings (\S D.2), significance tests (\S J.3).

W1/Q1. The combined quality check agrees with blinded `any visible error' labels on 75\% of 97 rollouts ($\kappa=0.47$, in-sample). Varying each threshold by $\pm$25\% moves our legitimacy by at most 3 points (54-59\%) and keeps it significantly above 6 baselines (MG3 in 4 of 21 variants). Quality thresholds move minWM as little (54-59\%); only stillness moves it widely (38-68\%), as it moves 4$\times$ slower and 22\% of its rollouts barely move.

W2/Q2. Nothing differs: evaluation uses the frozen training readout. Under 2 independent estimators, Farneback flow \& Pi3X pose, our direction pass rate is 98.3\% \& 97.9\% (PCA 98.8\%); both agree with PCA's verdicts on 91-92\%.

W3/Q3-4. These are rover results via released interfaces \& the abstract will say so; no baseline ran in its own domain yet reversal is achievable: LingBotv2, not trained on FrodoBots, reverses 96\% of backward rollouts. Larger turns raise most quality failures, so where interfaces allow (WorldCam, Astra, MG3) we now match turns to ours. Without action labels, we reach 57.1\% legitimacy, on par with the strongest label-trained baseline (minWM, 56.7\%).

Q5. 13 (13.3, rounded); Tables 1 \& 3 use the same checkpoint.

We'll move a table of each probe's definition, threshold, population \& human agreement into \S4.2.
```

## AI review

**Title:** PCA labels match humans, sensors and pose; the critic sees the action but predicts rendered motion; per-axis sign test adopted; LAOF cited; without the critic control fails; we match minWM without labels; missing details supplied

```latex
Thank you

W1. On 56 real clips, PCA direction AUC (throttle/yaw) is 0.996/0.980 vs blinded human labels (Pi3X pose: 0.997/0.989) \& 0.978/0.961 vs wheels \& gyro. On rollouts, flow \& pose agree with PCA on 91-92\% of verdicts; our direction pass rate is 98-99\% under each. Fast turns read slightly forward, so it is reliable up to $|$yaw$|$ 0.7 (95\% of real turns).

W2. The critic receives $a$ in both; Eq.~14 omits it in error. A shuffle test attributes 91-96\% of its prediction to the latent, 2-6\% to $a$.

W3. Adopted: every commanded axis must have the right sign (Matrix-Game fails 9\%); all results use it.

W4. We'll cite LAOF, which learns latent actions under flow constraints; ours is a fixed, signed PCA control interface with no learned action encoder.

W5. Without the critic (same backbone, data, compute), control failure rises from 0.4\% to 77\% (supp.~\S I.3). Logged commands lag 0.4-1.0 s, drop out in 12\% of driving \& would need a video-to-command model to use the critic.

W6. With one reference seat per family \& context bootstrap, we reach 57.1\% legitimacy, on par with minWM (56.7\%; +0.4 [$-14.2$, 15.0]). Each model is one training run (supp.~\S J.2).

Minor. 13.3 points, rounded. Eq.~5's $v_\theta(z_t)$ is the true velocity field; tanh scales are 94/58 (throttle/yaw); $W_c$/$W_g$ weight throttle \& yaw 2:1/3:1 over the other six; $\lambda_{act}=0.3$; ``GT'' is the recorded command. We will add a computation graph, failures by command \& supported range.
```

Open fixes: "Matrix-Game fails 9%" is Matrix-Game 2.0; "13.3 points, rounded" should read "13 (13.3, rounded)".

# Reference numbers

Every number the rewrite needs, with its protocol. Headline numbers use the canonical protocol: per-axis PCA sign test, ORB>600 stillness, one reference seat per model family, 240 feature-valid rollouts per model, context bootstrap over 30 contexts.

## Submitted-reference legitimacy (for context only)

Quote only when labelled as the submitted references.

| Model | Legitimacy, submitted refs % | Ours minus model [95% CI] |
| --- | --- | --- |
| Ours | 71.7 | — |
| minWM | 59.2 | +12.5 [-1.7, 26.7] |
| Matrix-Game 3.0 (turn-matched) | 46.2 | +25.4 [15.8, 35.4] |
| Yume-1.5 | 34.6 | +37.1 [27.9, 45.8] |
| WorldCam (turn-matched) | 33.3 | +38.3 [26.7, 49.2] |
| LingBot v2 | 25.4 | +46.2 [36.7, 55.8] |
| Astra (turn-matched) | 15.0 | +56.7 [47.5, 65.4] |
| ABot-World-0 | 15.0 | +56.7 [47.5, 65.0] |
| Matrix-Game 2.0 | 2.5 | +69.2 [60.0, 77.5] |
| No-Critic | 9.2 (control fail 85.8) | +62.5 [51.7, 72.9] |

The submitted paper's 13-point gap was 72.5 - 59.2 = 13.3, with Tables 1 and 3 on the same step-5000 checkpoint.

## Backbones

- Share our 1.3B Wan2.1 architecture: minWM, Astra, WorldCam, Matrix-Game 2.0, LingBot v2.
- Wan2.2-TI2V-5B: Matrix-Game 3.0, ABot-World-0, Yume-1.5.
- WorldPlay dropped from the comparison.

## Readout validation on 56 real clips (blinded human labels, labellers A+B+C pooled)

Direction AUC, throttle / yaw.

| Measure | vs blinded humans | vs wheel speed / gyro |
| --- | --- | --- |
| CoTracker-PCA (ours) | 0.996 / 0.980 | 0.978 / 0.961 |
| Farneback optical flow | 0.996 / 0.989 | — |
| Pi3X camera pose | 0.997 / 0.989 | 0.979 / 0.968 |

- PCA vs flow (flow as reference): 0.994 / 0.981. PCA vs pose: 1.000 / 0.951.
- Strength (magnitude) correlation with humans: pose r 0.23 throttle / 0.59 yaw; PCA strength r vs sensors 0.29-0.56.
- Labeller A alone (29 clips): PCA vs human 0.999 / 0.970.

## Per-probe human agreement (supplement §G, Tables 8-12)

| Probe | Human agreement |
| --- | --- |
| Geometric corruption | 0.78 |
| Style shift | 0.72 |
| Scene relocation | 0.70 |
| Conjuration | F1 0.89 |
| High-frequency degradation | 0.85 |
| Combined quality check vs blinded "any visible error" | 75.3% agree, κ 0.47, 97 rollouts, in-sample |

No legitimacy-level human agreement exists.

## Independent re-scoring of generated rollouts

- Flow and pose agree with PCA's direction verdicts on 91-92% (13-model panel).
- Our direction pass rate: PCA 98.8%, flow 98.3%, pose 97.9%.
- Earlier camera-pose check (Pi3X + VGGT, all 3,840 clips): Default 98.8% direction-correct, agreement with PCA 94% (κ 0.69).

Pi3X failure rate per model (share of rollouts where pose failed):

| Model | Pi3X failures % |
| --- | --- |
| Ours, minWM | 0.0 |
| WorldCam | 0.8 (matched 0.0) |
| Yume-1.5 | 2.9 |
| LingBot v2 | 3.3 |
| Matrix-Game 3.0 | 5.4 (matched 4.4) |
| ABot-World-0 | 12.5 |
| Astra | 12.9 (matched 15.0) |
| Matrix-Game 2.0 | 15.8 |

## Backward turns by readout

Share of rollouts where the readout measures backward motion, raw sign with no stillness rule (so not the same as the headline Backward column). 60 backward turns (BR+BL), or 90 with straight back.

| Model | BR+BL: PCA / flow / pose % | B+BR+BL: PCA / flow / pose % |
| --- | --- | --- |
| Ours | 96.7 / 98.3 / 95.0 | 97.8 / 97.8 / 95.6 |
| Yume-1.5 | 5.0 / 30.0 / 45.0 | 26.7 / 42.2 / 51.1 |
| minWM | 98.3 / 93.3 / 100.0 | 98.9 / 95.6 / 100.0 |
| LingBot v2 | 100.0 / 95.0 / 100.0 | 100.0 / 96.7 / 100.0 |
| WorldCam (matched) | 61.7 / 13.3 / 30.0 | 67.8 / 18.9 / 34.4 |
| Astra (matched) | 45.0 / 28.3 / 26.0 | 46.7 / 27.8 / 27.3 |
| Matrix-Game 3.0 (matched) | 100.0 / 100.0 / 100.0 | 100.0 / 100.0 / 100.0 |

Yume barely translates on backward turns (+12% of its forward speed). SIFT contraction: 21 vs 22 of 32 on its pure right turn. Perspective turn-leak makes fast turns read slightly forward; the readout is reliable to |yaw| 0.7, which covers 95% of real turns.

## Threshold sensitivity (one seat, MG3 matched)

Each threshold scaled ×0.75-1.25 one at a time: 21 variants including the default.

| Baseline | Our lead across variants (points) | Variants significant |
| --- | --- | --- |
| Matrix-Game 2.0 | 52.1-57.1 | 21/21 |
| ABot-World-0 | 41.7-45.0 | 21/21 |
| Astra (matched) | 40.0-44.2 | 21/21 |
| LingBot v2 | 33.8-37.1 | 21/21 |
| WorldCam (matched) | 23.3-30.8 | 21/21 |
| Yume-1.5 | 22.9-25.8 | 21/21 |
| Matrix-Game 3.0 (matched) | 3.8-20.4 | 4/21 |
| minWM | -11.2-16.7 | 1/21 |

- Quality thresholds only: ours 54.6-59.2%, minWM 53.8-59.2%.
- Stillness threshold only (ORB 450-750): ours 54.2-57.1%, minWM 37.5-68.3%.
- All thresholds jointly: ours 46.7-61.3%, minWM 33.8-71.2%.
- minWM moves about 4× slower than ours (pose speed 0.14 vs 0.58); 22% of its rollouts are ORB-static.

## Critic

- No-Critic ablation (supp. §I.3, Table 16, submitted rule, 256 rollouts): control failure 77.3% vs 0.4% Default; legitimacy 17.2% vs 73.0%; active population 92 vs 239 of 256.
- No-Critic under the per-axis rule (240 rollouts, submitted refs): control failure 85.8%, legitimacy 9.2%. One-seat legitimacy not computed.
- Shuffle test on held-out latents (282 windows, 1,974 chunks): latent main effect explains 91-96% of the critic's prediction variance for throttle, command 2-6%.
- Weights: W_c 2.0 vs 1.0 (throttle and yaw vs the other six), W_g 1.0 vs 0.333; λ_act 0.3 (auxiliary dims 0.1). Critic: 4-block 3D CNN, 128 base channels, 59.3M parameters.
- Squashing: tanh(PCA_top8(motion) / [93.7, 57.7, 22.5, 21.2, 18.1, 14.5, 12.6, 10.8]).
- PCA variance: throttle about 60%, yaw about 20% of tracked-motion variance.

## Reverse

- Reverse is 5.9% of optimiser samples after 6× oversampling; no run omits oversampling.
- No-AdaLN on the same data reverses in 8% vs 98%.
- Real reverse windows (wheels < -20 rpm) read as backward by PCA: 85.7% (n = 3,027).

## Recorded commands

- Lag, command to wheel response: steering median 0.47 s (ride P10-P90 0.40-0.68 s, 615 rides); throttle median 0.76 s (0.60-0.97 s, 897 rides).
- Between-ride spread: τ 0.05 s steering, 0.08 s throttle. A fixed shift recovers most of the fit (held-out r 0.66 vs best 0.70 steering; 0.85 vs 0.88 throttle).
- Dropout: log gaps cover 11.6% of driving time (median gap 0.8 s, 252 gaps per hour).
- Steering command is 0 in 60% of windows, even while turning.

## PCA actions to rover motion (1,258 rides, 386,355 windows)

| Throttle bin | Median wheel rpm | Windows |
| --- | --- | --- |
| -0.50 to -0.25 | -51.2 | 488 |
| -0.25 to -0.10 | -32.3 | 2,274 |
| -0.10 to +0.10 | 0.0 | 150,923 |
| +0.10 to +0.25 | 86.8 | 46,722 |
| +0.25 to +0.50 | 93.8 | 81,001 |
| +0.50 to +0.75 | 109.3 | 72,743 |
| +0.75 to +0.90 | 113.6 | 26,893 |
| +0.90 to +1.00 | 116.3 | 5,286 |

| Yaw bin | Median gyro °/s | Windows |
| --- | --- | --- |
| -1.00 to -0.75 | -20.9 | 5,885 |
| -0.75 to -0.50 | -6.2 | 7,566 |
| -0.50 to -0.25 | 1.0 | 16,337 |
| -0.25 to -0.10 | 2.4 | 25,226 |
| -0.10 to +0.10 | 2.8 | 112,020 |
| +0.10 to +0.25 | 4.2 | 18,609 |
| +0.25 to +0.50 | 6.0 | 12,204 |
| +0.50 to +0.75 | 14.3 | 5,468 |
| +0.75 to +1.00 | 29.6 | 4,753 |

The gyro reads about +2.7°/s at standstill; net of that offset the extremes are about -24 / +27°/s. Linear fits: wheel rpm r² 0.52, gyro r² 0.27.

## Per-location correlations (9 GPS clusters)

City names are inferred from coordinates.

| Cluster (lat, lon) | Likely city | Rides | PC0 vs wheel r | PC1 vs gyro r | Command vs gyro r |
| --- | --- | --- | --- | --- | --- |
| -32.0, +116.0 | Perth | 440 | 0.72 | 0.57 | 0.48 |
| -41.5, +175.0 | Wellington | 174 | 0.84 | 0.61 | 0.54 |
| +59.5, +18.0 | Stockholm | 168 | 0.56 | 0.49 | 0.50 |
| +40.5, -3.5 | Madrid | 165 | 0.79 | 0.44 | 0.50 |
| -41.0, +175.0 | Wellington | 129 | 0.91 | 0.60 | 0.48 |
| +42.0, +12.5 | Rome | 74 | 0.77 | 0.44 | 0.42 |
| +40.5, -4.0 | Madrid | 55 | 0.80 | 0.24 | 0.29 |
| -37.0, +174.5 | Auckland | 32 | 0.75 | 0.44 | 0.44 |
| -37.0, +175.0 | Auckland | 21 | 0.83 | 0.44 | 0.52 |

# Files

Everything below is also copied into the offline folder `~/ARRWM/rebuttal/flight_pack/` on the local machine.

| What | Offline folder | Original location |
| --- | --- | --- |
| Paper source as submitted (TeX, bib, supplement TeX, figures) | `paper_source/ActionForcing_updated.zip` | `~/Downloads/ActionForcing_updated.zip` (24 Oct) |
| Submitted paper PDF | `pdfs/40129_Action_Forcing_Training_.pdf` | `~/ARRWM/rebuttal/` |
| Submitted supplement PDF | `pdfs/40129_Action_Forcing_Training__Technical Supplement.pdf` | `~/ARRWM/rebuttal/` |
| Reviews (all five + AI) | `AAAI27_reviews.md` | `~/ARRWM/rebuttal/` |
| Canonical numbers | `CANONICAL_NUMBERS.md` | `~/ARRWM/rebuttal/` |
| This document as Markdown | `paper_changes.md` | this doc |
| Result tables (CSV/JSON) | `results/` | `~/ARRWM/rebuttal/analysis/` |

Result files in `results/`:

- `final_tables.csv`, `matched_tables.csv`: headline legitimacy under every protocol variant.
- `threshold_sweep_mg3matched.csv`, `threshold_sweep_leads.csv`: threshold sensitivity.
- `pose_human_auc.csv`, `pca_flow_auc.csv`, `auc_tables.csv`: readout vs human labels.
- `back_readouts.csv`: backward turns by readout.
- `command_lag_summary.json`, `dropouts_summary.json`: recorded-command noise.
- `pca_to_rover_map.json`, `headline_by_location.json`: PCA to wheel/gyro and per-location r.
- `critic_shuffle_RESULTS.md`: critic shuffle test.

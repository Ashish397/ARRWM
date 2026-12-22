# Inventory: controllability and quality evaluations that do NOT use the CoTracker→PCA basis

Written 2026-10-24 for the AAAI-27 #40129 rebuttal. This was a read-only pass: no GPU work, no training and no ssh.
All new numbers below were computed on CPU from CSVs that already existed. None of the derived tables were saved to disk; this file holds them.
Reviews: `~/ARRWM/rebuttal/AAAI27_reviews.md`. All five reviewers raise the circularity point (ruK1 W/Q1, cUmd W1/Q1, 6tm1 W2/Q2, GnTf W1, bxvi W2/Q2).

---

## 0. Bottom line

1. **There is already a completed PCA-free controllability measurement covering the full cross-model panel: the SIFT similarity-transform head-to-head.**
   - Scope: 13 models × 32 contexts × 8 commands = 3,328 rollouts.
   - Released files: `code_release/evaluation/quality/reference/headtohead_*.csv`.
   - The per-rollout SIFT verdict is already computed in `grids/eval/out/fleet_obey.csv`, column `obey`.
   - **It is the single most usable item for the rebuttal.** It was the paper's original control test (2026-07-28), giving 65 vs 50. It was replaced by PCA only for consistency with training (§7.1).
2. **Under SIFT the headline ranking survives.** Section 3 swaps the direction test in the legitimacy rule from PCA to SIFT:
   - Default (pca8): 72.5% → 65.4% legitimate.
   - minWM: 59.2% → 50.4%.
   - The gap widens from 13.3 to 15.0 points, and the order of the top three (Default > Batch64 > minWM) is unchanged.
3. **The Yume backward-right case (21/32 contraction vs 1/32 negative PCA throttle) is reproduced exactly. SIFT contraction is confounded by turning.**
   - Yume contracts in 22/32 *pure-right* rollouts and in 16/32 *forward-right* rollouts.
   - Paired per context, Yume's BR contracts more than its own R in only 18/32 contexts (median +5.4 pp).
   - For Default the same paired test gives 32/32 (median +32.8 pp).
   - So Yume's BR contraction is mostly the contraction it shows when turning, not reverse motion. The same turn-controlled SIFT test separates our models (≥30/32) from Yume, WorldPlay, minWM, WorldCam and Astra (13–18/32). Matrix-Game is the exception (27/32).
4. **Near-static detection in the paper's control-fail column is already PCA-free.** It uses ORB + RANSAC homography inliers (> 600).
   - minWM's 22% control failure is 100% ORB-static. The PCA direction test flags none of its rollouts.
5. **No human labels of motion direction exist.**
   - The only human "action_follow" bit is on the 84-video ablation grid. It is not blind, and it is 0 only for 11 noadaln videos.
   - No VLM prompt ever asks about direction.
   - A blinded direction study and a VLM direction judge would both be new work. The blind100 videos and the tooling exist.
6. **In the post-submission rule (ORB 500, 60°), the headline does not depend on the PCA direction test.** An ORB-only control run (transcript, 2026-09-08) left Default 55.4 / Batch64 51.2 / minWM 45.4 unchanged (§7.2). A PCA-magnitude no-op floor, by contrast, *reversed* the headline (minWM 68.8 vs Default 56.2) and was reverted by the user. Expect a reviewer to ask about this choice.
7. **No camera-pose or SLAM estimator** (MegaSaM, VGGT, DPVO, DROID, COLMAP, MASt3R, essential matrix) was ever run on rollouts; there is no code for any of them in the repo. RAFT was used only for warp-error quality metrics, and Farneback flow only on single-context diagnostics. Transcript evidence is in §7.

---

## 1. Rollouts available (panel A: the AAAI benchmark, contexts r00–r31)

Source: a subagent ran ffprobe on samples. The `panel32_*`, seed29 and v3 material in `grids/eval/` is the later ICLR panel `outdoor-balanced32-v3` (FrodoBots, Ego4D, Sekai and SpatialVID), **not** the AAAI tables.

| Model | Path | Naming | Directional | No-op local | WxH | fps | frames | ctx frames |
|---|---|---|---|---|---|---|---|---|
| 7 ours variants (composite 4×2 grid) | `~/ARRWM/grids/grids_A/A/` (+ `grids_A.zip`, 15.7 GB) | `rNN_{CMD}_grid.mp4` | 256 | 0 | 3328×960 | 16 | 108 (6.75 s) | 12 |
| ours, single tiles (cropped to 448 rows) | `~/ARRWM/grids/eval/tiles_new/` (+6 missing BR etc. in `grids/eval/tiles/`) | `rNN_{CMD}__{variant}.mp4` | 250 + 6 per variant | 0 | 832×448 | 16 | 108 | 12 |
| No-Critic | `~/ARRWM/logs/eval_final/A/nocritic/control_test/` | `step05000_rNN_{CMD}_raw.mp4` | 256 | 32 (`~/nocritic_noop`) + 32 | 832×480 | 16 | 108 | 12 |
| minWM | `~/ARRWM/grids/baselines/A_minwm/` | `minwm_rNN_{CMD}.mp4` | 256 | 0 | 832×480 | 16 | **77 (4.8 s)** | 13 |
| WorldCam | `~/ARRWM/grids/baselines/A_worldcam/` | `worldcam_rNN_{CMD}.mp4` | 256 | 0 | 832×480 | 30 | 241 | 65 |
| Astra | `~/ARRWM/grids/baselines/A_astra/` | `astra_rNN_{CMD}.mp4` | 256 | 0 | 832×480 | 20 | 173 | 4 |
| Matrix-Game 2.0 | `~/ARRWM/grids/baselines/A_matrixgame/` (BL/BR re-run 16 Jul) | `matrixgame_rNN_{CMD}.mp4` | 256 | 0 | 640×352 | 25 | 201 | 1 |
| WorldPlay | `~/ARRWM/grids/baselines/A_worldplay/` | `worldplay_rNN_{CMD}.mp4` | 256 | 0 | 832×480 | 24 | 189 | 1 |
| Yume-1.5 | `~/ARRWM/grids/baselines/A_yume/` (16 Jul; `A_yume_old` = 7 Jul render) | `yume_rNN_{CMD}.mp4` | 256 | 0 | 1280×704 | 16 | 116 | 1 |

Notes on the rollouts:
- **No-op rollouts are mostly not local.**
  - The `stationary_evaluation*` dirs contain only `MANIFEST.csv`, and its source paths are missing.
  - Local no-op videos: pca8 has 21/32 (regenerated 17 Aug) and nocritic has 32. The rest are presumably on Isambard.
- **Raw per-variant mp4s for our 7 variants are not local.** Only the composite grids and the cropped tiles are here.
- **Real context clips:** `~/ARRWM/analysis/eval_final/seed65/seed65_rNN.mp4` (32 clips, 65 frames) and `seed65_manifest.json`.
- **No ground-truth continuation is stored for panel A.**
- **The blinded quality subset** is at `~/blind100/V001–V100.mp4`, with labels in `~/blind100_labels_and_scores.csv`.

---

## 2. Method-by-method inventory

### 2.1 SIFT similarity-transform head-to-head (control, PCA-free). **Ran on the full panel and is released.**

**What it measures.** Incremental frame-to-frame SIFT matching (ratio 0.75), then `cv2.estimateAffinePartial2D` with RANSAC (3 px), stride 3 frames, scale kept only within 0.5–2. Three quantities:
- `recession% = 100·(1−exp(Σ log s))`: positive means contraction (backward), negative means expansion (forward).
- `rot`: cumulative in-plane rotation (roll proxy).
- `tx`: cumulative horizontal translation in raw pixels. This is the yaw proxy: tx < 0 means a right turn. Magnitudes are not comparable across resolutions.

The same script also writes the frozen CoTracker-PCA reading (g0..g7), so every row pairs the two readouts.

**Code**
- `~/ARRWM/code_release/evaluation/headtohead_extract.py` (`robust()`, lines ~34–60).
- The utils copy is `utils/headtohead_extract.py`.
- Vertical companion: `utils/ty_extract.py` → `ty_motion.csv`.
- Earlier turn-robustness work: `utils/r08_robust_motion.py`.

**Outputs**
- Released tables in `~/ARRWM/code_release/evaluation/quality/reference/`:
  - `headtohead_motion.csv`: 2,048 rows, 8 ours variants.
  - `headtohead_{astra,matrixgame,worldcam,worldplay,yume}.csv`: 256 rows each.
  - minWM is inside `headtohead_motion.csv`.
  - Identical copies are in `~/headtohead/` (dated 7–17 Jul) and `analysis/isambard_pull/repo_text/eval_final/`.
- No-Critic: `~/ARRWM/analysis/nocritic_ablation/results/headtohead_nocritic.csv` (256 rows).
- Per-rollout SIFT verdict, used historically as the control test: `~/ARRWM/grids/eval/out/fleet_obey.csv` (3,328 rows, column `obey`).
  - I verified that `obey` equals the rule "sign(−recession) matches the commanded throttle sign (if commanded) AND sign(−tx) matches the commanded yaw sign (if commanded)" on 100% of rows.
  - The PCA counterpart is `fleet_obey_pca.csv`.
- Figures:
  - `~/ARRWM/verification/figures/wedge_all_recession.png`, `wedge_all_tx.png`, `wedge_all_tx_pct.png`, `wedge_all_rot.png`, `wedge_recession.png` (ablations).
  - Also `analysis/nocritic_ablation/wedges/wedge_all_recession.png`.
  - These are ready-made SIFT counterparts of paper Fig. `wedge_all_g0`.

**Paper status**
- **Not in the submitted paper, the supplementary or the revision.** The only SIFT mention there is the relocation-instrument comparison (SIFT+RANSAC 0.62 AUC vs ORB 0.70; revision `ActionForcing.tex`:2341, 2359).
- The CSVs ship with the code release; that is how cUmd found them.
- They feed `code_release/figures/wedge_plots.py` and `tests/test_paper_tables.py`.

**Known failure modes (documented)**
- `analysis/isambard_pull/repo_text/eval_final/METRICS.md:8-18`:
  - "the old frame0→T fit broke on turns (pure R read −125%!) — incremental accumulation cuts the turn-leak to −15% (part of which is real forward-drift during turns …)"
  - "The naive frame0→lastframe zoom is ONLY valid on low-turn branches."
- `utils/r08_robust_motion.py` docstring says the same.
- Turn leak is still visible in the released data. Baselines with strong roll or pan show "contraction" on pure turns:

  | Pure-turn rollouts with contraction | count |
  |---|---|
  | Yume R | 22/32 |
  | WorldPlay R | 22/32 |
  | WorldPlay L | 23/32 |
  | WorldCam L | 22/32 |
  | Yume FR (forward-right) | 16/32 |

- The SIFT sum runs over the whole mp4, *including the context frames*. WorldCam has 65 of them, so its sum is diluted.
- The PCA reading drops the first chunk; SIFT does not.

**Cheap to re-run?** Yes. It is CPU-only OpenCV and takes minutes on existing mp4s. Our variants would need either the cropped tiles (832×448) or de-tiled grids; the raw files are not local.

#### Per-model, per-command comparison (computed now from the released CSVs)

Definitions:
- "contr" = recession > 0 (any contraction).
- "PCA back" = g0 < z_rest,0 = −0.0234 (Eq. null_action).
- Counts are out of 32.

| model | B contr / PCA back | BR contr / PCA back | BL contr / PCA back | R contr / PCA back | L contr / PCA back | FR contr | F contr |
|---|---|---|---|---|---|---|---|
| Default (pca8_8node) | 30 / 30 | 24 / 30 | 32 / 32 | 4 / 3 | 14 / 11 | 0 | 0 |
| Batch64 (16node) | 32 / 32 | 29 / 32 | 32 / 32 | 7 / 4 | 16 / 7 | 1 | 0 |
| minWM | 32 / 32 | 28 / 32 | 21 / 26 | 21 / 20 | 17 / 1 | 11 | 0 |
| Matrix-Game | 32 / 32 | 28 / 31 | 27 / 5 | 13 / 0 | 4 / 0 | 0 | 0 |
| WorldPlay | 32 / 32 | 26 / 5 | 31 / 19 | 22 / 2 | 23 / 0 | 10 | 0 |
| Yume | 23 / 22 | **21 / 1** | 15 / 2 | 22 / 5 | 14 / 3 | 16 | 0 |
| WorldCam | 9 / 4 | 12 / 2 | 17 / 3 | 11 / 1 | 22 / 1 | 13 | 0 |
| Astra | 9 / 8 | 15 / 6 | 5 / 4 | 17 / 10 | 4 / 2 | 12 | 5 |

The cUmd numbers reproduce: `headtohead_yume.csv` BR rows give 21/32 contraction and 1/32 with raw g0 < 0. With the rest offset it is still 1/32.

**Turn-controlled contraction test.** For each context, does BX contract more than the same model's pure X? This cancels the turn leak.

| model | BR > R (SIFT) | median Δrec | BR g0 < R g0 (PCA) | BL > L (SIFT) | BL < L (PCA) | B > F (SIFT) |
|---|---|---|---|---|---|---|
| Default | **32/32** | +32.8 | 30/32 | 31/32 | 32/32 | 32/32 |
| Batch64 | 32/32 | +23.8 | 32/32 | 30/32 | 31/32 | 32/32 |
| pca4 | 32/32 | +28.3 | 32/32 | 32/32 | 32/32 | 31/32 |
| Matrix-Game | 27/32 | +54.1 | 32/32 | 31/32 | 32/32 | 32/32 |
| minWM | 18/32 | +1.7 | 32/32 | 22/32 | 32/32 | 32/32 |
| WorldPlay | 17/32 | +2.8 | 27/32 | 18/32 | 32/32 | 32/32 |
| Yume | **18/32** | +5.4 | 10/32 | 18/32 | 14/32 | 29/32 |
| WorldCam | 17/32 | +4.7 | 21/32 | 16/32 | 26/32 | 32/32 |
| Astra | 13/32 | −14.2 | 16/32 | 17/32 | 18/32 | 19/32 |
| No AdaLN | 14/32 | −1.7 | 13/32 | 15/32 | 13/32 | 17/32 |

How to read it:
- Under SIFT with the turn confound removed, **our variants reverse in diagonal commands, and minWM, WorldPlay, Yume, WorldCam and Astra are at chance.**
- This is a *stronger* separation than PCA gives for minWM and WorldPlay.
- **Matrix-Game is the one baseline that SIFT says reverses on diagonals** (27/32 and 31/32), whereas PCA says its BL goes backward in only 5/32 absolute. Check this one visually before claiming anything.

**Sign-rule agreement over all 256 rollouts per model.** Each axis is scored only when it is commanded; PCA uses the rest offset.

| model | SIFT obey % | PCA obey % | SIFT backward-throttle correct (B,BL,BR; n=96) | PCA same | Spearman(−rec, g0) | Spearman(−tx, g1) |
|---|---|---|---|---|---|---|
| Default | 90.6 | 98.4 | 89.6 | 95.8 | 0.80 | 0.88 |
| Batch64 | 95.7 | 100.0 | 96.9 | 100.0 | 0.78 | 0.88 |
| pca4 | 94.1 | 100.0 | 94.8 | 100.0 | 0.82 | 0.88 |
| pca2 | 95.7 | 97.7 | 93.8 | 93.8 | 0.79 | 0.92 |
| Batch16 (4node) | 88.7 | 93.0 | 78.1 | 81.2 | 0.76 | 0.92 |
| No Act. Tok. | 89.5 | 95.7 | 79.2 | 88.5 | 0.76 | 0.89 |
| No AdaLN | 43.8 | 55.5 | 8.3 | 2.1 | 0.56 | 0.75 |
| minWM | 80.9 | 97.3 | 84.4 | 93.8 | 0.54 | 0.81 |
| Matrix-Game | 95.7 | 88.3 | 90.6 | 70.8 | 0.80 | 0.91 |
| WorldPlay | 88.7 | 84.4 | 92.7 | 58.3 | 0.68 | 0.93 |
| Yume | 74.2 | 71.9 | 61.5 | 26.0 | 0.42 | 0.90 |
| WorldCam | 67.2 | 65.2 | 39.6 | 9.4 | 0.15 | 0.93 |
| Astra | 62.9 | 62.1 | 30.2 | 18.8 | 0.49 | 0.92 |
| No Critic | 41.0 | 46.5 | — | — | — | — |

Takeaways:
- **Yaw agrees strongly across readouts**: Spearman(−tx, g1) is 0.75–0.93 for every model.
- **Throttle agrees well for our models** (0.76–0.82) and poorly for WorldCam (0.15), Yume (0.42), Astra (0.49) and minWM (0.54). Those are exactly the models where SIFT's "backward" is inflated by turn leak.
- **The paper's no-AdaLN and No-Critic failures reproduce under SIFT.**

### 2.2 ORB + RANSAC homography near-static test (stationarity/freeze, PCA-free). **Ran on the full panel and is in the supplementary.**

**What it measures.** `cv2.ORB_create(3000)` keypoints, descriptor matching, then `findHomography(RANSAC, 5.0)`. It counts verified inliers between the first generated frame and the 6 s frame. A rollout is near-static if the count is > 600.
- That is the submitted and supplementary rule (supp. `ActForcing_extracted/AnonymousSubmission2027.tex`:1745-1749, 1920-1923).
- The post-submission v2 rule uses > 500 together with a 60° direction cone (`grids/eval/build_final_flags.py`:27-36: `CTRL_ORB_T=500`, `CTRL_COS_DEG=60`; `fleet30s_orb.py` docstring).
- The ICLR panel32 rule is a third variant: cos 45°, |z| ≥ 0.15, and ORB 450 kept only as the archived rule (`grids/eval/panel32_control_rule.py`:26-41).

**Code:** `code_release/evaluation/quality/fleet_static_inl.py` (`grids/eval/fleet_static_inl.py`), sharing the ORB primitive with `scene_consensus.py`.

**Outputs:** `~/ARRWM/grids/eval/fleet_static_inl.csv`, 3,328 rows (13 models × 256), columns `static_inl, static`. The copy in `code_release/.../fleet_static_inl.csv` is in the reference pack. Variants: `fleet_static_inl_4s.csv` and `_ctx9.csv`.

**Paper status**
- Main text Table `tab:overall_legit` ("freeze" part of *Control fail*).
- Supplementary Table `tab:quality_denominators` (Active population).
- The ORB keypoint counts for the wet-lens contexts (371 and 104 vs ~2,900–3,000) come from supp:1730-1735.

**Agreement with the PCA magnitude**
- Pooled over 3,328 rollouts: ORB > 600 vs PCA |g| < 0.10 agree on 92.5%. At ORB > 500 the figure is 90.4%.
- The two flag different subsets: 177 ORB-static and 210 PCA-small, with 69 in both.
- On the feature-valid set, **minWM's paper control-fail of 22.1% is entirely ORB-static.** The PCA direction test (cos < 0) flags 0%.
- Astra's 18.8% splits into 10.4% ORB-static and 12.1% PCA direction failures.

**Failure modes:** none on the static test beyond wet-lens contexts (featureless, excluded). ORB/RANSAC relocation itself agrees with humans at 0.70 AUC (supp. Appendix G).

**Cheap to re-run?** Yes. CPU only; the script exists.

### 2.3 Farneback optical-flow divergence (control, PCA-free). **Diagnostics only, not on the panel.**

**What it measures:** mean divergence of the central Farneback flow (< 0 means contraction, i.e. backward). This is rotation- and pan-invariant by construction. It also reads mean horizontal flow (steer).

**Code:** `~/ARRWM/utils/r08_robust_motion.py`, `utils/motion_check.py`, `utils/flow_rolling_maps.py` (docs: `docs/FLOW_ROLLING.md`).

**Outputs**
- `analysis/isambard_pull/repo_text/eval_final/r08_robust_motion.csv`: 48 rows, 6 of our variants × 8 commands on the single context r08. The No-AdaLN variant and baselines are not included.
  - Throttle-sign agreement (CPU, now): **flow_div 36/36**, SIFT recession 35/36, PCA 35/36.
- `analysis/eval_final/flow_viz/motion_check.csv` plus `mc_*/motion_check.csv`: training-time pilot rollouts on r08 only.

**Paper status:** not in the paper.

**Cheap to re-run on the full panel?** Yes, CPU. This is the obvious turn-robust complement to SIFT recession: it addresses the Yume BR confound directly.

### 2.4 Raw CoTracker camera motion and RANSAC-affine drift on the no-op set (same tracker, no PCA)

**What it measures:** CoTracker grid tracks, then a RANSAC affine start→end fit. Reported quantities:
- `camera_motion`: median inlier displacement.
- `forward`, `roll`.
- Residual movers (`signs_of_life`).

**Code:** `code_release/evaluation/quality/stationary_cotracker.py`, `stationary_signs.py`, `stationary_freeze.py`.

**Outputs:** `grids/eval/out/stationary_cotracker.csv` (438 rows: 13 models + real, 25–32 each), `stationary_signs.csv`, `stationary_freeze_ref.csv`, `stationary_refmetrics.csv` (LPIPS/SSIM/PSNR vs freeze). `fleet_cotracker.csv` has 326 directional rows.

**Agreement:** Spearman(camera_motion, |z − z_rest|) = 0.80 (n = 438, computed now). Median camera_motion (px):

| model | median | model | median |
|---|---|---|---|
| Batch64 | 0.34 | real footage | 1.06 |
| WorldPlay | 0.38 | Matrix-Game | 1.36 |
| pca4 | 0.54 | Default | 1.50 |
| | | minWM | 2.33 |
| | | WorldCam | 3.95 |
| | | Yume | 4.84 |
| | | Astra | 77 |

**Paper status:** the supplementary "Full Stationary Evaluation" (camera drift and residual animation).

**Caveat:** it uses the same tracker, so it is only "PCA-free", not "tracker-free".

### 2.5 VLM judges (quality only; none asks about direction)

All details are in the subagent findings below; paths are under `~/ARRWM/grids/eval/`.

| probe | models | question | outputs | in paper |
|---|---|---|---|---|
| `vlm_external.py` (deployed geometry / style / novel) | Qwen3-VL-8B | "SIGNIFICANT uncanny or reality-breaking failure", style departure, new object | `results_external_vlm.csv` (3,328 rows); `_ctx9` (3,328) | main Geom. column; supp. App. G (AUC 0.78) |
| `blind_vlm_probes.py` / `blind_vlm_adjudicate.py` | Qwen3-VL-8B, InternVL3-8B, Cosmos-Reason1-7B | same probes on blind100 | `out/blind_vlmprobes_*.csv` (100 rows each) | supp. App. G (0.78 / 0.75 / 0.74) |
| `melt_vlm_bench.py` | Qwen2.5-VL-7B, InternVL3-8B, Cosmos-Reason1-7B | "melted, warped, smeared or geometrically impossible" | `out/melt_vlm_*.csv` (84 rows); `~/ARRWM/melt_vlm_cosmos_reason1_7b.csv` is byte-identical | supp. App. G (0.71 / 0.68) |
| `noop_vlm.py` | Qwen3-VL | style / implausibility under "HOLD STILL" | `noop_vlm_results.csv` (416 rows) | no-op quality |
| `vlm_judge.py`, `qwen3_judge.py`, `internvl_judge.py`, `multi_judge.py` | MiniCPM-V-4.5, Qwen3, InternVL3.5 | pairwise plausibility | `vlm_judge_results.jsonl` (5,531) | no. Best accuracy 67–68% vs pixel composite 78% (`REPORT.md`:146-222) |

`grids/eval/REPORT.md`:133-135 states: "`action_follow` … is invisible to every reference-free metric tried; it needs action-conditioned evaluation (e.g., flow-direction vs commanded action)". **No VLM direction judge exists.**

### 2.6 Human annotations

| file | rows | what | direction? |
|---|---|---|---|
| `grids/eval/human_tiers.csv` (= `code_release/.../human_tiers.csv`), `gt.json` | 84 (12 scenes × 7 ablations) | tier 0–10, style_shift, **action_follow** | binary only. 0 for 11 videos (all noadaln). **Not blind**: the annotator saw `grids/GRID LAYOUT.txt` with variant names, and scene IDs carry the command |
| `~/blind100_labels_and_scores.csv` | 100 (13 models, blinded `~/blind100/V###.mp4`) | geom mangle 36, style 20, scene 19, shimmer, implausible, static 2 | no. Two notes say "no movement" |
| `grids/eval/out/popin_annot/popin_annotations.csv` | 100 | blank sheet | never filled |
| `out_iclr_long_relocation_20260920/long_relocation_human_adjudication.csv` | 27 | relocation | no |
| `analysis/ode_step500_u6ye/conjuration_v2_full_window/human_hand_adjudication.csv` | 26 | conjuration | no |

`grids/eval/pca_blind_human.py` runs PCA over the *quality metrics* against blind100 error dimensions. It is unrelated to control and its output went to stdout only.

**Appendix G statistics** (supplementary as reviewers saw it, `aaai/ActForcing_extracted/AnonymousSubmission2027.tex`):
- **Geometry**, 36 mangle labels on 100 videos (2055, 2103-2121): Qwen3-VL 0.78; InternVL3 0.75; Cosmos 0.74; PAL4VST 0.77; melt Cosmos 0.71; melt Qwen2.5 0.68; Depth-Anything curvature 0.52.
- **Style**, 20 labels (2142-2168): DINOv2 drift 0.72 (threshold 0.72); CLIP 0.70.
- **Relocation**, 19 labels (2210-2236): ORB+RANSAC 0.70; DINOv2 0.72; AKAZE 0.63; SIFT 0.62; ORB without RANSAC 0.54. Flagged below 50 inliers.
- **Conjuration**, 15 positives / 22 negatives (2288-2311): RT-DETR P 1.00, R 0.80, F1 0.89.
- **HF degradation**, 13 haze labels on 112 videos (2372-2409): sibling-relative Laplacian 0.85.
  - `blind100_hf_instructions.md` says "0.86 vs 84 labels". This disagrees with the paper; resolve it before quoting.
- **No agreement statistic for the control readout and none for the legitimacy score** (asked by GnTf and bxvi).

### 2.7 DINO and depth probes (quality)

| probe | code | measures | outputs | paper use |
|---|---|---|---|---|
| DINOv2 drift | `blind_dino_drift.py`, `fleet_style_6s.py` | 1 − cos(context, end embedding) | `out/blind_dino_drift.csv` (100), `fleet_style_6s.csv` | deployed style instrument |
| Depth-Anything-V2 roughness | `blind_depth.py`, `depth_local.py` | roughness and temporal instability | `out/blind_depth.csv` (100), `out/geometry_depth_local.csv` (84) | reported, not deployed (0.52 AUC) |
| RAFT + IQA batteries | `run_flow_battery.py`, `run_drift_battery.py` | RAFT warp error, CLIP-Temp, DINO consistency, IQA drift | `results_flow.csv`, `results_drift.csv` (2,016) | early quality screening only. **Not egomotion.** |

### 2.8 Things that do not exist

- **Camera-pose estimators** (MegaSaM, VGGT, DPVO, DROID-SLAM, COLMAP, MASt3R/DUSt3R), an `findEssentialMat`/`recoverPose` pipeline, or a second point tracker (TAPIR, LocoTrack): no code in the repo outside `third_party`/venvs, and no outputs.
- **WorldRoamBench-style action recovery or an inverse-dynamics model applied to rollouts:** none.
  - `latent_actions/train_motion_2_action.py` is a motion→recorded-action regressor from early latent-action work, with commented-out cluster paths. It was never applied to rollouts.
- **Paper §4.1 claim** that "existing image-based camera estimators cannot provide this comparison reliably". The only local quantitative evidence for it is the SIFT turn-leak documented in `METRICS.md`:14-18 and the pure-turn contraction counts above. See §7 for transcripts.

### 2.9 Physical-sensor validation of the PCA axes (rebuttal analysis A, done 2026-10-24)

This covers training data, not rollouts. Summarised in `rebuttal/analysis/A_summary.md`:
- PC0 vs wheel speed: r = 0.66 (Spearman 0.75), n = 387k windows.
- PC1 vs gyro yaw: r = 0.56. Sign agreement 83.9% at |yaw| > 20°/s.
- PC1 balanced accuracy on gyro turns: 0.84 (0.6 s window) and 0.92 (3 s window). The recorded command scores 0.82 and 0.93.

This answers 6tm1 Q1 and ruK1 ("same command ↔ physical motion") for the *labels*. It is complementary to the rollout-level SIFT evidence.

---

## 3. Legitimacy recomputed with a PCA-free direction test

Population and rules:
- Feature-valid population: n = 240 per model, from `grids/eval/out/fleet_legit.csv`.
- The paper rule is reproduced exactly: legit = ¬(ORB-static ∨ PCA cos < 0) ∧ all five quality passes. The PCA term is the > 90° test.
- **SIFT-dir** replaces the PCA direction term with the SIFT sign rule (`fleet_obey.csv:obey`).
- **PCA-sign** uses the same sign rule but in PCA. This is the like-for-like control for the rule change.
- All values are %, except κ, which is Cohen's kappa for SIFT vs PCA sign-obey.

| model | ORB static | PCA dir fail | Ctrl fail (paper) | SIFT obey | PCA obey | agree | κ | Ctrl fail SIFT | **Legit paper** | **Legit SIFT-dir** | Legit PCA-sign | quality pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Default (pca8) | 0.4 | 0.0 | 0.4 | 91.2 | 99.2 | 92.1 | 0.16 | 9.2 | **72.5** | **65.4** | 71.7 | 72.9 |
| Batch64 (16node) | 1.2 | 0.0 | 1.2 | 96.7 | 100 | 96.7 | 0.00 | 4.6 | 63.7 | 62.1 | 63.7 | 65.0 |
| minWM | 22.1 | 0.0 | 22.1 | 82.5 | 99.2 | 81.7 | −0.02 | 35.4 | 59.2 | 50.4 | 59.2 | 79.2 |
| pca4 | 1.2 | 0.0 | 1.2 | 95.4 | 100 | 95.4 | 0.00 | 5.4 | 53.3 | 51.2 | 53.3 | 54.6 |
| No Act. Tok. | 4.6 | 0.4 | 5.0 | 90.4 | 97.1 | 91.7 | 0.30 | 14.2 | 47.9 | 44.2 | 46.7 | 52.5 |
| pca2 | 3.3 | 0.8 | 4.2 | 96.7 | 98.3 | 98.3 | 0.66 | 6.7 | 39.2 | 37.9 | 38.3 | 42.1 |
| Yume | 1.2 | 4.2 | 5.4 | 73.8 | 72.1 | 74.2 | 0.35 | 27.5 | 35.8 | 33.3 | 34.6 | 40.8 |
| Batch16 (4node) | 1.7 | 0.8 | 2.5 | 89.2 | 95.0 | 90.8 | 0.38 | 12.5 | 30.8 | 27.1 | 28.7 | 31.7 |
| Astra | 10.4 | 12.1 | 18.8 | 62.9 | 63.3 | 74.6 | 0.45 | 42.9 | 20.8 | 16.2 | 15.4 | 32.9 |
| No AdaLN | 16.7 | 32.1 | 40.8 | 42.1 | 56.7 | 78.8 | 0.58 | 61.3 | 19.2 | 13.3 | 14.6 | 37.5 |
| WorldPlay | 0.8 | 0.0 | 0.8 | 89.6 | 90.4 | 85.0 | 0.17 | 11.2 | 7.1 | 6.2 | 7.1 | 7.1 |
| WorldCam | 10.0 | 3.3 | 12.9 | 67.9 | 72.1 | 72.5 | 0.35 | 36.2 | 3.8 | 3.8 | 3.8 | 12.9 |
| Matrix-Game | 0.0 | 0.0 | 0.0 | 95.4 | 90.8 | 90.4 | 0.26 | 4.6 | 2.5 | 2.5 | 2.5 | 2.5 |

Pooled over 3,120 rollouts: SIFT and PCA sign-obey agree on 86.3%, κ = 0.47. Per-model κ is low wherever one readout is near 100%, so κ is uninformative for our models.

Reading:
- Swapping in the PCA-free direction test **costs our Default 7 points and minWM 9 points**.
- **The top-3 order and the Default − minWM gap (15.0 pts) are preserved.**
- For every external model except minWM, legitimacy is limited by quality, not by the control readout: their legit is unchanged within about 2.5 points.

**Caveats to state**
- The SIFT sign rule is stricter than the paper's 90° cone on diagonals: both commanded axes must have the correct sign.
- SIFT's contraction is turn-leaky (§2.1). Some of Default's 9% SIFT failures are turn-leak cases on diagonals (BR: 24/32 contract vs 30/32 PCA-backward). On pure L, Default contracts in 14/32 rollouts and PCA puts 11/32 below rest, so pure turns also carry slight real backward drift.
- For the rebuttal, the cleaner statement is the turn-controlled paired test (§2.1 table).

**Revised-paper rule for reference.** In `grids/eval/out/final_v2_numbers.json` (ORB 500, 60°), Default is 55.0% and minWM 44.2%; McNemar p = 0.025 on 134 discordant pairs.

---

## 4. What could be run cheaply on existing rollouts (CPU unless noted)

These are suggestions only. Per the user's rules, nothing is launched without an OK.

1. **Farneback divergence plus mean horizontal flow over the full 13 × 256 panel.**
   - Turn-robust throttle sign. It directly addresses the Yume BR / turn-leak question.
   - Code exists (`utils/r08_robust_motion.py`, `motion_check.py`); it needs a path resolver for `grids/baselines/A_*` and `tiles_new`.
   - Hours on CPU.
2. **SIFT with context frames trimmed** and recession reported only on generated frames. This fixes the WorldCam and minWM dilution.
3. **Homography decomposition or essential matrix** (`cv2.findEssentialMat` + `recoverPose` with an assumed intrinsics FOV) on stride-3 SIFT/ORB pairs. This gives a signed forward-translation component and yaw separately, avoiding the similarity-scale turn leak. New code, CPU.
4. **Blinded human direction labels** on a small stratified sample, e.g. 8 models × 8 commands × 4 contexts ≈ 256 clips, or just the disputed cells (Yume BR/R/FR, WorldPlay BR/BL, minWM BR, MG BL).
   - Show only the generated segment and ask "forward / backward / none" and "left / right / none".
   - The blind100 tooling (`grids/eval/blind100_common.py`, `popin_annotate.py` filmstrips) can be reused.
   - A second annotator would allow inter-rater κ.
5. **A VLM direction judge** (Qwen3-VL-8B is already set up in `grids/eval/venv_qwen3`) asked the same two questions. GPU, under 1 h for 3,328 clips. Its reliability on egomotion is unknown, so validate it against item 4.
6. **A pose estimator** (VGGT / MegaSaM / DPVO) on a subset. Needs installation and GPU; nothing exists locally.

---

## 5. Suggested rebuttal use

- **cUmd W1/Q1 (Yume BR).**
  - Reproduce 21/32 vs 1/32.
  - Then show the same SIFT measure contracts in 22/32 of Yume's *pure-right* and 16/32 of its *forward-right* rollouts.
  - In a paired, turn-controlled comparison, Yume BR exceeds Yume R in only 18/32 contexts, versus 32/32 for Default.
  - So the contraction is a turn/roll artefact of the similarity fit. Yume rolls a median +16° in BR (WorldCam +19°; ours +9°). The turn leak of the similarity fit is already documented in METRICS.md:14-18.
- **All five reviewers (circularity).**
  - Report the §3 table: the PCA-free SIFT direction test keeps the ranking.
  - Point out that the near-static half of the control test is already PCA-free (ORB), and that it alone drives minWM's 22%.
  - Report the per-model Spearman agreement (yaw 0.75–0.93; throttle 0.76–0.82 on our models).
- **Be candid** that no human direction labels exist, and offer them, or a Farneback run, as a camera-ready addition.

---

## 6. Earlier rebuttal and review-response plans

- **There was no rebuttal plan before the reviews arrived.** "Rebuttal" appears only incidentally in the transcripts ("better learned now than at rebuttal", 0076124a, 2026-09-24T22:34). WorldRoamBench appears once, as a web-search hit (f24c530c, 2026-09-23T11:20). WBench and NavScore never appear.
- The current plan is `~/ARRWM/rebuttal/REBUTTAL_PLAN.md`, a draft dated 2026-10-24. Sections 1–4 are written; §5–7 are pending. Its §4.5 strategy for rollouts is *triangulation*: several independent instruments, each validated on real clips against gyro/wheels, plus blinded humans, all agreeing on ranking and on the reverse / composition / no-op sign decisions.
  - Companions: this file and `independent_metrics_research.md`.
  - **Correction to REBUTTAL_PLAN.md:68:** it says minWM went "59% → 46.7% → 44.2%". The transcript (d811803c, 2026-09-08T11:11) has **45.4%** after the ORB 600→500 change, then 44.2% after 60°.
- Analysis A (`analysis/A_summary.md`) and the MBRA audit (`analysis/mbra_review.md`) cover training data, not rollouts.
- Older uses of "circularity" are about other things:
  - `docs/PANEL_V2_FLAGSHIP.md`:10-11: flagship chosen "on the panel-INDEPENDENT axes only".
  - d811803c, 2026-08-19: fleet_pixscan labels derived from the metric.
- `docs/REVERSE_RECOVERY_EXPERIMENT_0109.md`:418-425 already concedes that the reader is "a frozen optical-flow/PCA proxy rather than vehicle pose or odometry … no … blinded human ratings".

## 7. Transcript findings (`~/.claude/projects/-home-ashish-ARRWM/*.jsonl`, timestamps UTC)

### 7.1 The paper's control test was SIFT-based first, then switched to PCA for consistency, not because SIFT failed

Transcript d811803c-f657-42cb-a5e1-15e57e3086ba.jsonl, 2026-07-28:
- **01:56.** The user asked whether to use "cotracker + RANSAC … or cotracker + PCA as we do in training?". The assistant recommended RANSAC as "model-agnostic", and at 01:57 the user agreed: "ok fine use cotracker + ransac".
- **02:19.** `fleet_obey.csv` was built from `headtohead_extract.py` (incremental SIFT + `estimateAffinePartial2D`). The rule was disobey = static OR wrong sign.
  - Sign calibration on pca8: recession<0 = forward; tx>0 = left.
- **02:22, SIFT legitimacy:** Default 65% vs minWM 50%. Disobey rates: Default 9, minWM 35, Yume 28, Astra 43, WorldCam 36, Matrix-Game 5, No AdaLN 61. These match §3 exactly.
- **02:24.** User: "This was done with PCA by the way, not RANSAC. Can you therefore keep it consistent … with Cotracker PCA as well". At 02:38: "you should have used the cotracker pca numbers instead of recession and tx ty".
- **02:40.** The PCA strict sign rule gave 72 vs 59. At 02:46 the loose rule (cos<0 OR static) gave the same.
- **No one ever cited a contraction or turn confound as the reason for the switch.**
- Rebuttal implication: the PCA-free version of Table `tab:overall_legit` is a pre-existing computation from before submission, not something post hoc.

### 7.2 Control-rule sensitivity (d811803c, 2026-09-08; decisions also dated 2026-09-06 in `docs/PANEL_V2_FLAGSHIP.md`)

- **10:18–10:37.** A "strength < 0.1 = no-op" rule (PCA magnitude) reversed the headline: minWM control fail 9%, legit 68.8% vs Default 56.2% (p = 0.005). **At 11:05 the user reverted it**: "I prefer the ORB test … made a bit harsher".
  - This matters for the rebuttal. The headline depends on using the PCA-free ORB static test rather than a PCA magnitude floor. Be ready to defend that choice: ORB first-vs-end inliers measure the scene not changing, independent of the motion basis.
- **11:11, ORB 600→500.** 500 sits above the 90th percentile of our command-following rollouts (max 428).
  - minWM control fail 22→35%; Default 0.4→3%, Batch64 1→5%.
  - Legit: Default 55.4 vs minWM 45.4, p = 0.04.
  - **11:53, ORB-only control** (no direction test): "changes nothing for 9 of the 14 models … Default 55.4 %, Batch64 51.2 %, minWM 45.4 %". Only No AdaLN (22→44), Astra (12→20), No Critic (77→84) and Yume (1→5) depend on the direction test.
  - **So the post-submission headline is PCA-direction-free.** It rests on ORB plus the five quality instruments; the PCA direction test changes no top-3 number.
- **11:58, direction threshold sweep** (control fail %, ORB 500):

  | model | 90° | 60° | 45° |
  |---|---|---|---|
  | Default | 2.9 | 3.3 | 5.0 |
  | minWM | 35.0 | 36.2 | 37.5 |
  | Yume | 5.4 | 21.7 | 32.5 |
  | Astra | 20.0 | 30.8 | 46.7 |
  | WorldCam | 13.8 | 32.1 | 42.1 |

  **At 12:03 the user chose 60°.** 45° was rejected because 56 diagonal rollouts lie within 1° of the boundary. Final: legit 55.0 vs 44.2, McNemar p = 0.025 (`grids/eval/out/final_v2_numbers.json`). Builder: `grids/eval/build_final_flags.py` with `CTRL_RULE=orb CTRL_ORB_T=500 CTRL_COS_DEG=60`.

### 7.3 Other alternative-motion runs

- **Farneback flow compass on the E1 32-window battery** (244a6b0c, 2026-09-14). Outputs: `~/ARRWM/experiments/e1/out/minwm_compare/summary.md` and `minwm_{dmd,ode}_motion.csv`.
  - Arms: our teacher, init/mse/kl 4-rung, minWM DMD/ODE. This is the ICLR-era battery (9 commands incl. N), not AAAI panel A.
  - Teacher: B −1.05, BR −0.75/−2.52.
  - minWM DMD: B −0.40, with a weak forward axis everywhere (F +0.26, BR +0.07).
  - **Caveat:** minWM's steer sign is opposite to ours on every turning command (FR +2.59 vs teacher −1.53). It looks like a convention flip; check before quoting.
- **SIFT recession was also used to calibrate minWM's command strength** (`utils/minwm_calib.py`; translation 0.08→0.32 per frame; 387196a7, 2026-09-08T09:22; see also `analysis/isambard_pull/repo_text/eval_final/HEADTOHEAD.md`). It was used for ad-hoc sign checks too (LingBot yaw, Astra drift).
- **Never run:** MegaSaM, VGGT, DPVO, DROID-SLAM, COLMAP and DUSt3R/MASt3R. Searching case-sensitively finds no real mentions; the hits were inside base64 data.
  - A `tapnet_env` conda environment exists but was never used for evaluation.
  - DUSt3R/MEt3R was only floated for geometry (2026-07-25).
  - `docs/PAPER_CHANGES.md` D6 calls the CoTracker+RANSAC egomotion pipeline (`stationary_cotracker.py`, `stationary_wedges.py`) "older, unused".
- **The §4.1 claim** "camera estimators … become unreliable when generated scenes deform or when several motion axes must be measured simultaneously" first appears in the tex read on 2026-09-07T21:48 (d811803c). **No experiment supports it.**
  - The nearest evidence is the SIFT turn leak (METRICS.md:14-18; §2.1 pure-turn contraction).
  - It concerns compound motion with a similarity model, not deformation, and it was never quantified in the paper.
- **The Yume BR disagreement is never discussed** in any transcript.

### 7.4 The only human command-following label, vs both readouts

`grids/eval/human_tiers.csv` covers 84 videos: 7 of our variants × 12 scenes, mostly BR/BL. The labels are not blind. Joining them to the fleet flags by scene and model is unverified as the same render.

| | PCA obey = 1 | PCA obey = 0 | SIFT obey = 1 | SIFT obey = 0 |
|---|---|---|---|---|
| Human: follows (73) | 65 | 8 | 57 | 16 |
| Human: does not follow (11, all No AdaLN) | 1 | 10 | 1 | 10 |

PCA agrees with the human label on 75/84 and SIFT on 67/84. These are the transcript agent's numbers; I did not recompute them. There are no human direction labels for any baseline.

# LingBot-World as a 7th panel-A baseline (reviewer cUmd, W4 / Q4)

> **25 Oct: v1 dropped** (decision: not comparing a 14B model against our 1.3B backbone). Only v2 1.3B is used.

Status 2026-10-24 19:15 BST. Inference only, nothing trained. Nothing existing was modified. All new files live under `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/lingbot/` on Isambard (see §7 for why that is not /scratch).

## 1. Protocol being matched (panel A, AAAI Supp. "Cross-Model Evaluation Protocol" / "Baseline Control Interfaces")

- **Contexts.** 32 low-egomotion contexts r00–r31 = `analysis/eval_final/seed65/seed65_rNN.mp4`.
  - Single-image baselines (Matrix-Game 2.0, WorldPlay, Yume) are conditioned on **frame 0** of that clip, which is `seed65_rNN_f0.png`. I verified this: the first output frame of A_worldplay/A_astra/A_yume matches f0 to a mean abs diff of 2–7.
  - Video-context baselines took more frames: minWM 13, Astra 4, WorldCam 65.
- **Commands.**
  - 8 compass commands F,FR,R,BR,B,BL,L,FL, held constant.
  - Plus one no-op per context, which is the zero element of the model's own interface. No-ops are scored separately in the stationary evaluation, not in the 256-rollout fleet.
- **Magnitudes.** Released default magnitudes, fixed across scenes and directions. Diagonals combine translation and yaw at full per-axis magnitude, as minWM/WorldCam/Matrix-Game do.
- **Format.**
  - Native resolution and native fps. The conditioning frame(s) are kept at the start of each mp4.
  - Each clip covers at least 6 s generated. The scorers read the whole file; ORB uses frame `ctx + 6·fps`.
  - Naming: `A_<model>/<model>_rNN_{CMD}.mp4`, 256 per model. No-ops: `A_<model>_noop/<model>_rNN_NOOP.mp4`, following `A_astra_noop_neutral/astra_rNN_NOOP.mp4`.
- **Text-prompt rule.** Remove motion- or agent-referring language when it contradicts the command (paper: "use the released default unless it explicitly contradicts the command").

## 2. Model and version

| | LingBot-World **v1** Base (Cam) | LingBot-World **v2** 1.3B causal-fast |
|---|---|---|
| name here | `lingbot1` | `lingbot2` |
| HF | `robbyant/lingbot-world-base-cam` (created 2026-01-26; 160 GB, Wan2.2 i2v-A14B MoE, bidirectional) | `robbyant/lingbot-world-v2-1.3b-causal-fast` (DiT 2026-09-04; T5/VAE/tokenizer from the 14B release, byte-identical to v1's by HF sha256) |
| code | github Robbyant/lingbot-world @a43bec7 | github Robbyant/lingbot-world-v2 @1895d30 |
| why | the version the reviewer names; public well before the deadline; covers backward and stationary | the existing `code_release/baselines/lingbot_runner.py` already drives it (ICLR panel32) and it is cheap (13 s per rollout) |
| interface used | released **act2cam keyboard interface** (`--allow_act2cam --action_string`, `wan/utils/wasd_ijkl_to_c2ws.py`) → c2w poses → Plücker | c2w OpenCV pose files (`poses.npy` + `intrinsics.npy`) via the existing runner, unchanged |
| sampler | release act2cam scripts: 20 UniPC steps, shift 10, CFG (5,5), config negative prompt, base_seed 42 | causal_fast 4 steps per chunk, chunk 4, local_attn 18, sink 6, shift 5, seed 1 (runner) |
| frames / fps | 101 = 1 ctx + 100 gen (6.25 s) @16 fps | 109 = 1 ctx + 108 gen (6.75 s) @16 fps. 28 latents is the smallest multiple of the 4-latent chunk covering 6 s |
| resolution | **832×464** (see §6) | **832×464** |
| conditioning | single image `seed65_rNN_f0.png` | same |

I ran both. v2 is cheap (about 20 min of one node). v1 is the reviewer-named model and costs about 6.6 h of one node.

## 3. Command mapping (held for every frame)

**v1 (release-default keys: `move_speed` 0.05 per frame, yaw 2°/frame; j = yaw left, l = yaw right; a/d are strafes and are not used):**

| cmd | F | B | L | R | FR | FL | BR | BL | NOOP |
|---|---|---|---|---|---|---|---|---|---|
| keys | `w` | `s` | `j` | `l` | `wl` | `wj` | `sl` | `sj` | `none` (identity pose every frame) |

Each command is passed as `action_string="<keys>-101"`. `vis_ui=False` is set because the vendor default draws a key/rotation HUD on the frames; generation itself is unchanged. Intrinsics are those of the released 832×480 examples (fx 502.91, fy 503.11, cx 415.78, cy 239.78).

**v2 (existing runner `make_poses`, unchanged):**
- F/B: ±0.25 c2w units per frame along camera z.
- L/R: ∓/±0.75° yaw per frame. Turn in place.
- Diagonals: both together.
- N: identity pose every frame.

0.25 per frame matches the released example trajectories (examples/00 and 05: median |t| 0.27 per frame, mean forward z 0.23 per frame). v2 ships no key→pose generator, so this is the same authored-generator situation as WorldCam. The values are the ones already used for the ICLR panel. Note that the two versions therefore use different units (see §6).

**Caption.** The caption is `"A first-person view of an outdoor environment."` for every command, NOOP included, in both versions. It is the same prompt as the ICLR panel32 LingBot run, and it contains no motion or agent words, so no separate neutral no-op caption is needed.
- **Deviation from minWM/WorldCam.** Those baselines used the delivery-robot caption. Smoke 1 used it too (job 7686176), and LingBot rendered a **third-person toy robot driving in the scene** in 11 of 12 v2 rollouts (`rebuttal/lingbot_smoke/sheet_v2_r0{0,8}.png`).
- That is the caption-contradicts-command case the paper's rule covers, so I switched before the full run.

## 4. Smoke-test evidence

Local copies are in `~/ARRWM/rebuttal/lingbot_smoke/` (smoke 1 = robot caption, rejected; `smoke2/` = final settings). Contact sheets show frames 0, ⅓, ⅔ and last. SIFT is `robust()` copied from `headtohead_extract.py`: recession > 0 means backward, tx < 0 means right turn.

**v2, smoke2** (`smoke2/sheet_v2_r00.png`, `sheet_v2_r08.png`). All 9 rollouts have the right sign on every commanded axis.

| rollout | recession % | tx | visual |
|---|---|---|---|
| r00_F | −31.6 | −150 | walks forward along the steps |
| r00_B | +8.6 | +42 | pulls back; a person is conjured mid-frame |
| r00_L | +9.1 | +982 | strong left pan |
| r00_FR | −31.0 | −298 | forward and right; the building drifts left |
| r08_F | −77.4 | −253 | forward; a walking figure is conjured |
| r08_B | +38.2 | +153 | backward; scaffolding enters from the right |
| r08_R | +1.9 | −42 | **weak** right turn |
| r08_BL | +29.8 | +870 | back and left |
| r08_NOOP | 0.0 | 0.3 | static (holds still) |

**v1, smoke2** (`smoke2/sheet_v1.png`; single-GPU mode, 328 s per rollout):
- r00_B pulls back correctly (recession +10.3, tx +114).
- **On r08, v1 drives forward-right regardless of the command.** NOOP gives recession −389, F gives −284, and L gives −909 with tx −1320.
- The control signal does reach the model: pixel difference from NOOP at frame 100 is 26 for F and 50 for L.
- v1 therefore shows strong continuation/prior motion and a non-stationary no-op on at least this context. That is a model property the benchmark should record, not a pipeline bug.
- With the robot caption (smoke 1), v1 also produced scene "cuts" by frame 33.

Format of both versions: h264 mp4, 16 fps, 832×464, 1 context frame first. Each mp4 has a `.json` sidecar with seed image sha256, caption, magnitudes, frames and timing.

## 5. Full run

- **Job.** `lb-panelA`, Slurm **7686524**, 1 node and 4 GH200s, one process per GPU, contexts sharded `i::4`. It is resumable (existing files are skipped) and exits when done.
  - It was submitted with `--dependency=afterany:7686519`. That job is `rb-critic-shuffle`, which took our second node slot while smoke 2 was finishing, so this keeps the session at ≤ 2 nodes. rb-critic-shuffle ended early, so lb-panelA started at 17:48:57 UTC on nid010609.
  - Script: `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/lingbot/code/lb_panelA.sbatch`, which sources `code/lb_common.sh`. The v1 runner is `code/lingbot1_panelA_runner.py`; v2 uses `$ARR/code_release/baselines/lingbot_runner.py` read-only.
  - Python: a new venv `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/lingbot/venv`, created `--system-site-packages` on top of the untouched `arrwm` env (torch 2.10 cu128, flash-attn 2.8.3). Nothing was installed into `arrwm`.
- **Phase 1, v2.** 32 × 9 = 288 rollouts.
  - Directional: `out/A_lingbot2/lingbot2_rNN_{CMD}.mp4` (256).
  - No-op: `out/A_lingbot2_noop/lingbot2_rNN_NOOP.mp4` (32).
  - **Done.** The job started at 17:48:57 UTC and logged `V2_DONE rc=0 dir=256 noop=32` at 18:07 UTC.
  - Spot check on r05: all 8 commands have the correct SIFT sign on every commanded axis, and NOOP is static (recession −0.4, tx 1.1). Local copy: `rebuttal/lingbot_smoke/full_spot/`.
- **Phase 2, v1.** 288 rollouts at about 335 s each, 72 per GPU, so about 6.7 h. It started at 18:09 UTC; the first files (`lingbot1_r00_F`, `lingbot1_r01_F`) were written at 18:15 UTC.
  - Directional: `out/A_lingbot1/lingbot1_rNN_{CMD}.mp4`.
  - No-op: `out/A_lingbot1_noop/lingbot1_rNN_NOOP.mp4`.
  - ETA about 00:50 UTC (01:50 BST) on 25 Oct, inside the 16 h limit.
- **Logs.** `logs/lb-panelA_7686524.out` (lines `V2_DONE …` and `V1_DONE … dir=256 noop=32`) and `logs/panelA_7686524/v{1,2}_gpu*.log`.
- **Pull to local** (new directories only):
  ```
  for m in lingbot1 lingbot2; do for s in "" _noop; do
    rsync -a --include '*.mp4' --include '*.json' --exclude '.*' \
      as1748.u6ye@u6ye.aip2.isambard:/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/lingbot/out/A_${m}${s}/ ~/ARRWM/grids/baselines/A_${m}${s}/
  done; done
  ```

## 6. Deviations and risks

- **Resolution 832×464, not 832×480.** The vendor computes `lat_h = round(sqrt(480·832·480/832) // 8 // 2 * 2)`, and float error makes `sqrt(230400)` fall just below 480, giving 464. This is the released pipeline's native output for an 832×480 input; I did not patch it. It matches the paper's "native resolution, no shared resizing".
- **Horizon.** v1 generates 6.25 s and v2 6.75 s, against "≥ 6 s" for the other baselines (minWM is the 4.8 s outlier). ORB's 6 s frame is index 97, which is inside both.
- **v1 and v2 magnitudes are in different, non-metric units** (0.05 vs 0.25 per frame; 2° vs 0.75°).
  - v1 uses the release's own key generator, so its values are the purest "released default" of any baseline.
  - v2 has no key generator; its translation matches the released example trajectories.
  - At v1's default, r08 shows the prior motion dominating. A reviewer could argue v1 is under-driven. A cheap follow-up is a 2-context subset with v2-matched poses, but I did not run it (decision for you).
- **Caption change.** We do not use the delivery-robot caption that minWM/WorldCam got (§3). This is documented by smoke-1 evidence, and the rule is the paper's own.
- **Conjured objects.** Both versions sometimes add people or vehicles even with the neutral caption, e.g. v2 r08_F and r00_B. The conjuration and relocation instruments will register this; it is a real model behaviour.
  - Per `ARRWM/CLAUDE.md`: generated people are synthetic, but check frames before using any in figures.
- **Domain.** LingBot was trained on game-engine and web video. FrodoBots fisheye, overexposed robot-height views are out of domain, as they are for the other non-FrodoBots baselines.
- **Clifton certificate.** It expires about 23:29 BST tonight, so v1 completion cannot be checked from here until it is renewed.

## 7. Infrastructure note: /scratch quota is full

The /scratch project quota (pid 822802) is at **5.002T / 5T**. `git clone` into scratch failed with "Disk quota exceeded". All LingBot material therefore lives under `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/lingbot/` (weights 157 GB, venv, outputs).
- The user's own h9l/h9n jobs write to `/scratch/.../dream4` (3.0 TB), so they may hit the same quota. I did not touch them.

## 8. Scoring plan (not run; every output goes to a new file)

No panel-A scorer knows these models yet. Each needs a one-line registry entry or path branch. Put the new outputs in `~/ARRWM/grids/eval/out/lingbot/`. Run from `~/ARRWM/code_release`, because `load_pca` reads the relative path `preprocessing/checkpoints/pca_basis.pt`.

1. **SIFT head-to-head plus frozen CoTracker-PCA** (GPU; minutes for 256 rollouts): `code_release/evaluation/headtohead_extract.py`.
   - `vid_path()` (lines 23–36) hard-codes models, and an unknown name falls through to "ours". Add `if m in ("lingbot1","lingbot2"): return f"{HOME}/ARRWM/grids/baselines/A_{m}/{m}_r{wi:02d}_{d}.mp4"`. The scripts read the whole file at native fps and resolution; there is no 6 s cut, the same as the released baseline CSVs.
   - Run: `cd ~/ARRWM/code_release && AF_ROOT=$PWD HH_MODELS=lingbot1 HH_OUT=../grids/eval/out/lingbot/headtohead_lingbot1.csv python evaluation/headtohead_extract.py`, then the same with lingbot2.
   - Then derive the `fleet_obey`-style SIFT obey, PCA obey and `cos` columns with the inline formulas recorded in the 2026-07-28 transcript (also summarised in `eval_methods_inventory.md` §2.1):
     - SIFT obey: `sign(recession)` matches the commanded F/B sign and `sign(tx)` matches the commanded L/R sign.
     - PCA obey: signs of g0 and g1.
     - `cos`: cosine of (g0, g1) against `T={F:(1,0),B:(-1,0),R:(0,1),L:(0,-1),FR:(1,1),FL:(1,-1),BR:(-1,1),BL:(-1,-1)}`.
2. **ORB static** (CPU): `code_release/evaluation/quality/fleet_static_inl.py`.
   - Add `"lingbot1":1,"lingbot2":1` to `CTX` (line 9).
   - Run `AF_FLEET_DIR=~/ARRWM/grids AF_STATIC_MODELS=lingbot1,lingbot2 AF_STATIC_OUT=…/static_inl.csv`.
   - Do not use `grids/eval/fleet_static_inl.py`, which appends to the canonical CSV.
3. **Five quality instruments.** First patch `code_release/evaluation/quality/fleet_common.py:77` `EXT_CTX` to add `lingbot1/2: 1`, and write a 256-row index CSV (`scene,model`) and pass it as `AF_FLEET_INDEX`.

   | instrument | script | how to run |
   |---|---|---|
   | Geometry | `vlm_external.py` (Qwen3-VL-8B, `venv_qwen3`) | Add the models to `MODELS` (line 26) and `CTX_FRAMES` (line 45). Set `AF_VLM_MODELS`, `AF_VLM_OUT` and `AF_TILES_DIR=grids/eval/tiles_new:grids/eval/tiles`. Pass all 256 scene names as arguments. |
   | Style | `fleet_style_6s.py` | `AF_STYLE_OUT` |
   | Conjuration | `popin_fleet_all.py --span 6 --backend rtdetr` | `AF_POPIN_OUT` |
   | HF | `fleet_hf.py` | Add an `AF_HF_OUT`; the output path is hard-coded at line 9. |
   | Relocation | a new copy of `grids/eval/nocritic_reloc_v2.py` against `out/reloc_reference_pack_3000.npz` | Set ctx to 1 and the end frame to ctx + 6·16. |
4. **Legitimacy aggregation**: `grids/eval/build_final_flags.py` with `CTRL_RULE=orb CTRL_ORB_T=500 CTRL_COS_DEG=60`.
   - Patch first:
     - add an output tag so it does not overwrite `final_flags_v2.csv` / `final_v2_numbers.json`;
     - add a lingbot block modelled on the No-Critic block (lines 39–48).
   - Keep `EXT` unchanged so the existing six baselines' numbers do not move. The new model is scored against the existing peer references.
5. **Stationary evaluation**: score the `A_lingbot*_noop` sets with the stationary pipeline (`stationary_evaluation_neutral/MANIFEST.csv` format, files `lingbot1_rNN.mp4`).

CoTracker, DINO and RT-DETR each need one GPU, and the VLM needs `venv_qwen3`. SIFT, ORB, HF and relocation run on CPU.

## Release dates (checked 2026-10-25 against the HF and GitHub APIs)
- v1 `lingbot-world-base-cam`: HF 2026-01-26 (the version cUmd names; six months before submission).
- Also before the deadline: `lingbot-world-base-act-preview` 2026-02-28, `lingbot-world-fast` 2026-04-01.
- v2 first release: `lingbot-world-v2-14b-causal-fast` HF 2026-07-08, GitHub `Robbyant/lingbot-world-v2` created 2026-07-08 (the "July release" cUmd mentions, three weeks before the 29 Jul submission).
- v2 `1.3b-causal-fast` (the one we ran): HF 2026-09-04, weights uploaded 2026-09-07, after both the main submission and the 15 Aug supplementary. Same day: `v2-14b-bid`, `v2-14b-causal-pretrain`.

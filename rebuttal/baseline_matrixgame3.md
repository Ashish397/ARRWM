# Matrix-Game 3.0 as a new panel-A baseline (AAAI-27 #40129, reviewer cUmd)

Written 2026-10-24. Status at hand-off: full panel-A job **7686308 (`mg3-panelA`) RUNNING** on 1 Isambard node (nid010538, 4× GH200), producing correct files. Inference only; no training.

## 1. Protocol being mirrored (Matrix-Game 2.0 on panel A)

Sources: supp. `aaai/ActForcing_extracted/AnonymousSubmission2027.tex` §"Cross-Model Evaluation Protocol" (l.976–1143) and §"Baseline Control Interfaces" (l.1145–1361); runner `code_release/baselines/matrixgame_runner.py`; `sbatch/matrixgame_{full,noop}.sbatch`; outputs `grids/baselines/A_matrixgame/`.

- Contexts: 32 low-egomotion windows r00–r31 (`analysis/eval_final/seed65/seed65_rNN.mp4`, 65 frames, 832×480). Single-image baselines take **frame 0 of seed65_rNN.mp4**. I verified this for MG2 by comparing frames: MG2 output frame 0 best matches seed frame 0 (MAE 5.5 vs ≥25 for frames 32/64) after its vendor `resizecrop` to 352:640.
- Commands: 8 compass commands, F FR R BR B BL L FL, held constant for the whole rollout, plus one NOOP per context (all-zero keyboard+mouse).
- MG2 mapping: keyboard `forward`/`back`; turns on mouse yaw ±0.1 (released benchmark `CAM_VALUE`); diagonals = key + yaw; NOOP = all zeros.
- Sampling: released checkpoint/sampler/steps/guidance, fixed seed reused for every context and command.
- Output: native resolution and fps.
  - MG2: 640×352, 25 fps, 201 frames (8.04 s), frame 0 = reconstructed context (EXT_CTX=1).
  - Directional rollouts go to `A_matrixgame/matrixgame_rNN_D.mp4`; NOOP went to a separate `A_matrixgame_noop/`.

## 2. Release used

- **Weights**
  - HF `Skywork/Matrix-Game-3.0`, revision `382aa382a03cec057360755aa72c7735025770bb`, Apache-2.0, public. Downloaded 2026-10-24 (39 GB).
  - Files: `base_distilled_model/` (5B DMD-distilled Wan2.2-TI2V-5B action model), T5 umt5-xxl encoder and tokenizer, `Wan2.2_VAE.pth`, `MG-LightVAE_v2.pth` (the last is unused).
  - Not downloaded: the 28B-MoE (not in this repo) and `base_model` (50-step, CFG). Only the distilled 5B is the released real-time interactive model.
- **Code**: SkyworkAI/Matrix-Game `Matrix-Game-3/`, local checkout `third_party/Matrix-Game` (commit 71c3cd7). It carries three small local patches that already existed (`git diff`):
  1. an env-var hook `MG3_KEYBOARD_ACTION`/`MG3_MOUSE_ACTION` in the vendor `get_current_action()`, which replaces stdin input with a fixed key;
  2. a `--t5_cpu` fix (not used here);
  3. `model.py` imports the attention *dispatcher*, so `--fa_version` is honoured.
- **Interface** (vendor `pipeline/inference_interactive_pipeline.py`):
  - Image + text prompt, then 6-d keyboard `[W,S,A,D,space,attack]` and 2-d mouse `[pitch,yaw]`.
  - Interactive vocabulary: W/S/A/D/Q(none) and I/K/J/L/U(none), with `CAM_VALUE=0.1`.
  - The vendor converts keys to camera poses itself (`compute_all_poses_from_actions`: 12.35 units/frame translation, 15°/unit mouse, so 1.5°/frame yaw). These poses become Plücker conditioning.
  - Output: 704×1280. First segment 57 frames, then +40 per iteration. Vendor export rate 17 fps (`utils/visualize.py:167`).
- **Hardware**: runs on aarch64 GH200 in a new venv. It is a `--system-site-packages` overlay on the arrwm python, which supplies torch 2.10.0+cu128 and flash-attn 2.8.3 and is not modified. The overlay adds diffusers 0.37.1, transformers 4.57.3, huggingface_hub 0.36.0, easydict and trimesh.
  - diffusers 0.36.0 crashes on import against arrwm's torchao, so the overlay uses 0.37.1 (≥0.36 as required).
  - Inference runs in bf16 with FlashAttention-2.

## 3. Command mapping (identical logic to MG2)

| Cmd | keyboard | mouse yaw | vendor keys |
|---|---|---|---|
| F | W=1 | 0 | w,u |
| B | S=1 | 0 | s,u |
| R | none | +0.1 | q,l |
| L | none | −0.1 | q,j |
| FR | W=1 | +0.1 | w,l |
| FL | W=1 | −0.1 | w,j |
| BR | S=1 | +0.1 | s,l |
| BL | S=1 | −0.1 | s,j |
| NOOP | none | 0 | q,u |

- Turns use mouse yaw, because A/D are strafes, as in MG2.
- Every sidecar JSON records the exact keyboard and mouse row and asserts both are constant over all frames. For BL: kb `[0,1,0,0,0,0]`, mouse `[0,−0.1001]` (bf16 cast), constant = True.
- Like MG2's NOOP, the backward and NOOP inputs are representable but not part of the release's benchmark: `Bench_actions_universal` comments out `back*`.

## 4. Settings and deviations (all fixed across scenes and commands)

- **Checkpoint and sampler**: `base_distilled_model`, 3 steps (release default), shift 5.0, no CFG. The negative prompt is therefore inert, so its "static / still image / walking backwards" terms play no role.
- **Seed**: 42 (vendor default), re-seeded for every rollout. All commands from a context share the same noise.
- **Length**: 3 iterations = 57 + 2×40 = **137 frames @ 17 fps = 8.06 s**, including context frame 0. This covers the 6 s horizon (end frame `1+round(6·17)=103`) and matches MG2's 8.04 s.
- **Conditioning frame**: seed65 frame 0, centre-cropped to 704:1280 with the same `resizecrop` as MG2, then resized by the vendor (bicubic) to 704×1280. The vendor alone would squash 832×480 by about 5%.
- **Prompt (MG3 requires one; MG2 had none)**: one fixed caption for every context, directional and NOOP: *"a first-person view from a small delivery robot on a sidewalk in a residential street, houses and parked cars, daytime, clear weather."* This is the WorldPlay/WorldCam caption with the motion word "driving" removed, so it does not contradict the no-op.
- **Deviations from the README quick-start** (both favour the baseline's fidelity; neither touches dynamics):
  - bf16 DiT instead of `--use_int8`;
  - full Wan2.2 VAE decoder instead of the pruned MG-LightVAE;
  - FA2 instead of FA3, which is not installed (numerically equivalent attention).
- **Output writer**: frames are taken raw from the vendor's final concatenated video. The vendor `process_video` (which draws keyboard/mouse overlays) is intercepted. No other vendor code is changed.

## 5. Smoke test (job 7686223, 1 GPU, r00 × F,B,R,L,BL,NOOP)

- **Speed**: about 25 s per rollout and 106 s model load on a GH200.
- **Format**: 137 frames, 1280×704, 17 fps, h264, about 1 MB per file.
- **Strips** of frames 0/17/34/68/102/136, inspected visually:
  - **F**: slow forward approach; the stairs and building grow.
  - **B**: the scene recedes and more of the left buildings come into view.
  - **R**: the content pans left, i.e. a right turn of about 150° by 6 s.
  - **L**: the content pans right, i.e. a left turn.
  - **BL**: a left turn with recession; the rotation dominates.
  - **NOOP**: essentially static after a small initial settle.
- Strip PNGs: `/tmp/claude-1000/-home-ashish/6f43679e-6c3c-4f51-9d63-cbfcc43eb63e/scratchpad/mg3/smoke/strip_r00_*.png`. Smoke mp4s are on Isambard in `.../matrixgame3/smoke/`.
- **Domain mismatch (cUmd's Unreal point), visible already**:
  - Under sustained turns, MG3 replaces the FrodoBots scene with clean, synthetic-looking Unreal/AAA-style streets: new buildings, lane-marked roads, a rail line.
  - This happens by about 4–6 s (L, R, BL). F/B/NOOP stay closer to the context.
  - Expect heavy relocation and conjuration flags. Report this as the release's training-domain prior (Unreal + AAA games + some real video, per its report §4), not as a pipeline bug.
- **Yaw rate**: the released 0.1 mouse value gives 1.5°/frame, which is very fast relative to our commands. As with every baseline, units are not comparable across models.

## 6. Full panel A run

- **Job**: `7686308` (`mg3-panelA`), 1 node, 4 GPUs, 8 contexts per GPU.
  - Each GPU first runs its 8×8 directional rollouts, then its 8 NOOPs in a second process.
  - The job self-terminates when done; time limit 8 h.
  - Started about 17:25 UTC. At the 3.5-minute mark, 8 files were written, the first two per GPU, all valid.
- **ETA**: about 35 min total, so done around **18:05 UTC (19:05 BST)**. Expected: 256 directional + 32 NOOP.
- **Paths**
  - Directional: `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/matrixgame3/out/A_matrixgame3/matrixgame3_rNN_{F,FR,R,BR,B,BL,L,FL}.mp4` (+ `.json`).
  - NOOP: `/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/matrixgame3/out/A_matrixgame3_noop/matrixgame3_rNN_NOOP.mp4`.
  - Logs: `.../matrixgame3/logs/mg3-panelA_7686308.out`, `panelA_7686308_g{0..3}.log`. The final line prints the directional and NOOP counts.
- **Code on Isambard**: `.../matrixgame3/code/{matrixgame3_runner.py, mg3_smoke.sbatch, mg3_panelA.sbatch, Matrix-Game-3/}`. Local copy of the runner: `code_release/baselines/matrixgame3_runner.py`.
- **Why `/projects` and not `/scratch`**: the user's scratch project quota (pid 822802) is **full: 5.002T used of a 5T limit**. My first download there failed with EDQUOT. I removed my partial files (about 273 MB), but usage stays at 5.002T. **This may affect h9l/h9n writes; the user should check.**
- **Pull locally (about 300 MB)**:
  ```
  rsync -a as1748.u6ye@u6ye.aip2.isambard:/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/matrixgame3/out/A_matrixgame3/ ~/ARRWM/grids/baselines/A_matrixgame3/
  rsync -a as1748.u6ye@u6ye.aip2.isambard:/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal/matrixgame3/out/A_matrixgame3_noop/ ~/ARRWM/grids/baselines/A_matrixgame3_noop/
  ```

## 7. Scoring plan (new output files only; not run)

This plan comes from a code read of the release scripts. Line numbers are as reported by that read; verify them before running.

**Rules for every instrument**
- Use the `code_release/evaluation/quality/*` copies: they take input and output paths from env vars.
- No script hard-codes fps or resolution. The 6 s horizon is `ctx+round(6·fps)`, so frame 103 for MG3.
- matrixgame3 must be added with ctx = 1 everywhere a context dict exists.

**Edits** (one line each):
- `quality/fleet_common.py` `EXT_CTX`: add `"matrixgame3": 1`.
- `quality/fleet_static_inl.py` `CTX`: same entry.
- `quality/vlm_external.py`: add `matrixgame3` to `MODELS` and `CTX_FRAMES`.
- `evaluation/headtohead_extract.py` `vid_path()`: add a branch returning `grids/baselines/A_matrixgame3/matrixgame3_rNN_D.mp4`.

**Do not**
- Do not append to `grids/eval/results_external_vlm.csv`: it is also the fleet index.
- Do not add matrixgame3 to `EXT` in `build_final_flags.py` or `fleet_hf.py`: this would shift other models' HF reference.
- Do not run `build_final_flags.py`: it overwrites `final_flags_v2.csv` and `final_v2_numbers.json`.

**Common setup**
```
PY=~/ARRWM/grids/eval/venv_qwen3/bin/python; O=~/ARRWM/grids/eval/out_mg3; CR=~/ARRWM/code_release; Q=$CR/evaluation/quality; mkdir -p $O
export AF_FLEET_DIR=~/ARRWM/grids AF_FLEET_INDEX=$O/index_mg3.csv
$PY -c "import pandas as pd;pd.DataFrame([(f'r{w:02d}_{d}','matrixgame3') for w in range(32) for d in 'F FR R BR B BL L FL'.split()],columns=['scene','model']).to_csv('$O/index_mg3.csv',index=False)"
```

**Instruments and commands**

1. **CoTracker-PCA readout + SIFT head-to-head** (GPU; run from `$CR`)
   ```
   cd $CR && AF_ROOT=$CR HH_MODELS=matrixgame3 HH_OUT=$O/headtohead_matrixgame3.csv $PY evaluation/headtohead_extract.py
   ```
   - Output columns: `recession`, `rot`, `tx`, `g0..g7`.
   - Paper direction test: cos between (g0,g1) and the command. Submitted rule: cos<0; v2 rule: cos<cos60°.
   - SIFT `obey`: sign(−recession) and sign(−tx) must match each commanded axis.
2. **ORB static** (CPU)
   ```
   AF_STATIC_MODELS=matrixgame3 AF_STATIC_OUT=$O/static_inl_mg3.csv $PY $Q/fleet_static_inl.py
   ```
   Static if inliers > 500 (v2) or > 600 (submitted).
3. **Geometry, Qwen3-VL** (GPU)
   ```
   AF_VLM_MODELS=matrixgame3 AF_VLM_OUT=$O/vlm_mg3.csv AF_TILES_DIR=~/ARRWM/grids/eval/tiles:~/ARRWM/grids/eval/tiles_new $PY $Q/vlm_external.py <256 scene names rNN_D>
   ```
   Flag: `p_uncanny > 0.5`.
4. **Style, DINOv2**
   ```
   AF_STYLE_OUT=$O/style_mg3.csv $PY $Q/fleet_style_6s.py
   ```
   Flag: `dino_drift > 0.72`.
5. **Relocation, ORB+RANSAC** (sibling-relative)
   - Copy `grids/eval/nocritic_reloc_v2.py`. Point it at `A_matrixgame3` with ctx 1, and score against the frozen `out/reloc_reference_pack_3000.npz` (all members, `c_onerep` as for externals).
   - Write `$O/reloc_mg3.csv`. Flag when < 50.
   - Optional: a variant excluding MG2 as a peer.
6. **Conjuration, RT-DETR**
   ```
   AF_POPIN_MODELS=matrixgame3 AF_POPIN_OUT=$O/popin_mg3 $PY $Q/popin_fleet_all.py --span 6 --backend rtdetr
   ```
   Column: `flag`.
7. **HF degradation** (sibling-relative)
   - `$Q/fleet_hf.py` writes the new file `$Q/out/fleet_hf.csv`. Use only `d_blur`.
   - B_v2 = median(the 6 frozen externals' d_blur + pca8) − d. Flag if > 150.
8. **Legitimacy**
   - A new small script mirroring the No-Critic block of `grids/eval/build_final_flags.py`, writing `$O/final_flags_mg3.csv`:
     - feature-valid = all scenes except r11 and r21 (240 rollouts);
     - control fail = cos<cos60° OR ORB>500;
     - legit = all six flags clear;
     - relocation and HF rates over active rollouts only.
9. **No-op**
   - Stage `$O/noop/matrixgame3_rNN.mp4` as symlinks, because the scripts split on `_r`. Add `real_` and `pca8_` peers from `~/stationary_evaluation`.
   - Run `grids/eval/stationary_cotracker_pca.py` (no-op magnitude ≥ 0.10), then `$Q/stationary_cotracker.py` and `stationary_signs.py`.
   - Their `DIR`/`OUT`/`CTX` constants are hard-coded and must be edited into copies with ctx = 1. Default ctx is 12, which would silently skip 11 frames.
   - Score relocation and HF against frozen peers only.

**Comparability caveats**
- PCA magnitudes at 1280×704 / 17 fps are not comparable to other models; compare signs and angles only, as the paper already states.
- SIFT sums run over the full 8 s clip, including frame 0, exactly as for MG2.

## 8. Risks to state in the rebuttal

- **Domain**: the release targets Unreal/AAA game scenes plus some real video. On FrodoBots contexts it drifts into synthetic-looking scenes under sustained turns, so quality and legitimacy will likely be poor, much as for MG2 (2.5% legit).
- **Configuration choices**: bf16 and the full VAE rather than int8 and LightVAE; one fixed generic prompt; 3 iterations (8 s).
- **Untested commands**: backward and NOOP are outside MG3's own benchmark action set.
- **Yaw magnitude**: 0.1 is the released default but very fast, about 25°/s.

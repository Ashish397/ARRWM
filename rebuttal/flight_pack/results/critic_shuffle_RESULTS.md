# Critic action/latent-shuffle diagnostic (reviewer GnTf)

Question: the latent egomotion critic `D(pred_x0, tau, a)` gets the commanded action `a`. Does it
copy `a`, or does it read motion from the latent?

Run: Isambard job 7686519 (`rb-critic-shuffle`, 1 GPU, 2 min 32 s, inference only), 2026-10-24.
Files: `critic_shuffle.py`, `critic_shuffle.sbatch`, `out/results.json` (all numbers),
`out/rb-critic-shuffle_7686519.out` (log). Remote copy: `/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_critic_shuffle/`.

## Method

- **Model.** Default = `v14e_pca8_raw`, `causal_lora_step0005000.pt`, `action_critic` state dict
  (59,275,945 params), loaded `strict=True` into `ActionCritic(action_dim=8, z_out_dim=8,
  base_channels=128, num_res_blocks=4, chunk_frames=3)`. These settings come from
  `configs/causal_lora_diffusion_teacher_v14e.yaml`.
- **Data (held out).** The 4 `eval_ride_zarrs` of the v14e config (20240216101235, 20240314084739,
  20240319133048, 20240314090046 in `frodobots_encoded_weunz`). The trainer removes these rides
  from the train split. Windows are 24 latents, starting at 0, 21, 42, …, so the 21 target latents
  never overlap. After motion capping each ride has ~1490 latents, which gives
  **N = 282 windows = 1974 chunks**. That is fewer than the planned 512, because only these 4 rides
  are guaranteed held out.
- **Inputs, built as in training.** `x` = `load_latent_chunk(start, start+24)[3:]` (the 21 target
  latents). `y` = `_chunk_actions(z_actions[3:], 3)`, where `z_actions =
  encode_z_actions_window(...)` with `ARRWM_ACTION_ENCODER=pca_raw`, i.e.
  `tanh(PCA_top8(motion)/[93.7,57.7,22.5,21.2,18.1,14.5,12.6,10.8])`. Dim 0 = throttle, dim 1 = yaw.
  The critic runs under bf16 autocast, as in training.
- **tau.** Trainer scheduler: FlowMatch, shift 5, 1000 steps, `t = 1000*sigma`. Training draws the
  index uniformly. I evaluated t = 5.0, 357.1, 625.0, 833.3, 937.5 and 1000.0. These are the 0.1%,
  10%, 25%, 50%, 75% and 100% points of the training tau distribution.
- **Input is clean `x`.** I fed the critic the clean real latent with only the tau embedding
  changed; no noise was added. In training the critic sees `pred_x0` (the generator's clean
  estimate), which is close to `x` at low tau and blurrier at high tau. I did not regenerate
  `pred_x0` with the generator, so the high-tau rows are off-distribution for the latent input.
- **Exact factorisation.** In `ActionCritic`, tau and `a` only enter after the attention pool. So the
  trunk features `f(x)` are computed once and the head is evaluated for every
  (latent, tau, command) combination. Head-only output vs full forward: max |diff| = 0.0.
- **Shuffles.** `perm` is a window-level derangement, seed 0; 28.4% of pairs fall in the same ride.
  Conditions:
  - `matched` = D(x_i, y_i)
  - `yshuf` = D(x_i, y_perm(i))
  - `xshuf` = D(x_perm(i), y_i)
  - `zero` = D(x_i, 0)
- **Metrics.**
  - Per dim over chunks: `r` = Pearson and `R2 = 1 - SSE/SST(target)`. "2d" = mean over dims 0–1;
    "8d" = mean over dims 0–7.
  - `sens_ratio` = mean|D(x,y)−D(x,y_perm)| / mean|D(x,y)−D(x_perm,y)|.
  - **Crossed-grid variance decomposition:** on M = 1024 random chunks, G[i,j] = D(x_i, y_j) for
    every latent i and command j. Two-way decomposition G = mu + a_i (latent main effect) + b_j
    (command main effect) + interaction; `frac_*` = share of Var(G) per dim.
  - `cmd_gain` = OLS slope of b_j on y_j (pure copying gives 1). `lat_gain` = OLS slope of a_i on the
    latent's own y_i.
- **Teacher check (assumption: teacher readout of a real latent ≈ its y).** On 32 evenly spaced
  windows I ran the trainer's own `_compute_action_teacher_targets` (Wan VAE decode → CoTracker3 →
  PCA_raw) on clean `x`. Decoded pixels were used for metrics only and never saved or shown.

## Results

Baseline (no critic): r(y, y_perm) = 0.115 throttle, −0.002 yaw, 0.014 8d. The non-zero throttle
value comes from ride-level throttle means shared by same-ride pairs.

**Pearson r** (thr / yaw / 8d mean):

| t (train CDF) | matched vs y | yshuf vs TRUE y | yshuf vs FED y_perm | xshuf vs FED y | xshuf vs TRUE motion of x_perm | zero cmd vs y |
|---|---|---|---|---|---|---|
| 5.0 (0.1%) | .893 / .277 / .695 | .786 / .299 / .464 | .356 / .021 / .312 | .347 / −.005 / .316 | .792 / .300 / .462 | .811 / .296 / .508 |
| 357 (10%) | .891 / .214 / .684 | .787 / .294 / .464 | .351 / −.026 / .302 | .341 / −.052 / .308 | .794 / .295 / .462 | .812 / .292 / .506 |
| 625 (25%) | .882 / .023 / .646 | .794 / .286 / .459 | .317 / −.172 / .262 | .306 / −.194 / .268 | .801 / .286 / .457 | .813 / .292 / .499 |
| 833 (50%) | .872 / −.205 / .596 | .799 / .274 / .448 | .281 / −.346 / .213 | .267 / −.364 / .220 | .806 / .274 / .445 | .812 / .302 / .487 |
| 937 (75%) | .866 / −.262 / .587 | .801 / .280 / .448 | .264 / −.389 / .205 | .248 / −.404 / .211 | .809 / .281 / .445 | .813 / .320 / .489 |
| 1000 (100%) | .871 / .187 / .664 | .797 / .338 / .460 | .279 / −.066 / .270 | .265 / −.087 / .272 | .803 / .335 / .456 | .812 / .340 / .502 |

**Sensitivity and crossed-grid variance shares** (2d = throttle+yaw mean):

| t | sens_ratio 2d | sens_ratio 8d | frac_latent thr / yaw / 8d | frac_command thr / yaw / 8d | frac_interaction 8d | cmd_gain thr / yaw | lat_gain thr / yaw |
|---|---|---|---|---|---|---|---|
| 5.0 | 0.220 | 0.385 | .909 / .978 / .840 | .061 / .012 / .108 | .052 | 0.13 / 0.02 | 0.43 / 0.21 |
| 357 | 0.220 | 0.380 | .912 / .977 / .843 | .059 / .011 / .106 | .050 | 0.13 / −0.02 | 0.45 / 0.22 |
| 625 | 0.266 | 0.376 | .930 / .934 / .850 | .044 / .041 / .099 | .051 | 0.11 / −0.16 | 0.45 / 0.25 |
| 833 | 0.384 | 0.393 | .947 / .819 / .848 | .030 / .137 / .099 | .054 | 0.08 / −0.37 | 0.43 / 0.26 |
| 937 | 0.415 | 0.400 | .955 / .765 / .840 | .023 / .178 / .103 | .057 | 0.07 / −0.33 | 0.39 / 0.21 |
| 1000 | 0.259 | 0.389 | .946 / .928 / .842 | .028 / .038 / .095 | .062 | 0.06 / −0.03 | 0.30 / 0.13 |

**Teacher check (32 windows, clean real latents):**

| metric | dim 0 thr | dim 1 yaw | dims 2–7 | 8d mean |
|---|---|---|---|---|
| r(teacher(x), y) | 0.81 | 0.16 | .68 .45 .37 .49 .64 .61 | 0.53 |
| R2(teacher(x), y) | 0.63 | −0.73 | .35 −.06 −.34 .08 .22 .31 | — |
| r(D(x, t=5, y), teacher(x)) | 0.89 | 0.90 | .80 .74 .52 .78 .72 .75 | 0.76 |

## Interpretation

**The critic reads the latent; it does not copy the command.**

- **Command shuffle:** with the command swapped for another window's (`yshuf`), the prediction
  still tracks the latent's own motion. Throttle r is 0.79–0.80 vs 0.87–0.89 matched. Correlation
  with the fed command is only 0.26–0.36 for throttle, against a 0.115 shared-ride baseline, and
  ≤ 0.02 for yaw.
- **Latent shuffle:** swapping the latent (`xshuf`) moves the prediction to the new latent's motion
  (r 0.79–0.81 throttle) and away from the fed command.
- **Zero command:** throttle r stays at 0.81.
- **Variance shares:** on the crossed grid, the latent accounts for 84–85% of prediction variance at
  every tau (throttle 91–96%) and the command for 9.5–11% (throttle 2–6%). The response to the
  command (cmd_gain) is 0.06–0.13 for throttle, against 1.0 for pure copying.
- **Sensitivity:** a command swap changes the output 2.4–4.5× less than a latent swap
  (sens_ratio 0.22–0.42).
- **Yaw at mid/high tau:** the command effect on yaw is *negative* (cmd_gain −0.16 to −0.37 at
  t = 625–937). So where the command matters most, the critic pushes away from the commanded yaw,
  the opposite of copying. That effect is why `matched` yaw r falls below `zero` there.

**Caveats.**

1. Yaw readout is weak against the stored y (r ≈ 0.28). The teacher pipeline itself gives only
   r = 0.16 for yaw on real latents, while the critic matches the teacher on yaw at r = 0.90. So the
   critic faithfully emulates its decode→CoTracker teacher; the yaw gap is between that teacher and
   the motion.npy codes, not command copying. A possible cause is a chunk-alignment or resolution
   difference; I did not test it.
2. Inputs are clean real latents, not the generator's `pred_x0`, so the high-tau rows test the
   tau-conditioned head on an off-distribution input.
3. N = 282 windows from 4 rides; single permutation seed.

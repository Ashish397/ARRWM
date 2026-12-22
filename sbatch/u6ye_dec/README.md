# December ICLR panel arms (u6ye) — prepared, not submitted

Everything here writes only under `/projects/u6ye/as1748.u6ye/iclr_dec/`. The
pinned runtime tree (`/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM`), the
reference fleet and the frozen reference rows are read, never modified
(`PYTHONDONTWRITEBYTECODE=1` is set so not even `.pyc` files are written there).
No existing repository file was edited; new code is in `grids/eval/dec/` and
`sbatch/u6ye_dec/`.

| File | Purpose |
|---|---|
| `dec_env.sh` | All paths in one place (scratch env, torch hub, checkpoints, panel assets). |
| `dec_smoke.sbatch` | Smoke test, PASS/FAIL line per check. |
| `arm_a_teacher4.sbatch` | Arm A, model ID `teacher_4step`. |
| `arm_b_teacher20.sbatch` | Arm B, model ID `teacher_20step`. |
| `dec_score.sbatch` + `dec_score_run.sh` | Scoring up to the human-review tables, plus an automatic-axis preview. |
| `dec_finalize.sbatch` | After human review: finalise, normalise, aggregate. |
| `grids/eval/dec/teacher_panel32_runner.py` | Arm B sampler wrapper and panel driver. |
| `grids/eval/dec/prepare_candidates_eval.py` | Resolver for arbitrary candidate IDs (generalised `prepare_ode_step500_eval.py`). |
| `grids/eval/dec/score_tools.py` | Merge/validation steps of the scoring DAG, parametrised by candidate list. |
| `grids/eval/dec/compare_videos.py` | Pixel/PSNR and sidecar comparison of a regenerated video. |

## Arm A — "undistilled 4-step" (`teacher_4step`)

`action_ode_step0000000.pt` of `run_rollkl10k1a_strict1` through the unchanged
`ode_panel32_runner.py`, invoked exactly like the published step-500 worker
(same environment variables, rungs `[1000, 625, 357.142857, 208.333333]`,
x0-restart sampler, three-real-chunk clean fill, Infinity-RoPE, seed rule,
decode and packaging). Only `--checkpoint`, `--model-id`, `--objective` and
`--output` differ, so the sidecars carry the same `runner_sha256` and
`config_sha256` as the KL/MSE rows. The smoke test checks that the step-0
generator equals the merged teacher.

## Arm B — "teacher, 20 steps" (`teacher_20step`)

**Chosen.** The teacher weights are rolled out by the *same* function that
rolled out the four-step students — `ODEChainPipeline.generate_ar`, unmodified,
under `infinity_rope_active(True, ...)` with the same arguments the runner
passes (six cache chunks + query = 21-frame attention span, clean fill of the
three real chunks, append commit at t = 0). Only the per-chunk sampler is
replaced: each chunk is integrated with the teacher's own deterministic Euler
sampler, `FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)`,
`set_timesteps(20)`, `scheduler.step` on the raw flow prediction with the latent
kept in fp32 — the exact lines of `stream_causal_chain`, i.e. what
`gen_lmdb_14e.py` used to record the distillation data. The 20 timesteps contain
the four student rungs at indices 0, 15, 18 and 19.

**Why.** The question the arm answers is "what does the many-step teacher do
under the conditions the students were evaluated in". Holding the context
window, positional scheme, cache commit, panel I/O and seeds fixed leaves the
sampler (20 Euler steps instead of 4 x0-restart rungs) as the only difference
from Arm A, and the weights as the only difference between Arm A and the KL/MSE
rows.

**How, without editing pinned files.** `TeacherEulerSampler` temporarily wraps
`pipeline.wrapper.forward`. For a denoise call at schedule index k it feeds its
own fp32 state, runs the real forward, applies `scheduler.step`, and returns the
new state in the x0 slot; after the last index that is the Euler endpoint, which
`generate_ar` then emits and commits. The commit forward is passed through with
the latent cast to the autocast dtype, as `stream_causal_chain` does. A CPU unit
test against a mock of `generate_ar`'s call pattern gives bit-identical output
to `stream_causal_chain`'s loop.

**Weights.** No student checkpoint is overlaid; the model is the LoRA-merged
teacher that `ODERegression` builds from `causal_lora_step0005000.pt`.

**Noise.** `generate_ar` draws one initial noise tensor plus one re-noise tensor
per remaining rung from the global generator. The wrapper restores the generator
at each commit to the position a four-rung chunk would have left it in, so every
chunk of Arm B starts from the same initial noise as the corresponding chunk of
Arm A and the published KL/MSE rows. The smoke test verifies this on the GPU
generator. `--no-match-student-noise` switches it off.

**Logged per chunk** (`<fleet>/chunk_stats/<video>.json` and the lane log):
latent mean, std, abs-max, seconds, initial-noise fingerprint, and the largest
disagreement between the Euler state and the model's own x0 conversion.

**Alternative, not used.** Call `stream_causal_chain` directly for 40 chunks.
That is the literal recording code, but it uses absolute cached RoPE and a
27-frame buffer that never rolled while recording (9 seed + 18 generated
frames). Over 129 frames the buffer rolls with stale key rotations and unbounded
positions (the problem `utils/infinity_rope.py` documents), so the result would
differ from the student evaluation in positional scheme as well as in sampler,
and a weak teacher row could not be attributed to step count. It would also need
the full `CausalLoRADiffusionTrainer` build, whose config points at deleted
`/projects/u6ex` paths.

**Caveat to keep in the paper text.** The teacher was recorded with absolute
positions over at most 27 frames and has never been run with a sliding window
under Infinity-RoPE. Generated chunks 1-4 fit in the 21-frame buffer with the
nine seed frames and involve no roll (Infinity-RoPE is then identical to
direct-insert positions); from chunk 5 the window slides. If Arm B degrades
after chunk 4, inspect the per-chunk statistics before attributing it to the
teacher itself; Arm A shares the mechanism, so the A-vs-B contrast stays clean.

## Scoring

`dec_score_run.sh` runs the published commands of
`ode_step500_eval_{setup,metric_array,phase1,direct_relocation_array,pre_adjudication}.sbatch`
for the candidate list in one allocation: same scorers from the pinned tree,
family seat `ours` = `ours_no_gan`, frozen CPU rows from
`panel32_v3_stage/eval_final`, final vector control rule, DINOv2 style, Qwen3-VL
geometry, HF panel, direct and temporal relocation, RT-DETR and full-window
conjuration proposals. Candidates are registered as family `ours` with 33
context frames, like the step-500 rows.

Raw evidence kept in `$SCORE_OUT`: `control_windows.csv` (g0, g1, magnitude,
cosine, sampled frame indices), `control_window_scored.csv`, `style_windows.csv`
(drift values), `geometry_windows.csv` and `geometry/*.json` (probabilities),
`cpu_windows.csv` / `cpu_endpoints_scored.csv` (blur), `relocation_pair_evidence.csv`
(inliers against every peer), `relocation_panel_rows.csv`, `long_relocation/`,
`conjuration_v2_audit/{records,evidence}`, `conjuration_v2_full_window/`.
`provisional_auto_axes.csv` lists control, style, geometry, HF and direct
relocation per video and window with the evidence values; conjuration and
temporal relocation need the human review, exactly as for the published rows.

## What was checked without a GPU (2026-12-03)

* `teacher_panel32_runner.py`: CPU unit test against a mock of `generate_ar`'s
  call pattern — bit-identical to `stream_causal_chain`'s sampler loop, noise
  matching reproduces the four-rung draw pattern, out-of-order calls rejected.
* `prepare_candidates_eval.py` given the published KL/MSE fleets reproduces the
  published step-500 resolver exactly and all 576 published sidecars pass.
* The merge tools replayed on the published step-500 shard outputs reproduce the
  published `video_manifest`, `cpu_*`, `style_windows`, `control_windows`,
  `geometry_windows` and `control_window_scored` tables exactly; the provisional
  table equals the published observations for control, style, geometry, HF and
  relocation (0 disagreements in 12,096 rows).
* CPU scorers re-run on 18 published videos with the scratch env reproduce the
  published blur/ORB rows, HF panel rows, direct-relocation rows and one
  temporal-relocation scene exactly.
* Setup stage run end to end in subset mode (with and without missing videos).
* Not exercised: anything needing a GPU (see the hand-back report).

Login-node preflight before scoring a finished arm (CPU only, ~1 min per 18
videos; do not run the producers themselves on a login node — the per-user
500-process cgroup there breaks parallel OpenCV decoding):

    CANDIDATES=teacher_4step SCORE_OUT=$DEC_ROOT/scoring/preflight_a \
      SCORE_STOP_AFTER=SETUP bash dec_score_run.sh

## Operating notes

* Scoring producers cache per video; a failed shard is retried in place up to
  three times before the stage fails, and a resubmission resumes from markers.

* Resuming: resubmit the same command. Videos are kept only when the sidecar
  fingerprint and file hash match; scoring stages are marker-guarded.
* The smoke test writes its Arm A / Arm B videos into the final fleet
  directories. If a setting is changed after the smoke test, move those videos
  away first; otherwise the runners stop with "stale conflicting output".
* An interrupted write (video without sidecar) is moved to `<fleet>/_orphans/`,
  never trusted and never deleted.
* The conda env and the CoTracker/DINO hub cache live on scratch
  (`/scratch/u6ye/as1748.u6ye`). If scratch is purged, change `PY`,
  `DEC_TORCH_HOME` in `dec_env.sh` only.

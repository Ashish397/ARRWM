# DMD from the MSE ODE checkpoint (prepared 2026-12-03, nothing submitted)

Question: does the ODE-stage KL-vs-MSE advantage survive DMD? This repeats the final
model's DMD recipe (arm `no_gan`; August jobs 6181509 stationary, 6185458 rolling,
wandb xi4hg0sg / hx839t1r) changing only the starting ODE checkpoint to the MSE one
(`logs/ode14e_pilot/run3_flip2_roll10k/action_ode_step0000400.pt`,
md5 dfec034cf5e7f3ae83d6c9cf64ef840e).

## Files
Launchers, in `/scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/`:
- `carncommit_long.sbatch`, `run_phase3_stationary_definitive_8node.sbatch`,
  `run_phase3_rolling_definitive_4node.sbatch`: the September launchers with paths
  moved to u6ye (two sed rules), `SRC` pointing at the copy here, and (stationary only)
  the `PHASE3_EXTRA_OVERRIDES` hook the rolling launcher already had.
- `dmd_mse_env.sh`: names, paths, input check, environment clean-up, GPU drain.
- `dmd_mse_stationary_dec03.sbatch`: 8 nodes, 3 h. Gate, then the MSE run to step 200.
- `dmd_mse_rolling_dec03.sbatch`: 4 nodes, 9 h. Resumes step 200, stops itself at step 1000.
- `dmd_mse_smoke_dec03.sbatch`: 1 node, 30 min limit.

Here (`/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/`):
- `gate_check.py`, `extract_wandb_history.py`, `print_effective_args.sh`
- `expected/last_wins_{stationary,rolling}.txt`: the launchers' last-wins blocks, checked
  against the August arguments on 2026-12-03; each job refuses to start if its own differs.
- `reference/august_stationary_no_gan_klinit_history.tsv`: August per-step statistics.
- `slurm/` job output, `logs/` per-phase logs and history tables, `state/` markers.

One existing file was changed: `ARRWM/configs/default_config.yaml` line 18,
`wan_model_path` -> `/scratch/u6ye/as1748.u6ye/frodobots` (backup beside it:
`default_config.yaml.bak_20261203T030306Z_pre_dec03_wanpath`). It is read at import by
`utils/wan_wrapper.py`, so it cannot be a command-line override; it is not part of the
trainer's resolved config.

## Commands
```
D=/scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec
# smoke, 1 node, about 10 min each
sbatch $D/dmd_mse_smoke_dec03.sbatch
sbatch --export=ALL,SMOKE_PHASE=rolling $D/dmd_mse_smoke_dec03.sbatch
# the run
S=$(sbatch --parsable $D/dmd_mse_stationary_dec03.sbatch)
sbatch --dependency=afterok:$S --kill-on-invalid-dep=yes --export=ALL,DMD_STATIONARY_JOB=$S $D/dmd_mse_rolling_dec03.sbatch
```
Login-node checks (no job): `print_effective_args.sh stationary|gate|rolling`, or
`SLURM_JOB_ID=argcheck SLURM_NNODES=8 DMD_ARGCHECK_ONLY=1 bash $D/dmd_mse_stationary_dec03.sbatch`.

## What the stationary job does
1. Guards, input check, argument check against `expected/`.
2. Gate: same recipe from the KL checkpoint, `max_steps=22`, no checkpoint, own run name
   (`..._no_gan_klgate_dec03`). `gate_check.py` compares rank-0 dmd_err / gt_dist at steps
   6/11/16/21 with August (0.2330/0.1267/0.1331/0.0894 and 0.3560/0.4195/0.3350/0.3066),
   5% relative on every value, and writes `state/GATE_PASS` or `state/GATE_FAIL`.
   Fail or unreadable log: the job exits, no training.
3. GPU drain, then the MSE run (`..._no_gan_mseinit_gbs32_dec03`), checkpoints at 100 and 200.
4. `state/STATIONARY_DONE` and exit 0 only if `phase1_step0000200.pt` is complete.

Restarts: the launcher retries a failed start up to 3 times in place (first 25 minutes only)
and then requeues up to 4 times; a requeue skips the gate if `GATE_PASS` matches the code.
If a step-100 checkpoint of the same job already exists the job refuses to start over.

## What the rolling job does
Links the stationary step-200 checkpoint into its run directory
(`..._no_gan_mseinit_gbs16_dec03_j<job>`), auto-resumes, `max_steps=5000` as in August.
A watcher writes `state/DONE_STEP1000` once `phase1_step0001000.pt` has had a stable size
for 3 minutes and opens as a complete file, then stops the training step; the job exits 0.
Checkpoints 200 (link), 400, 600, 800, 1000 stay. A mid-run restart is recorded in
`state/ROLLING_RESUMED_MIDRUN` (the August run had none before step 1000).

## Reading results
- Every 5 steps, in the job log: `grep '\[rank 0\] INFO \[ActionForcing\] step=' logs/<phase>_j<job>.log`
  (gen_loss, dmd_err, gt_dist, grad norms).
- Stat-anchor and rms values only go to wandb, which is offline here. They are dumped to
  `logs/<phase>_j<job>_history.tsv` when a job ends; mid-run:
  `$DMD_PY extract_wandb_history.py <ARRWM/wandb/wandb/offline-run-...>` (the folder is
  named in the log line "Run data is saved locally in").

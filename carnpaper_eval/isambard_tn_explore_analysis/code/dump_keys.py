import glob, importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("ewh", sys.argv[1]); ewh = importlib.util.module_from_spec(spec); spec.loader.exec_module(ewh)
K = ["gen/generator_dmd_loss", "gen/grad_norm", "gen/critic_loss", "gen/train/fn_pair_gap", "gen/train/fn_fwd_move", "gen/train/fn_pair_loss",
     "gen/train/fn_rev_loss", "gen/train/fn_cyc_loss", "gen/forward_noiser_grad_norm", "gen/reverse_noiser_grad_norm",
     "gen/train/carn_align_residual_mean", "gen/train/carn_align_scale_mean", "gen/train/carn_align_shift_px_mean", "gen/train/fn_tf_pairs"]
out = {}
for spec_ in sys.argv[3:]:
    name, wd = spec_.split("=", 1)
    f = sorted(glob.glob(os.path.join(wd, "run-*.wandb")))[-1]
    out[name] = [{k: r[k] for k in K + ["_step"] if k in r and isinstance(r[k], (int, float))} for r in ewh.rows(f) if "_step" in r]
json.dump(out, open(sys.argv[2], "w"))
print({k: len(v) for k, v in out.items()})

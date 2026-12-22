import sys, glob, os, importlib.util
ex = sys.argv[1]; spec = importlib.util.spec_from_file_location("ewh", ex); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
keys = ["gen/generator_dmd_loss", "gen/grad_norm", "gen/stat_anchor_total", "gen/train/gan_dmd_grad_ratio"]
for spec_ in sys.argv[2:]:
    name, wd = spec_.split("=", 1)
    f = sorted(glob.glob(os.path.join(wd, "run-*.wandb")))[-1]
    rows = {r["_step"]: r for r in m.rows(f) if "_step" in r}
    print(f"== {name}")
    for k in keys:
        vals = [(s, rows[s][k]) for s in sorted(rows) if 200 <= s <= 260 and k in rows[s]]
        print(f"  {k.split('/')[-1]:22s} " + " ".join(f"{s}:{v:.3g}" for s, v in vals))

#!/usr/bin/env python3
"""CARN-fix smoke verdict from an offline wandb run (Dec-06).

Passes (exit 0) only if CARN really trained in the GAN-off recipe:
  - at least one logged step with an fn_tf_loss key and fn_tf_skipped == 0
  - fn_tf_loss > 0 on those steps (the old no-projector path logged exactly 0.0 with fn_tf_skipped = 1)
Prints every CARN-related key it finds so the log records what was measured.

  python carn_smoke_check.py <offline-run-dir> <path/to/extract_wandb_history.py>
"""
import glob, importlib.util, os, sys

run_dir, extractor = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("ewh", extractor)
ewh = importlib.util.module_from_spec(spec); spec.loader.exec_module(ewh)
cands = sorted(glob.glob(os.path.join(run_dir, "run-*.wandb"))) if os.path.isdir(run_dir) else [run_dir]
if not cands:
    sys.exit("CARN-SMOKE: no run-*.wandb in %s" % run_dir)
pat = ("fn_tf", "fn_rev", "fn_cyc", "fn_pair", "fn_fwd", "internalize", "reverse_noiser")
good, seen = 0, 0
for row in ewh.rows(cands[-1]):
    keys = sorted(k for k in row if any(p in k for p in pat))
    if not keys:
        continue
    seen += 1
    print("CARN-SMOKE step=%s " % row.get("_step", "?") + " ".join("%s=%s" % (k, row[k]) for k in keys))
    loss = [row[k] for k in keys if k.endswith("fn_tf_loss")]
    skip = [row[k] for k in keys if k.endswith("fn_tf_skipped")]
    if loss and skip and all(s == 0 for s in skip) and all(isinstance(v, (int, float)) and v > 0 for v in loss):
        good += 1
print("CARN-SMOKE rows_with_carn_keys=%d rows_trained=%d" % (seen, good))
sys.exit(0 if good >= 1 else 1)

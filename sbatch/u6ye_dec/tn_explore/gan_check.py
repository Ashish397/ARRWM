#!/usr/bin/env python3
"""GAN-fix (Dec-07) verdict from an offline wandb run.

Checks, on the logged rows:
  D_TRAINS   : some row has r3gan_d_loss_gt > 0                      (the discriminator is updating)
  G_ACTIVE   : some row has surrogate_g_weight > 0 (the APPLIED weight; the logged loss value is ~0 by construction once
               the field is projected orthogonal to the centred latent) and pix_gen_query_tiles >= 1 and gan_field_project_kept_frac
               present and pix_fake_select_random_chunk == 1      (the fixed generator-side GAN term is live)
  CARN_INERT : no row has fn_tf_skipped == 0 with fn_tf_loss > 0     (CARN stays as in the paper model)
Exit 0 = all three hold; 1 = CARN trains (definitive failure) or, with --final, a check never passed; 2 = not yet.
Prints the per-row values it used so the log records what was measured.

  python gan_check.py <offline-run-dir> <path/to/extract_wandb_history.py> [--final] [--no-project]
"""
import glob, importlib.util, os, sys

run_dir, extractor = sys.argv[1], sys.argv[2]
final = "--final" in sys.argv
need_proj = "--no-project" not in sys.argv   # arms with gan_field_latent_project=none log no kept_frac key
allow_carn = "--allow-carn" in sys.argv      # GAN+CARN arms (Dec-07 CG4): CARN training is intended there
spec = importlib.util.spec_from_file_location("ewh", extractor)
ewh = importlib.util.module_from_spec(spec); spec.loader.exec_module(ewh)
cands = sorted(glob.glob(os.path.join(run_dir, "run-*.wandb"))) if os.path.isdir(run_dir) else [run_dir]
if not cands:
    print("GAN-CHECK no run-*.wandb in %s" % run_dir); sys.exit(2)


def get(row, suffix):
    for k, v in row.items():
        if k.endswith(suffix):
            return v
    return None


d_ok = g_ok = carn_trained = 0
starts = set()
show = ("surrogate_g_weight", "r3gan_d_loss_gt", "r3gan_d_real_gt", "r3gan_d_fake_detached_gt", "surrogate_g_weighted", "surrogate_g_field_rms",
        "pix_gen_query_tiles", "gan_field_project_kept_frac", "gan_field_cap_scale", "gan_field_rms_pre_cap",
        "pix_fake_select_random_chunk", "pix_fake_lat_start", "fn_tf_loss", "fn_tf_skipped", "surrogate_decoder_teacher_score")
for row in ewh.rows(cands[-1]):
    vals = {s: get(row, "train/" + s) for s in show}
    if all(v is None for v in vals.values()):
        continue
    print("GAN-CHECK step=%s " % row.get("_step", "?") + " ".join("%s=%s" % (s, ("%.4g" % v) if isinstance(v, float) else v)
                                                              for s, v in vals.items() if v is not None))
    dl = vals["r3gan_d_loss_gt"]
    if isinstance(dl, (int, float)) and dl > 0:
        d_ok += 1
    gw = vals["surrogate_g_weight"]
    if (isinstance(gw, (int, float)) and gw > 0 and (vals["pix_gen_query_tiles"] or 0) >= 1
            and (vals["gan_field_project_kept_frac"] is not None or not need_proj)
            and vals["pix_fake_select_random_chunk"] == 1):
        g_ok += 1
    if vals["pix_fake_lat_start"] is not None:
        starts.add(vals["pix_fake_lat_start"])
    fl, fs = vals["fn_tf_loss"], vals["fn_tf_skipped"]
    if fs is not None and fs == 0 and isinstance(fl, (int, float)) and fl > 0:
        carn_trained += 1
print("GAN-CHECK d_rows=%d g_rows=%d carn_trained_rows=%d fake_starts=%s" % (d_ok, g_ok, carn_trained, sorted(starts)))
if carn_trained and not allow_carn:
    print("GAN-CHECK FAIL: CARN is training"); sys.exit(1)
if d_ok >= 1 and g_ok >= 1:
    print("GAN-CHECK PASS"); sys.exit(0)
if final:
    print("GAN-CHECK FAIL: D_TRAINS=%s G_ACTIVE=%s" % (d_ok >= 1, g_ok >= 1)); sys.exit(1)
sys.exit(2)

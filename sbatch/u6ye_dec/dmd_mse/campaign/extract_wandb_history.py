#!/usr/bin/env python3
"""Dump per-step statistics from an OFFLINE wandb run folder to a TSV.

The trainer prints gen_loss / dmd_err / gt_dist to the job log every 5 steps,
but the stat-anchor and rms statistics only go to wandb. There are no wandb
credentials on u6ye, so runs are offline; this reads the local run-*.wandb
file directly (safe while the run is still writing).

  python extract_wandb_history.py <offline-run-dir or run-*.wandb> [--out file.tsv] [--keys k1,k2,...]
"""
import argparse, glob, json, os, sys

DEFAULT_KEYS = [
    "gen/generator_loss", "gen/generator_dmd_loss", "gen/dmd_err_gate_e", "gen/dmd_gt_dist",
    "gen/student_mae_vs_gt", "gen/real_score_mae_vs_gt", "gen/stat_anchor_total",
    "gen/student_pred_rms", "gen/student_pred_mean", "gen/pred_real_rms", "gen/pred_fake_rms",
    "gen/reverse_noiser_internalize_loss", "gen/train/gen_z_loss", "gen/dmdtrain_gradient_norm",
    "gen/streaming_max_rolls_this_step",
]


def rows(path):
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    while True:
        try:
            data = ds.scan_data()
        except Exception:          # truncated tail of a file still being written
            break
        if data is None:
            break
        rec = pb.Record()
        try:
            rec.ParseFromString(data)
        except Exception:
            continue
        if rec.WhichOneof("record_type") != "history":
            continue
        row = {}
        for item in rec.history.item:
            key = item.key or "/".join(item.nested_key)
            try:
                row[key] = json.loads(item.value_json)
            except ValueError:
                pass
        yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out")
    ap.add_argument("--keys", default=",".join(DEFAULT_KEYS))
    a = ap.parse_args()
    path = a.path
    if os.path.isdir(path):
        cands = sorted(glob.glob(os.path.join(path, "run-*.wandb")))
        if not cands:
            sys.exit("no run-*.wandb in %s" % path)
        path = cands[-1]
    keys = [k for k in a.keys.split(",") if k]
    lines = ["\t".join(["step"] + keys)]
    n = 0
    for row in rows(path):
        if not any(k in row for k in keys):
            continue
        vals = []
        for k in keys:
            v = row.get(k, "")
            vals.append(("%.6g" % v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))
        lines.append("\t".join([str(row.get("_step", ""))] + vals))
        n += 1
    text = "\n".join(lines) + "\n"
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
        sys.stdout.write("# %d history rows from %s -> %s\n" % (n, path, a.out))
    sys.stdout.write(text)


if __name__ == "__main__":
    main()

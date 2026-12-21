"""Reuse fully transferred ODE clips in the shared u6qf staging tree."""
import csv
import os
import shutil
from pathlib import Path

R = Path("/lus/lfs1aip2/scratch/u6qf/as1748.u6qf/ARRWM_straggler")
old = R / "iclrv3_localfleet"
new = R / "eval30s_check/ARR"
manifest = R / "ARRWM/grids/eval/out_iclr_final_v3_localremote_20260917/video_manifest.csv"
copied = skipped = 0
with manifest.open() as f:
    for row in csv.DictReader(f):
        if row["model"] not in ("ours_kl4rung", "ours_mse4rung"):
            continue
        dest = Path(row["path"])
        src = old / dest.relative_to(new)
        if not src.is_file() or src.stat().st_size != int(float(row["bytes"])):
            skipped += 1
            continue
        if dest.exists():
            skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + f".{os.getpid()}.stagecopy")
        shutil.copy2(src, tmp)
        if dest.exists():
            tmp.unlink()
            skipped += 1
            continue
        os.replace(tmp, dest)
        copied += 1
print(f"copied={copied} skipped={skipped}")

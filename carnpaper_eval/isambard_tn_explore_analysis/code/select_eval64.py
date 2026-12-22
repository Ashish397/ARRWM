#!/usr/bin/env python3
"""Dec-15 eval-64 candidate windows (user: 64 eval contexts; faces only excluded when clearly recognisable; <= 10%
stationary). One 60-s window per held-out ride (+ a second non-overlapping window from the longest rides up to 76 candidates) (configs/holdout_rides_run2.txt = rides no Dec-15 run trained on).
Rides already in the abl60 set keep their existing window. Others: seeded random chunk-aligned offset with
off >= 6 (decode context) and off + 9 + 240 <= usable latents (60 s of true actions + real future). Window is
'stationary' when < 10% of its 60 s has |throttle| > 0.15; while the stationary cap (6) is full, up to 20 seeded
redraws look for a moving window in the same ride. Output: candidates json (faces are checked after decoding).
    python select_eval64.py OUT.json
"""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from true_actions import ride_actions, ENC
from utils.zarr_dataset import _index_single_zarr

A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"
FB = "/projects/u6ye/fbots"
hold = [l.strip() for l in open("/scratch/u6ye/as1748.u6ye/ARRWM/configs/holdout_rides_run2.txt") if l.strip() and not l.startswith("#")]
old = {r["zarr"]: r for r in json.load(open(A + "/bundles/abl60_dec15_index.json"))["rows"]}
labels = json.load(open(A + "/scene_labels_frodobots_encoded.json"))
lab = labels.get("labels", labels) if isinstance(labels, dict) else {}
NEED, CAP_STAT = 9 + 240, 6
rng = random.Random(20261215)
out, n_stat = [], 0


def motion(z, off):
    a = np.asarray(ride_actions(z, off + NEED))[off + 9:off + NEED]
    return float(a[:, 0].mean()), float((np.abs(a[:, 0]) > 0.15).mean())


for z in hold:
    ts = z.replace(".zarr", "")
    try:
        _, _, n = _index_single_zarr(Path(f"{FB}/frodobots_encoded/{z}"), Path(f"{FB}/frodobots_captions/train"),
                                     Path(f"{FB}/frodobots_motion"))
    except Exception as e:
        print("skip", z, "index", repr(e)[:80]); continue
    scene = str(lab.get(z, lab.get(ts, "unknown")))
    if isinstance(lab.get(z), dict):
        scene = lab[z].get("scene", "unknown")
    if z in old:
        r = old[z]; off = int(r["offset"])
        try:
            thr, mov = motion(z, off)
        except Exception as e:
            print("skip", z, "old window too short", repr(e)[:60]); continue
        st = mov < 0.1
        if not (st and n_stat >= CAP_STAT):
            n_stat += st
            out.append({"context_id": r["context_id"], "zarr": z, "offset": off, "scene": r.get("scene", scene), "n_lat": n,
                        "thr_mean": thr, "moving_frac": mov, "stationary": bool(st), "source": "abl60"})
            continue
        print("redraw", z, "(stationary cap)")
    hi = n - NEED
    if hi < 6:
        print("skip", z, f"too short ({n} latents)"); continue
    offs = [o for o in range(6, hi + 1) if o % 3 == 0]
    pick = None
    for _ in range(20):
        off = rng.choice(offs)
        try:
            thr, mov = motion(z, off)
        except Exception as e:
            continue
        st = mov < 0.1
        if st and n_stat >= CAP_STAT:
            continue
        pick = (off, thr, mov, st); break
    if pick is None:
        print("skip", z, "no usable window"); continue
    off, thr, mov, st = pick; n_stat += st
    out.append({"context_id": f"fb-{scene}-{ts}", "zarr": z, "offset": off, "scene": scene, "n_lat": n, "thr_mean": thr,
                "moving_frac": mov, "stationary": bool(st), "source": "new"})
TARGET = 76
by_len = sorted(out, key=lambda r: -r["n_lat"])
for r in by_len:
    if len(out) >= TARGET:
        break
    z, n, o1 = r["zarr"], r["n_lat"], r["offset"]
    offs = [o for o in range(6, n - NEED + 1) if o % 3 == 0 and (o + NEED <= o1 or o >= o1 + NEED)]
    if not offs:
        continue
    for _ in range(20):
        off = rng.choice(offs)
        try:
            thr, mov = motion(z, off)
        except Exception:
            continue
        st = mov < 0.1
        if st and n_stat >= CAP_STAT:
            continue
        n_stat += st
        out.append({"context_id": f"fb-{r['scene']}-{z.replace('.zarr', '')}-w2", "zarr": z, "offset": off, "scene": r["scene"],
                    "n_lat": n, "thr_mean": thr, "moving_frac": mov, "stationary": bool(st), "source": "second_window"})
        break
json.dump({"rows": out, "seed": 20261215, "need_latents": NEED, "stationary_cap": CAP_STAT}, open(sys.argv[1], "w"), indent=1)
print(f"{len(out)} candidate windows ({sum(r['stationary'] for r in out)} stationary) from {len(hold)} held-out rides")

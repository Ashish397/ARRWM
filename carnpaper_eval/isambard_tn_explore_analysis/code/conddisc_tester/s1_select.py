#!/usr/bin/env python3
"""Window selection + gen_long-format bundles.

  train:    python s1_select.py train OUT [--n 240] [--val-frac 0.2]
      Stage 1 D-training rides from the TRAINING pool (scene label not night/unknown, not in holdout_rides_run2.txt),
      stratified like run 1d's scene sampler (green 15 %, urban_other 2 %, indoor excluded, campus/plaza/residential/
      street equal). One random chunk-aligned window per ride (rng seed 14): 9-latent seed + 102 future latents
      (34 chunks = 25.5 s = the training rollout depth cap). Ride-disjoint train/val split stratified by group.
      Writes OUT/bundles/*.pt, OUT/index.json (gen_long ARRWM_BUNDLES format), OUT/rec_actions.json (gen_long --action
      REC: recorded training action codes of generated chunks 3..36). These frames are used for D training/metrics
      ONLY and are never rendered or shown (faces rule).
  holdout:  python s1_select.py holdout OUT [--green 12 --built 6 --residential 4]
      Stage 0c (optional) extra EVAL windows from held-out rides not already in evalset_dec12 (seed at ~30 % of the
      ride, as build_eval_candidates.py), needing the full 60 s real future. Writes bundles, OUT/index_extra.json and a
      face-review sheet per window (seed first/mid/last + real future at 15/30/45/60 s, decode_video with true context)
      in OUT/sheets/. NOTHING from these windows may be used before the sheets are reviewed.
  finalize: python s1_select.py finalize OUT --reject cid1,cid2,...
      -> OUT/index_merged.json = evalset_dec12 rows + reviewed extra rows (for gen_long / s0_faith --index).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["train", "holdout", "finalize"])
ap.add_argument("out")
ap.add_argument("--n", type=int, default=240)
ap.add_argument("--val-frac", type=float, default=0.2)
ap.add_argument("--fut-chunks", type=int, default=34)
ap.add_argument("--green", type=int, default=12)
ap.add_argument("--built", type=int, default=6)
ap.add_argument("--residential", type=int, default=4)
ap.add_argument("--reject", default="")
a = ap.parse_args()
out = Path(a.out)
(out / "bundles").mkdir(parents=True, exist_ok=True)
EVI = json.load(open(C.EVAL_INDEX))
SHARES = {"green": 0.15, "urban_other": 0.02, "campus": 0.2075, "plaza": 0.2075, "residential": 0.2075, "street": 0.2075}


def labels_and_hold():
    lab = json.load(open(C.SCENE_LABELS))["labels"]
    hold = {l.strip() for l in open(C.HOLDOUT) if l.strip() and not l.startswith("#")}
    return lab, hold


def dataset_for(zs):
    from utils.zarr_dataset import ZarrRideDataset, _index_single_zarr
    rides, nl = [], {}
    for z in zs:
        zp = str(C.ENC / z)
        try:
            pe, attrs, n_lat = _index_single_zarr(Path(zp), C.FB / "frodobots_captions/train", C.FB / "frodobots_motion")
        except Exception as e:  # noqa: BLE001
            print(f"[sel] index failed {z}: {e!r}", flush=True)
            continue
        rides.append({"zarr_path": zp, "prompt_embeds": pe, "attrs": attrs, "n_latent_frames": n_lat})
        nl[z] = int(n_lat)
    ds = ZarrRideDataset.from_manifest(rides_data=rides, motion_root=str(C.FB / "frodobots_motion"),
                                       ss_vae_checkpoint=str(C.ROOT / "action_query/checkpoints/ss_vae_8free.pt"),
                                       device="cpu", ss_vae_device="cuda")
    return ds, nl


def make_bundle(ds, z, n_lat, off, n_fut_lat, cid, scene, extra=None):
    zp = str(C.ENC / z)
    seed = C.zlat(z, off, off + C.SEED_LAT)
    zw = ds.encode_z_actions_window(zp, n_lat, off, off + C.SEED_LAT + n_fut_lat)[:, :2].float()
    sa = zw[0:C.SEED_LAT:3][:3].clone()
    b = {"context_id": cid, "dataset": "FrodoBots", "panel_id": "conddisc-tester-dec14", "seed": seed.half(),
         "seed_latent_frames": C.SEED_LAT, "seed_actions": sa, "actions": sa, "scene": scene, "source_zarr": z,
         "source_offset": off, "seed_actions_lineage": {"producer": "ZarrRideDataset.encode_z_actions_window (dims 0-1)"}}
    if extra:
        b.update(extra)
    torch.save(b, out / "bundles" / f"{cid}.pt")
    rec = zw[C.SEED_LAT::3].tolist()                     # chunk-grain action of generated chunk 3, 4, ...
    row = {"context_id": cid, "dataset": "FrodoBots", "scene": scene, "zarr": z, "offset": off,
           "bundle": str(out / "bundles" / f"{cid}.pt"), "seed_actions": sa.tolist()}
    return row, rec


def write_index(rows, name):
    js = {k: EVI[k] for k in ("neutral_prompt", "neutral_prompt_embedding", "neutral_prompt_embedding_sha256",
                              "neutral_prompt_sha256") if k in EVI}
    js["rows"] = rows
    json.dump(js, open(out / name, "w"), indent=1)


def train_mode():
    lab, hold = labels_and_hold()
    rng = random.Random(14)
    by = {}
    for z, s in sorted(lab.items()):
        if z in hold or s not in SHARES:
            continue
        by.setdefault(s, []).append(z)
    want = {s: int(round(a.n * p)) for s, p in SHARES.items()}
    cand = []
    for s, zs in by.items():
        zs = zs[:]
        rng.shuffle(zs)
        cand += [(s, z) for z in zs[:3 * want[s] + 10]]          # over-draw; length filter below
    ds, nl = dataset_for([z for _, z in cand])
    n_fut = 3 * a.fut_chunks
    rows, recs, got = [], {}, {s: 0 for s in SHARES}
    for s, z in cand:
        if got[s] >= want[s] or z not in nl:
            continue
        n_lat = nl[z]
        hi = (n_lat - C.SEED_LAT - n_fut - 3) // 3
        if hi <= 3:
            continue
        off = 3 * rng.randrange(3, hi)
        cid = f"tr-{s}-{z[:-5]}"
        try:
            row, rec = make_bundle(ds, z, n_lat, off, n_fut, cid, s)
        except Exception as e:  # noqa: BLE001
            print(f"[sel] bundle failed {z}: {e!r}", flush=True)
            continue
        rows.append(row)
        recs[cid] = rec[:a.fut_chunks]
        got[s] += 1
    # ride-disjoint split stratified by group
    for g in C.GROUPS:
        rg = [r for r in rows if C.GROUP[r["scene"]] == g]
        rng.shuffle(rg)
        nv = int(round(a.val_frac * len(rg)))
        for k, r in enumerate(rg):
            r["split"] = "val" if k < nv else "train"
    write_index(rows, "index.json")
    json.dump({"actions": recs}, open(out / "rec_actions.json", "w"))
    print(f"[sel] {len(rows)} rides {got}; val {sum(r['split'] == 'val' for r in rows)}", flush=True)


def holdout_mode():
    import cv2
    lab, hold = labels_and_hold()
    used = {r.get("zarr") for r in EVI["rows"]}
    rng = random.Random(15)
    want = {"green": a.green, "built": a.built, "residential": a.residential}
    by = {}
    for z in sorted(hold):
        s = lab.get(z)
        if z in used or s is None or s in ("night", "unknown", "indoor"):
            continue
        by.setdefault(C.GROUP[s], []).append(z)
    for v in by.values():
        rng.shuffle(v)
    ds, nl = dataset_for([z for v in by.values() for z in v])
    vae = C.load_vae("cuda")
    (out / "sheets").mkdir(exist_ok=True)
    rows = []
    for g, n in want.items():
        k = 0
        for z in by.get(g, []):
            if k >= n or z not in nl:
                continue
            n_lat = nl[z]
            off = max(9, (int(0.3 * n_lat) // 3) * 3)
            if off + C.SEED_LAT + C.FUT_LAT > n_lat:
                continue
            cid = f"fbx-{lab[z]}-{z[:-5]}"
            row, _ = make_bundle(ds, z, n_lat, off, C.SEED_LAT, cid, lab[z])
            fr = C.decode_stream(vae, C.zlat(z, off, off + C.SEED_LAT + C.FUT_LAT), C.zlat(z, off - 6, off), "cuda")
            picks = [4, 18, 35] + [36 + 16 * t - 1 for t in (15, 30, 45, 60)]
            tiles = [cv2.resize(fr[p], (416, 240)) for p in picks] + [np.zeros((240, 416, 3), np.uint8)]
            img = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
            cv2.putText(img, f"{cid}  seed first/mid/last | future 15/30/45/60 s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 0), 2)
            cv2.imwrite(str(out / "sheets" / f"{cid}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            rows.append(row)
            k += 1
        print(f"[sel] holdout {g}: {k}", flush=True)
    write_index(rows, "index_extra.json")


def finalize_mode():
    rej = {x.strip() for x in a.reject.split(",") if x.strip()}
    extra = json.load(open(out / "index_extra.json"))["rows"]
    keep = [r for r in extra if r["context_id"] not in rej]
    write_index(EVI["rows"] + keep, "index_merged.json")
    print(f"[sel] merged: {len(EVI['rows'])} eval + {len(keep)} extra (rejected {sorted(rej)})")


{"train": train_mode, "holdout": holdout_mode, "finalize": finalize_mode}[a.mode]()

#!/usr/bin/env python3
"""Dec-12 run-2 eval set, step 1 (candidates + faces sheets). User: every scene set represented by 2-3 examples; eval 24-32.
FrodoBots: per scene class (green, plaza, campus, residential, street, urban_other, indoor) up to 6 candidate rides from
frodobots_encoded (non-night, not already held out, mixed cities), seed = 9 training latents at ~30% into the ride (chunk
aligned), seed_actions = the training action codes (pca_raw dims 0,1) of the 3 seed chunks -> panel-format bundle
<OUT>/bundles/fb-<scene>-<ts>.pt. Other datasets: the 24 existing panel32 Ego4D / Sekai / SpatialVID bundles (not rebuilt).
Every candidate gets a faces-review sheet (seed frames first / middle / last) <OUT>/sheets/<context_id>.jpg.
    python build_eval_candidates.py OUT_DIR
"""
import json, os, random, re, sys
from pathlib import Path
import cv2
import numpy as np
import torch

REPO = Path(os.environ.get("ARRWM_ROOT", "/scratch/u6ye/as1748.u6ye/ARRWM")); sys.path.insert(0, str(REPO))
A = Path("/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis")
FB = "/projects/u6ye/fbots"
out = Path(sys.argv[1]); (out / "bundles").mkdir(parents=True, exist_ok=True); (out / "sheets").mkdir(exist_ok=True)
from utils.zarr_dataset import ZarrRideDataset, _index_single_zarr   # noqa: E402
from utils.wan_wrapper import WanVAEWrapper                          # noqa: E402
sys.path.insert(0, str(A / "code"))
from scene_labels import caption_index                               # noqa: E402

caps = caption_index(f"{FB}/frodobots_captions/train")
meta = {}
for f in Path(f"{FB}/frodobots_captions/train").glob("*/*/*InternVL3_8B.json"):
    d = json.load(open(f)); meta[str(d["ride_id"]).split("_")[-1]] = d["metadata"].get("location")
# Dec-12 (user: choose randomly, no bias): the candidates are the uniform-random per-scene picks already held out of
# run 2 (evalset_dec12_random_picks.json, seed 20261212); order = review order.
_picks = json.load(open(A / "evalset_dec12_random_picks.json"))["picks"]
SCENES = list(_picks)
cands = [(s, z) for s in SCENES for z in _picks[s]]
print(f"[evc] {len(cands)} FrodoBots candidates", flush=True)

rides, info = [], {}
for s, z in cands:
    zp = f"{FB}/frodobots_encoded/{z}"
    pe, attrs, n_lat = _index_single_zarr(Path(zp), Path(f"{FB}/frodobots_captions/train"), Path(f"{FB}/frodobots_motion"))
    rides.append({"zarr_path": zp, "prompt_embeds": pe, "attrs": attrs, "n_latent_frames": n_lat}); info[z] = (zp, n_lat)
dev = torch.device("cuda")
z_ds = ZarrRideDataset.from_manifest(rides_data=rides, motion_root=f"{FB}/frodobots_motion",
                                     ss_vae_checkpoint=str(REPO / "action_query/checkpoints/ss_vae_8free.pt"),
                                     device="cpu", ss_vae_device=str(dev))
wan = Path(os.environ.get("ARRWM_WAN", "/scratch/u6ye/as1748.u6ye/frodobots").rstrip("/"))
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(dev, torch.bfloat16).eval()


def sheet(seed, path, title):
    vae.model.clear_cache(); fr = []
    with torch.no_grad():
        for c in range(seed.shape[0] // 3):
            px = vae.decode_to_pixel(seed[None, 3 * c:3 * c + 3].to(dev, torch.bfloat16), use_cache=True)[0]
            fr.append(((px.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    vae.model.clear_cache()
    fr = np.concatenate(fr); T = len(fr)
    tiles = [cv2.resize(fr[t], (416, 240)) for t in (0, T // 3, 2 * T // 3, T - 1)]
    img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


rows = []
for s, z in cands:
    zp, n_lat = info[z]
    off = max(9, (int(0.3 * n_lat) // 3) * 3)
    if off + 9 > n_lat:
        print(f"[evc] skip {z}: too short ({n_lat})", flush=True); continue
    seed = ZarrRideDataset.load_latent_chunk(zp, off, off + 9).to(torch.float32)          # [9, C, H, W]
    zw = z_ds.encode_z_actions_window(zp, n_lat, off, off + 9)[:, :2].float()               # per latent frame
    sa = zw[::3][:3].clone()                                                                # one per seed chunk
    cid = f"fb-{s}-{z[:-5]}"
    b = {"context_id": cid, "dataset": "FrodoBots", "panel_id": "scene-stratified-dec12", "seed": seed.half(),
         "seed_latent_frames": 9, "seed_actions": sa, "actions": sa, "scene": s, "city": meta.get(z[:-5]),
         "source_zarr": z, "source_offset": off, "caption": caps.get(z[:-5], "")[:400],
         "seed_actions_lineage": {"producer": "ZarrRideDataset.encode_z_actions_window (training codes, dims 0-1)"}}
    torch.save(b, out / "bundles" / f"{cid}.pt")
    sheet(seed, out / "sheets" / f"{cid}.jpg", f"{cid} {meta.get(z[:-5])}")
    rows.append({"context_id": cid, "dataset": "FrodoBots", "scene": s, "city": meta.get(z[:-5]), "zarr": z, "offset": off,
                 "bundle": str(out / "bundles" / f"{cid}.pt"), "seed_actions": sa.tolist()})
    print(f"[evc] {cid} {meta.get(z[:-5])} off {off}", flush=True)

old = json.load(open(A / "bundles/panel32_seed_bundles_isb.json"))
for r in old["rows"]:
    if r["dataset"] == "FrodoBots":
        continue
    b = torch.load(r["bundle"], map_location="cpu", weights_only=False)
    sheet(b["seed"].float(), out / "sheets" / f"{r['context_id']}.jpg", f"{r['context_id']} ({r['dataset']})")
    rows.append({"context_id": r["context_id"], "dataset": r["dataset"], "scene": None, "bundle": r["bundle"],
                 "seed_actions": r["seed_actions"]})
    print(f"[evc] sheet {r['context_id']}", flush=True)
json.dump({"rows": rows, "neutral_prompt": old["neutral_prompt"], "neutral_prompt_embedding": old["neutral_prompt_embedding"],
           "neutral_prompt_embedding_sha256": old.get("neutral_prompt_embedding_sha256"),
           "neutral_prompt_sha256": old.get("neutral_prompt_sha256")}, open(out / "candidates.json", "w"), indent=1)
print(f"[evc] ALL DONE {len(rows)} candidates", flush=True)

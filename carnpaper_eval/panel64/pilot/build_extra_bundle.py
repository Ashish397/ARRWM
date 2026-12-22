"""Seed bundle for a context that is not in the locked panel32 manifest (sekai-seoul replaces the night clip sekai-walk-05).
Same pixels -> latents and seed-action estimate as grids/eval/panel32_seed_bundles.py (its own functions and constants are imported and used
unchanged); writes the bundle and an extended index (the panel32 index rows + the new row) in a fresh folder. Nothing in the project is modified.
usage: build_extra_bundle.py <context id> <dataset> <33-frame canonical stream .avi> <out dir>"""
import json, os, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path("/home/ashish/ARRWM"); sys.path.insert(0, str(ROOT))
from grids.eval import panel32_seed_bundles as psb
from grids.eval.panel32_manifest import sha256_file
cid, dataset, stream, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve()
out.mkdir(parents=True, exist_ok=True)
base = json.loads((ROOT / "analysis/panel32_v3/seed_bundles_local/panel32_seed_bundles.json").read_text())
assert cid not in {r["context_id"] for r in base["rows"]}, cid
import utils.wan_wrapper as wan_wrapper
wan_wrapper._default_wan_model_path = "/home/ashish/Wan2.1/"
vae = wan_wrapper.WanVAEWrapper().to("cuda", torch.bfloat16).eval()
rgb = psb.decode_stream(stream)
array = np.frombuffer(rgb, dtype=np.uint8).reshape(psb.PIXEL_FRAMES, psb.HEIGHT, psb.WIDTH, 3).copy()
pixels = torch.from_numpy(array).permute(3, 0, 1, 2).unsqueeze(0).to("cuda", dtype=torch.bfloat16) / 127.5 - 1.0
with torch.inference_mode():
    latents = vae.encode_to_latent(pixels).float().cpu()
assert tuple(latents.shape) == (1, psb.LATENT_FRAMES, 16, 60, 104), latents.shape
del vae; torch.cuda.empty_cache()
pca_path = ROOT / "code_release/preprocessing/checkpoints/pca_basis.pt"
blob = torch.load(pca_path, map_location="cpu", weights_only=False)
mean = torch.as_tensor(np.asarray(blob["pca_mean"]), device="cuda", dtype=torch.float32)
comp_t = torch.as_tensor(np.asarray(blob["pca_comp"]).T, device="cuda", dtype=torch.float32)
scales = torch.as_tensor(psb.PCA_SCALES, device="cuda", dtype=torch.float32)
cot = torch.hub.load(str(Path.home() / ".cache/torch/hub/facebookresearch_co-tracker_main"), "cotracker3_offline", source="local").to("cuda").eval()
acts, meta = [], []
for s, e in psb.SEED_SPANS:
    a, m = psb.pca_action(array[s:e], cot, mean, comp_t, scales); acts.append(a); meta.append({"start": s, "stop": e, **m})
seed_actions = torch.stack(acts)
record = {"context_id": cid, "dataset": dataset, "panel_id": base["panel_id"] + "+extra", "panel_manifest_sha256": base["panel_manifest_sha256"],
          "source_provenance": "panel64_candidates_dec19/sekai_repl_dec20/candidates.json", "source_stream": str(stream), "source_stream_sha256": sha256_file(stream),
          "source_decoded_rgb24_sha256": psb.sha256_bytes(rgb), "seed": latents[0].to(torch.float16), "seed_pixel_frames": psb.PIXEL_FRAMES,
          "seed_latent_frames": psb.LATENT_FRAMES, "seed_action_spans_half_open": [list(x) for x in psb.SEED_SPANS], "seed_actions": seed_actions, "actions": seed_actions,
          "seed_actions_lineage": {"producer": "frozen CoTracker3 offline 10x10 -> frozen pca_raw -> tanh/scales", "pca_checkpoint": str(pca_path),
                                   "pca_checkpoint_sha256": sha256_file(pca_path), "spans": meta}}
bundle = out / f"{cid}.pt"; torch.save(record, bundle)
base["rows"].append({"context_id": cid, "dataset": dataset, "bundle": str(bundle), "bundle_sha256": sha256_file(bundle), "source_stream_sha256": record["source_stream_sha256"],
                     "seed_shape": list(record["seed"].shape), "seed_actions": [[float(x) for x in r] for r in seed_actions]})
base["contexts"] = len(base["rows"]); base["note"] = f"panel32 index + extra context {cid} (build_extra_bundle.py)"
(out / "panel32_plus_extra_seed_bundles.json").write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
print("EXTRA_BUNDLE_DONE", bundle, "seed actions", base["rows"][-1]["seed_actions"], "rows", len(base["rows"]))

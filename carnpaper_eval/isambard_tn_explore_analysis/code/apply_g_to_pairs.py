#!/usr/bin/env python3
"""Direct test of whether a CARN G has learned the per-step drift signature (Dec-08, analysis only).

Input: a pairs dir from gen_latents.py (<ctx>_F_s<seed>_k2.pt / _k3.pt; k2 = one more generated step than k3 at every
chunk). Output: a NEW dir where every k2 file's committed chunks are replaced by G(chunk) (full strength, alpha 1, no cap,
chunk by chunk, exactly the operation CARN performs at commit), and the k3 files are symlinked unchanged. Running
drift_signature.py + drift_sig_summary.py on the new dir gives the RESIDUAL signature G(k2) - k3: if G learned the
signature, the starred (significant) per-step differences vanish; if G learned nothing they are unchanged; if G learned
something else they change in other columns.

  python apply_g_to_pairs.py --pairs IN_DIR --g G_SOURCE --out NEW_DIR
G_SOURCE: a lean checkpoint with a "reverse_noiser" key, or a .pt with {"state_dict": ...} from train_carn_offline.py /
build_const_carn.py.
"""
import argparse, os, sys
from pathlib import Path
import torch

if os.environ.get("CARN_FN_PATH"):
    import importlib.util as _ilu
    _s = _ilu.spec_from_file_location("carn_fn_private", os.environ["CARN_FN_PATH"]); _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m); StatsCARN = _m.StatsCARN
else:
    sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
    from model.forward_noiser import StatsCARN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True); ap.add_argument("--g", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    sys.exit(f"{out} exists; choose a new dir")
src = torch.load(a.g, map_location="cpu", weights_only=False, mmap=True)
sd = src["reverse_noiser"] if "reverse_noiser" in src else src["state_dict"]
sd = {k.replace("_fsdp_wrapped_module.", "").replace("module.", ""): v for k, v in sd.items()}
sp = "spatial_mlp.0.weight" in sd
G = StatsCARN(latent_channels=int(sd["stats_mlp.0.weight"].shape[1]) // 2, hidden_dim=int(sd["stats_mlp.0.weight"].shape[0]),
              spatial_grid=(tuple(int(v) for v in sd["spatial_grid_hw"].tolist()) if sp else None),
              spatial_hidden=(int(sd["spatial_mlp.0.weight"].shape[0]) if sp else 128))
G.load_state_dict(sd, strict=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
G = G.to(dev, torch.bfloat16).eval()   # bf16 as at inference (engine loads G in the generator dtype)
out.mkdir(parents=True)
n = 0; rel = []
for f in sorted(Path(a.pairs).glob("*_k*.pt")):
    if f.name.endswith("_k3.pt"):
        os.symlink(f.resolve(), out / f.name); continue
    rec = torch.load(f, map_location="cpu", weights_only=False)
    com = rec["committed"]                                  # [L,3,16,H,W] fp16
    with torch.no_grad():
        x = com.to(dev, torch.bfloat16)
        y = torch.stack([G(x[i:i + 1], None, residual=True)[0] for i in range(x.shape[0])])
    rel.append(float((y.float() - x.float()).norm() / x.float().norm()))
    rec["committed"] = y.to(torch.float16).cpu()
    rec["carn_applied_offline"] = str(a.g)
    torch.save(rec, out / f.name); n += 1
print(f"[applyG] wrote {n} corrected k2 files to {out}; mean relative change {sum(rel) / max(len(rel), 1):.4f}", flush=True)

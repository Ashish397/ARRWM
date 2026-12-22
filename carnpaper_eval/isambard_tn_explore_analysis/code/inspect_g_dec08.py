import sys, glob, torch
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from model.forward_noiser import StatsCARN
ck = sys.argv[1]; d = sys.argv[2]
sd = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)
rn = None
for k in ("reverse_noiser", "reverse_noiser_state_dict", "rn"):
    if isinstance(sd, dict) and k in sd: rn = sd[k]; break
if rn is None:
    keys = [k for k in sd if "reverse" in k.lower()] if isinstance(sd, dict) else []
    print("top keys with reverse:", keys[:10]); rn = sd[keys[0]]
rn = {k.replace("module.", "").replace("_orig_mod.", ""): v.float() for k, v in rn.items()}
G = StatsCARN(16, rn["stats_mlp.0.weight"].shape[0]); print(G.load_state_dict(rn, strict=True))
W = rn["stats_mlp.4.weight"]; print("last-layer |W| max %.4g  bias |b| max %.4g" % (W.abs().max(), rn["stats_mlp.4.bias"].abs().max()))
for f in sorted(glob.glob(d + "/*_long.pt"))[:4]:
    rec = torch.load(f, map_location="cpu", weights_only=False)
    z = rec["committed"].float()
    z = z.reshape(1, -1, *z.shape[-3:])[:, :12]          # first 4 chunks
    with torch.no_grad():
        out = G(z, torch.zeros(1, dtype=torch.long))
        dz = G(z, torch.zeros(1, dtype=torch.long), residual=False)
    mu_in, mu_out = z.mean((-2, -1)), out.mean((-2, -1))
    sd_in, sd_out = z.std((-2, -1)), out.std((-2, -1))
    hp = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean().item()
    print(f"{rec['context_id'][:20]:20s} rel|dz| {dz.norm()/z.norm():.4f}  std ratio out/in per ch (mean) {(sd_out/sd_in).mean():.4f} "
          f"[min {(sd_out/sd_in).min():.3f} max {(sd_out/sd_in).max():.3f}]  mean shift (mean|.|) {(mu_out-mu_in).abs().mean():.4f}  "
          f"hp ratio {hp(out)/hp(z):.4f}")

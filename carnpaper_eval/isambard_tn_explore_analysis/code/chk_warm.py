import torch
A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/ckpt/"
G = torch.load(A + "carn_cw_G_s200.pt", map_location="cpu", weights_only=False)["state_dict"]
F = torch.load(A + "carn_cw_F_s200.pt", map_location="cpu", weights_only=False)["state_dict"]
R = "/scratch/u6ye/as1748.u6ye/ARRWM/"
for name, p in (("CG1B parent (Aug no_gan stationary s200)", R + "logs/dmd10k_phase3_stationary_definitive_8n_no_gan_gbs32_2808/dmd10k_phase3_stationary_definitive_8n_no_gan_gbs32_2808_j6181509/phase1_step0000200.pt"),
                ("paper s1000", R + "logs/dmd10k_phase3_rolling_definitive_4n_no_gan_gbs16_3008_commitgan_rehab/dmd10k_phase3_rolling_definitive_4n_no_gan_gbs16_3008_commitgan_rehab_j6185458/phase1_step0001000.pt")):
    d = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    for key, W in (("reverse_noiser", G), ("forward_noiser", F)):
        sd = d.get(key)
        if sd is None:
            print(name, key, "MISSING in checkpoint"); continue
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        mk = set(W) ^ set(sd); bad = [k for k in W if k in sd and tuple(W[k].shape) != tuple(sd[k].shape)]
        nrm = float(sd["out_proj.weight"].float().norm())
        print(f"{name} {key}: keys {len(sd)} vs init {len(W)}; key mismatches {len(mk)}; shape mismatches {len(bad)}; ckpt out_proj norm {nrm:.4f}")

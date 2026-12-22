import json, numpy as np
from true_actions import ride_actions, ENC
from utils.zarr_dataset import ZarrRideDataset
A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"
rows = json.load(open(A + "/bundles/abl24_dec15_index.json"))["rows"]
for r in rows:
    off = int(r["offset"]); need = off + 9 + 3 * 80
    try:
        z = np.asarray(ride_actions(r["zarr"], need)); ok_a = len(z) >= need
    except Exception as e:
        ok_a = False; z = []
    try:
        lat = ZarrRideDataset.load_latent_chunk(str(ENC / r["zarr"]), need - 3, need); ok_l = lat.shape[0] == 3
    except Exception as e:
        ok_l = False
    print(f"{r['context_id']:34s} off={off} need={need} actions_ok={ok_a} latents_ok={ok_l}")

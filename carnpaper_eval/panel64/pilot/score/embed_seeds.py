"""DINOv2 embeddings of the real seed material: every frame of each context's 33-frame seed clip (m/seed/seed_<c>_dino.npy, realism pool)
and the frame-32 image every model started from (m/seed32/seed_<c>_dino.npy, the shared scene reference)."""
import sys, os, glob, cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import fit
import gpu_measures as G
D = os.path.dirname(os.path.abspath(__file__)); S = "/home/ashish/ARRWM_data/panel64_candidates_dec19/timing/stage"
os.makedirs(f"{D}/m/seed", exist_ok=True); os.makedirs(f"{D}/m/seed32", exist_ok=True)
@torch.no_grad()
def emb(rgbs):
    out = []
    for r in rgbs:
        x = F.interpolate(G.t_(r), size=(448, 784), mode="bilinear", antialias=True)
        out.append(F.normalize(G.dino(((x - G.MEAN) / G.STD).half()).float(), dim=-1)[0].cpu().numpy())
    return np.stack(out)
for f in sorted(glob.glob(f"{S}/streams/seed65_*.avi")):
    c = os.path.basename(f)[7:-4]
    if c == "sekai-walk-05": continue                     # night clip, replaced by sekai-seoul
    cap = cv2.VideoCapture(f); fr = []
    while True:
        ok, x = cap.read()
        if not ok: break
        fr.append(fit(x)[:, :, ::-1].copy())
    np.save(f"{D}/m/seed/seed_{c}_dino.npy", emb(fr))
    im = cv2.imread(f"{S}/frame32/seed65_{c}_f0.png"); np.save(f"{D}/m/seed32/seed_{c}_dino.npy", emb([fit(im)[:, :, ::-1].copy()]))
    print("SEED", c, len(fr), flush=True)

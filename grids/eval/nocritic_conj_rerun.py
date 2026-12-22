"""Re-score No Critic conjuration with the CURRENT deployed detector (Dec-09, reviewer ask): same code path as
popin_fleet_all.py (RT-DETR backend, ctx + 6 s of generation, popin_detect.analyse), only the video source differs.
No Critic has no grid tile, so its own 832x480 rollouts are read and cropped to rows 32:480 (identical to the 448x832
grid tile crop, as in nocritic_final_eval.py). A parity check re-scores ours_pca8 on the same scenes from the grid and
compares with out/popin_fleet_all/popin_fleet_all.csv.
Usage: python nocritic_conj_rerun.py [--parity N]   -> out/nocritic_conj_rerun/
"""
import os, sys, glob, numpy as np, imageio, pandas as pd
import popin_fleet_all as F, fleet_common as fc
VID = os.path.expanduser("~/ARRWM/logs/eval_final/A/nocritic/control_test")
F.OUTD = os.path.join(F.HERE, "out", "nocritic_conj_rerun")
_orig_load = F.load
def load(scene, model, span):
    if model != "nocritic":
        return _orig_load(scene, model, span)
    rd = imageio.get_reader(f"{VID}/step05000_{scene}_raw.mp4"); fps = float(rd.get_meta_data().get("fps", 16) or 16)
    ctx = fc.OURS_CTX; need = ctx + int(round(span * fps)); fr = []
    for i, f in enumerate(rd.iter_data()):
        if i > need: break
        fr.append(np.asarray(f)[32:480, :832])
    rd.close(); return np.stack(fr), fps, ctx
F.load = load
import popin_detect as _P
if "--branch-b" in sys.argv: _P.USE_BRANCH_B = True; F.OUTD = F.OUTD + "_branchB"
scenes = sorted(os.path.basename(p)[len("step05000_"):-len("_raw.mp4")] for p in glob.glob(f"{VID}/step05000_r*_raw.mp4"))
idx = [(s, "nocritic") for s in scenes]
npar = int(F.arg("--parity", 0))
if npar:
    ref = pd.read_csv(os.path.join(F.HERE, "out/popin_fleet_all/popin_fleet_all.csv")); ref = ref[ref.model == "ours_pca8"]
    pick = list(ref[ref.flag == 1].scene) + list(ref[ref.flag == 0].sample(max(0, npar - int(ref.flag.sum())), random_state=0).scene)
    idx = [(s, "ours_pca8") for s in pick] + idx
fc.fleet_index = lambda: idx
F.main()

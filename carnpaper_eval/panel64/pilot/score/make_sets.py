"""Build the real-footage manifest and the positive-control videos + manifest.
Real reference: decoded FrodoBots windows (real_fb), the 3 local 60-s Sekai clips, the 26 unused SpatialVID samples (<= 15 s).
Positive controls: 4 FrodoBots windows (4 different rides) + 2 Sekai clips, each x {none, blur, desat, dark, smear, cut, freeze},
failure from 20 s on; 'cut' switches to a real video of another ride/clip."""
import os, glob, json, subprocess, sys
D = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
C = "/home/ashish/ARRWM_data/panel64_candidates_dec19/sekai_repl_dec20/clips"; SV = "/home/ashish/ARRWM_data/panel64_candidates_dec19/spatialvid"
meta = json.load(open(f"{D}/real_fb/meta.json"))
L = [f"real real {n} {D}/real_fb/{n}.mp4" for n in sorted(meta)]
L += [f"real real sekai_{os.path.basename(f)[:-4]} {f}" for f in sorted(glob.glob(f"{C}/*.mp4"))]
L += [f"real real spatialvid_{os.path.basename(f)[:-4]} {f}" for f in sorted(glob.glob(f"{SV}/sample*.mp4"))]
open(f"{D}/manifest_real.tsv", "w").write("\n".join(L) + "\n")
seen, fb = set(), []
for n in sorted(meta):
    if meta[n]["zarr"] not in seen and meta[n]["frames"] >= 960: seen.add(meta[n]["zarr"]); fb.append((n, f"{D}/real_fb/{n}.mp4"))
bases = fb[:4] + [(f"sekai_{os.path.basename(f)[:-4]}", f) for f in sorted(glob.glob(f"{C}/*.mp4")) if "axmlbrEW7os" not in f][:2]
os.makedirs(f"{D}/pos", exist_ok=True); P = []
for i, (n, f) in enumerate(bases):
    other = bases[(i + 1) % len(bases)][1]
    for k in ["none", "blur", "desat", "dark", "smear", "cut", "freeze"]:
        o = f"{D}/pos/{n}__{k}.mp4"
        if not os.path.exists(o): subprocess.run(["nice", PY, f"{D}/degrade.py", f, k, o] + ([other] if k == "cut" else []), check=True)
        P.append(f"pos real {n}__{k} {o}")
open(f"{D}/manifest_pos.tsv", "w").write("\n".join(P) + "\n")
print("SETS real", len(L), "positive", len(P), "bases", [b[0] for b in bases])

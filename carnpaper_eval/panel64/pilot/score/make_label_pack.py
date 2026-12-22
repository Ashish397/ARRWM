"""Blinded labelling pack: 6-s segments, each shown beside the start frame (frame 32 of the seed clip; first frame for real anchors).
All clips 16 fps, same size, random ids, no model names or commands. Key kept separately (label_pack_key.json, not in the pack).
usage: python make_label_pack.py <out dir>"""
import os, sys, json, random, subprocess, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import fit, probe, LEAD
D = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1]; os.makedirs(f"{out}/clips", exist_ok=True)
S32 = "/home/ashish/ARRWM_data/panel64_candidates_dec19/timing/stage/frame32"
man = [l.split() for l in open(f"{D}/manifest_gen.tsv") if l.strip() and l.split()[1] != "yume"]
YF = "/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/out/yume_fixed32"
man += [["gen", "yume", "yume_" + f[5:-6], f"{YF}/{f}"] for f in sorted(os.listdir(YF)) if f.endswith("_S.mp4")]
rng = random.Random(20261221)
FACE = {("dreamx", "sekai-walk-04", 3), ("dreamx", "spatialvid-sample04", 9), ("dreamx", "sekai-walk-06", 9), ("dreamx", "ego4d-de54e5c6", 9)}  # generated close-up faces
picks = []
for m in ["ours", "minwm", "lingbot", "abot", "mg3", "dreamx", "sana", "yume"]:
    rows = [r for r in man if r[1] == m]; rng.shuffle(rows); segs = [1, 2, 3, 4, 5, 6, 7, 9]; rng.shuffle(segs); k = 0
    for r in rows:
        c = r[2].split("_", 1)[1]; s = segs[k]
        if (m, c, s) in FACE: continue
        picks.append((m, c, r[3], s, f"{S32}/seed65_{c}_f0.png")); k += 1
        if k == 8: break
reals = [l.split() for l in open(f"{D}/manifest_real.tsv") if l.strip() and "real_fb" in l]
for i, r in enumerate(reals[:: max(1, len(reals) // 4)][:4]): picks.append(("real", r[2], r[3], [3, 5, 7, 9][i], None))
rng.shuffle(picks); key = {}
CW, CH = 640, 368
def stamp(img, txt):
    cv2.rectangle(img, (0, 0), (len(txt) * 11 + 10, 24), (0, 0, 0), -1); cv2.putText(img, txt, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
for n, (m, c, path, s, refp) in enumerate(picks):
    cid = f"clip{n + 1:02d}"; vf, _ = probe(path); lead = LEAD[m]; cap = cv2.VideoCapture(path); fr = []; i = 0; ref = None
    t0, t1 = s * 6.0, s * 6.0 + 6.0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = (i - lead) / vf; i += 1
        if i - 1 == lead and refp is None: ref = fit(f)
        if t < t0: continue
        if t >= t1: break
        while len(fr) < 96 and t0 + len(fr) / 16.0 <= t + 1e-9: fr.append(fit(f))
    if refp is not None: ref = fit(cv2.imread(refp))
    left = cv2.resize(ref, (CW, CH), interpolation=cv2.INTER_AREA); stamp(left, "START FRAME")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * CW + 8}x{CH}", "-r", "16", "-i", "-",
                          "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", f"{out}/clips/{cid}.mp4"], stdin=subprocess.PIPE)
    for f in fr:
        right = cv2.resize(f, (CW, CH), interpolation=cv2.INTER_AREA); stamp(right, cid)
        p.stdin.write(np.hstack([left, np.full((CH, 8, 3), 255, np.uint8), right]).tobytes())
    p.stdin.close(); p.wait()
    key[cid] = dict(model=m, ctx=c, segment=s, t0=t0, frames=len(fr))
json.dump(key, open(f"{D}/label_pack_key.json", "w"), indent=1)
with open(f"{out}/labels.csv", "w") as fh:
    fh.write("clip,state,blur,smear_melt,colour,flicker,notes\n" + "".join(f"{k},,,,,,\n" for k in sorted(key)))
print("PACK", len(key), "clips ->", out)

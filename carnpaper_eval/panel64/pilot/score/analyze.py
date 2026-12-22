"""Automatic scoring from the per-frame measures (m/<group>/<name>.*), thresholds set from REAL footage only.

Per frame, relative to the video's own first second (baseline = mean over t < 1 s):
  detail_fine, detail_mid  log ratio of fine / mid-scale detail energy      (blur < 0 < over-sharpening)
  bright                   lightness difference (CIELAB L, 0-100)
  contrast                 log ratio of lightness spread
  sat                      log ratio of mean saturation (chroma + 1)
  cast_a, cast_b           colour-cast shift (CIELAB a: green-red, b: blue-yellow)
  edges                    log ratio of Canny edge density
Absolute per frame:
  warp, incons             optical-flow warp error / forward-backward disagreement (smear, melting, flicker)
  unreal                   DINOv2 distance to the nearest real frames (mean of 5 nearest, other videos only)
  scene                    DINOv2 distance to the reference frame (frame 32 of the seed clip for generated videos,
                           the first frame for real footage)
Each video -> ten 6-s segments (median per segment).

Thresholds (the "real range"): from real windows, segments 1-9, leave-one-source-video-out. Two-sided for the
relative measures, upper-only for warp / incons / unreal / scene. One level alpha for all measures, chosen as the
largest grid value whose COMBINED "collapsed" false-alarm rate on held-out real segments is <= 5 %.
States per segment: collapsed (any appearance measure, warp, incons or unreal outside the real range),
different scene (not collapsed, scene distance above the real range), same scene (otherwise).
usable_s = start time of the first segment that is not "same scene" (60 if none).
usage: python analyze.py <out dir> [--pos manifest_pos.tsv]"""
import sys, os, glob, json, csv, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
REL = ["detail_fine", "detail_mid", "bright", "contrast", "sat", "cast_a", "cast_b"]   # edge density dropped 2026-12-21: 7% held-out false alarms on real footage, duplicates detail
ABS = ["warp", "incons", "unreal"]
SEG, NSEG = 6.0, 10
TAGMAP = {"sekai_axmlbrEW7os_0007350_0009150": "ctx:sekai-seoul"}   # Sekai clip = sekai-seoul's source video


def load(grp, name):
    o = f"{D}/m/{grp}/{name}"
    c = {k: np.array([float(r[k]) for r in csv.DictReader(open(o + ".cpu.csv"))]) for k in
         ["t", "hf1", "hf2", "L", "Lsd", "chroma", "a", "b", "edge"]}
    fl = {k: np.array([float(r[k]) for r in csv.DictReader(open(o + "_flow.csv"))]) for k in ["t", "flow", "warp", "incons"]}
    e = np.load(o + "_dino.npy"); n = min(len(c["t"]), len(fl["t"]), len(e))
    c = {k: v[:n] for k, v in c.items()}; fl = {k: v[:n] for k, v in fl.items()}
    return c, fl, e[:n]


def per_frame(c, fl):
    b = c["t"] < 1.0
    B = {k: c[k][b].mean() for k in c}
    lr = lambda k, eps=0.0: np.log((c[k] + eps) / (B[k] + eps))
    return dict(detail_fine=lr("hf1"), detail_mid=lr("hf2"), bright=c["L"] - B["L"], contrast=lr("Lsd"),
                sat=lr("chroma", 1.0), cast_a=c["a"] - B["a"], cast_b=c["b"] - B["b"], edges=lr("edge", 1e-3),
                warp=fl["warp"], incons=fl["incons"], flow=fl["flow"])


def segs(t, x, skip=None):
    out = np.full(NSEG, np.nan)
    for s in range(NSEG):
        m = (t >= s * SEG) & (t < (s + 1) * SEG) & np.isfinite(x)
        if skip is not None: m &= ~skip
        if m.sum() >= 4: out[s] = np.median(x[m])
    return out


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    pos_manifest = sys.argv[sys.argv.index("--pos") + 1] if "--pos" in sys.argv else None
    # ---------- realism pool: every real frame, tagged by its source video ----------
    pool, ptag, psrc = [], [], []
    meta_fb = json.load(open(f"{D}/real_fb/meta.json")) if os.path.exists(f"{D}/real_fb/meta.json") else {}
    for f in sorted(glob.glob(f"{D}/m/real/*_dino.npy")) + sorted(glob.glob(f"{D}/m/seed/*_dino.npy")):
        name = os.path.basename(f)[:-9]; e = np.load(f)
        if name.startswith("fb_"): tag = "ride:" + meta_fb.get(name, {}).get("zarr", name.split("_b")[0]); src = "frodobots"
        elif name.startswith("seed_"): tag = "ctx:" + name[5:]; src = name[5:].split("-")[0]
        else: tag = TAGMAP.get(name, "vid:" + name); src = name.split("_")[0]
        pool.append(e); ptag += [tag] * len(e); psrc += [src] * len(e)
    pool = np.concatenate(pool).astype(np.float32); ptag = np.array(ptag); psrc = np.array(psrc)

    def unreal(e, excl):
        d = 1 - e.astype(np.float32) @ pool.T
        d[:, ptag == excl] = np.inf
        return np.sort(d, axis=1)[:, :5].mean(1)

    def video(grp, name, excl, ref):
        c, fl, e = load(grp, name); pf = per_frame(c, fl); t = c["t"]
        pf["unreal"] = unreal(e, excl)
        pf["scene"] = 1 - e @ (ref if ref is not None else e[0])
        skip = None
        if name in meta_fb: j = meta_fb[name]["join_s"]; skip = np.abs(t - j) < 1.0
        return {k: segs(t, v, skip if k in ("warp", "incons", "flow") else None) for k, v in pf.items()}

    # ---------- real reference windows ----------
    REAL = {}
    for f in sorted(glob.glob(f"{D}/m/real/*.cpu.csv")):
        name = os.path.basename(f)[:-8]
        tag = "ride:" + meta_fb[name]["zarr"] if name in meta_fb else TAGMAP.get(name, "vid:" + name)
        REAL[name] = (tag, video("real", name, tag, None))
    tags = sorted({v[0] for v in REAL.values()})
    feats = REL + ABS + ["scene"]

    def thresholds(exclude_tag, alpha):
        th = {}
        for k in feats:
            v = np.concatenate([s[k][1:] for tg, s in REAL.values() if tg != exclude_tag]); v = v[np.isfinite(v)]
            th[k] = (np.quantile(v, alpha / 2), np.quantile(v, 1 - alpha / 2)) if k in REL else (-np.inf, np.quantile(v, 1 - alpha))
        return th

    QUAL = ["detail_fine", "detail_mid", "warp", "incons", "unreal"]       # picture quality: blur, smear/melt, flicker, unreal look
    GRADE = ["bright", "contrast", "sat", "cast_a", "cast_b"]                # colour grading of the picture

    def state(s, th):
        """0 same scene, 1 different scene, 2 collapsed. A change of place explains colour/brightness shifts, so a segment
        whose scene measure is out of range is 'different scene' unless a QUALITY measure also fails; with the scene in range,
        any quality or grading failure is 'collapsed'. Then persistence (see below)."""
        st = np.zeros(NSEG, int); why = [[] for _ in range(NSEG)]
        for i in range(NSEG):
            out = [k for k in REL + ABS if np.isfinite(s[k][i]) and not (th[k][0] <= s[k][i] <= th[k][1])]
            moved = np.isfinite(s["scene"][i]) and s["scene"][i] > th["scene"][1]
            q = [k for k in out if k in QUAL]
            if moved and not q: st[i] = 1; why[i] = ["scene"] + out
            elif out: st[i] = 2; why[i] = out + (["scene"] if moved else [])
        # persistence: a failure counts only if the neighbouring later segment (earlier one for the last segment) fails too;
        # real footage leaves the range briefly (shade, a new wall colour), a collapse or a change of place stays
        raw = st.copy()
        for i in range(NSEG):
            j = i + 1 if i + 1 < NSEG else i - 1
            if raw[i] and not raw[j]: st[i] = 0
            elif raw[i] == 2 and raw[j] == 1: st[i] = 1
        return st, why

    # alpha: largest value with held-out real false alarm <= 5 % (segments 1-9; segment 0 is the baseline)
    best = None
    for alpha in [0.10, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0]:
        fa = []
        for tg in tags:
            th = thresholds(tg, alpha)
            for name, (t2, s) in REAL.items():
                if t2 == tg: fa += list(state(s, th)[0][1:] == 2)
        rate = float(np.mean(fa)) if fa else 1.0
        print(f"alpha {alpha:.3f}: held-out real 'collapsed' false-alarm {100 * rate:.1f}% of {len(fa)} segments", flush=True)
        if rate <= 0.05: best = alpha; break
    alpha = best if best is not None else 0.0
    TH = thresholds(None, alpha)
    fv = np.concatenate([x["flow"][1:] for _, x in REAL.values()]); fv = fv[np.isfinite(fv)]
    FROZEN = float(np.quantile(fv, 0.01))      # motion below what 99 % of real segments show = frozen (a control failure, reported apart)
    json.dump({"alpha": alpha, "n_real_windows": len(REAL), "n_real_sources": len(tags),
               "thresholds": {k: [float(a), float(b)] for k, (a, b) in TH.items()}, "frozen_flow_px": FROZEN}, open(f"{out}/thresholds.json", "w"), indent=1)

    # ---------- generated videos ----------
    B = "/home/ashish/ARRWM_data/panel64_candidates_dec19/timing/stage/frame32"
    refs = {os.path.basename(f)[:-9][5:]: np.load(f)[0] for f in glob.glob(f"{D}/m/seed32/*_dino.npy")}
    rows = []
    for f in sorted(glob.glob(f"{D}/m/gen/*.cpu.csv")):
        if not os.path.exists(f[:-8] + "_dino.npy"): continue
        name = os.path.basename(f)[:-8]; model, ctx = name.split("_", 1) if not name.startswith("abl_") else ("_".join(name.split("_")[:2]), name.split("_", 2)[2])
        s = video("gen", name, "ctx:" + ctx, refs.get(ctx)); st, why = state(s, TH)
        bad = np.where(st > 0)[0]; usable = float(bad[0] * SEG) if len(bad) else 60.0
        rows.append(dict(model=model, ctx=ctx, source=ctx.split("-")[0], usable_s=usable,
                         states="".join("SDC"[x] for x in st), frozen="".join("F" if s["flow"][i] < FROZEN else "." for i in range(NSEG)), reasons=";".join(",".join(w) for w in why),
                         **{f"{k}_s{i}": float(s[k][i]) for k in feats + ["flow"] for i in range(NSEG)}))
    if rows:
        with open(f"{out}/per_video.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # ---------- positive controls ----------
    if pos_manifest:
        prow = []
        for line in open(pos_manifest):
            if not line.strip(): continue
            grp, key, name, path = line.split()[:4]; kind = name.split("__")[1]; base = name.split("__")[0]
            tag = "ride:" + meta_fb[base]["zarr"] if base in meta_fb else "vid:" + base
            th = thresholds(tag, alpha)
            s = video("pos", name, tag, None); st, why = state(s, th)
            first = next((i for i in range(1, NSEG) if st[i] > 0), None)
            prow.append(dict(kind=kind, base=base, states="".join("SDC"[x] for x in st), frozen="".join("F" if s["flow"][i] < FROZEN else "." for i in range(NSEG)), first_flag_s=None if first is None else first * SEG,
                             flagged_before_onset=int(any(st[1:3] > 0)), reasons=";".join(",".join(w) for w in why)))
        with open(f"{out}/positive_controls.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)
    print("ANALYZED", len(rows), "generated videos ->", out)


if __name__ == "__main__":
    main()

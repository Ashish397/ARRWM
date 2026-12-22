#!/usr/bin/env python3
"""Compare human motion labels (label.html) with PCA codes, recorded commands, gyro and wheels.

    python3 compare_labels.py [--labels labels/] [--out compare_results.json] [--min-cov 0.5]

Alignment: label chunk j of a clip = motion chunk k = start_chunk + j of the ride (manifest.csv),
i.e. video seconds [(12k+12)/20, (12k+24)/20) from the first camera frame. This is the real
motion.npy grid (pre_encode_motion.py discards frames 37-47 of its first 48-frame block); it is
11 frames later than the [1+12k) grid assumed in analysis/timebase.py. Sensors are averaged on
the real grid here.
Signals per chunk (CPU only):
  pca_thr = tanh(PC0/93.7), pca_yaw = tanh(PC1/57.7), PCs relative to the no-motion point
            z_rest = (0-mean)@comp.T (pca_basis.pt; as in analysis/pca_vs_sensors.py)
  cmd_lin, cmd_ang = recorded control command; wheel_fwd = mean rpm of 4 wheels;
  wheel_turn = 0.5*((rpm1+rpm3)-(rpm2+rpm4)) * TURN_SIGN; gyro_yaw = gyro axis 0
  (sensor means over the chunk's real video-time window, 0.1 s bins)
Human labels: throttle in {-2..2} (+ forward), yaw in {-2..2} (+ left); big = 2, small = 1.

The sign of each signal relative to the human axis is fitted on these labels (Pearson sign; one
bit per signal, reported). PC0 > 0 is forward a priori (forward_pc0_pos = 0.99), the yaw signs are
not known a priori. Metrics per axis and signal:
  dir_agree_nonzero  share of human-nonzero chunks where sign(signal) == sign(human)
  kappa3             Cohen's kappa, human direction {-,0,+} vs signal direction with dead zone DEAD
  spearman_signed    Spearman(human value, signal)
  spearman_mag       Spearman(|human| in {0,1,2}, |signal|)  (none < small < big)
  spearman_mag_nz    same on human-nonzero chunks (small vs big only)
  confusion          rows human {-2..2}, cols signal direction {-,0,+}
  lag_scan           dir_agree_nonzero and spearman_signed with the signal shifted by L chunks
                     (L > 0: signal later than human label); 95% clip-bootstrap CIs at lag 0
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ANA = HERE.parent / "analysis"


def chunk_start_frame(k):
    """First fps=20 frame of motion.npy chunk k (see prepare_clips.py): [1+12k) for k < 3,
    [12k+12) after, because pre_encode_motion.py discards frames 37-47 of the first 48-block."""
    k = np.asarray(k)
    return np.where(k < 3, 1 + 12 * k, 12 * k + 12)


def time_windows(z, n_chunks):
    """Sensor means over each motion chunk's real video-time window (0.1 s bins from the first
    camera frame), i.e. analysis/timebase.py with the corrected chunk start."""
    # Sensor clocks run ~0.5 s ahead of the decoded video (estimated PCA-free: optical-flow yaw vs gyro peaks at
    # -0.5 s; analysis/flow/clip_offset.py). Human labels and PCA follow the video; sensors are shifted to match.
    b0 = np.round((chunk_start_frame(np.arange(n_chunks)) / 20.0 + SENSOR_OFFSET_S) / 0.1).astype(int)
    b1 = b0 + 6
    nb = len(z["bin_linear"])
    out = {}
    for key in ("bin_linear", "bin_angular", "bin_rpm", "bin_gyro"):
        x = z[key].astype(np.float64)
        x2 = x.reshape(len(x), -1)
        fin = np.isfinite(x2)
        cs = np.vstack([np.zeros((1, x2.shape[1])), np.cumsum(np.where(fin, x2, 0), 0)])
        cn = np.vstack([np.zeros((1, x2.shape[1])), np.cumsum(fin, 0)])
        bb0, bb1 = np.minimum(b0, nb), np.minimum(b1, nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (cs[bb1] - cs[bb0]) / (cn[bb1] - cn[bb0])
        m[b1 > nb] = np.nan
        out[key[4:]] = m if x.ndim > 1 else m[:, 0]
    return out

SENSOR_OFFSET_S = -0.5
MOTION = Path.home() / "frodobots/frodobots_motion"
BASIS = Path.home() / "ARRWM/code_release/preprocessing/checkpoints/pca_basis.pt"
SCALE = (93.7, 57.7)          # utils/zarr_dataset.py _PCA_RAW_SCALES[:2]
TURN_SIGN = -1.0              # wheel differential sign matching the angular command (pca_vs_sensors)
DEAD = {"pca_thr": 0.05, "cmd_lin": 0.02, "wheel_fwd": 5.0,           # |x| below -> direction 0
        "pca_yaw": 0.05, "cmd_ang": 0.02, "wheel_turn": 5.0, "gyro_yaw": 5.0}
AXES = {"throttle": ("pca_thr", "cmd_lin", "wheel_fwd"),
        "yaw": ("pca_yaw", "cmd_ang", "wheel_turn", "gyro_yaw")}
LAGS = range(-3, 4)


def load_basis():
    import torch
    d = torch.load(BASIS, map_location="cpu", weights_only=False)
    mean = np.asarray(d["pca_mean"], np.float64)
    comp = np.asarray(d["pca_comp"], np.float64)[:2]
    return mean, comp, (0.0 - mean) @ comp.T


def clip_table(row, lab, basis, min_cov):
    """Per-chunk arrays for one clip, plus LAG-chunk margins on both sides for the lag scan."""
    mean, comp, rest = basis
    part, ride, k0, n = row["part"], row["ride"], int(row["start_chunk"]), int(row["n_chunks"])
    mo = np.load(MOTION / part / ride / "motion.npy").astype(np.float64)
    z = np.load(ANA / "data/sensors" / f"{part}__{ride}.npz")
    w = time_windows(z, len(mo))
    pc = (np.nan_to_num(mo[:, :, :2]).reshape(len(mo), -1) - mean) @ comp.T - rest
    rpm = w["rpm"]
    sig = {"pca_thr": np.tanh(pc[:, 0] / SCALE[0]), "pca_yaw": np.tanh(pc[:, 1] / SCALE[1]),
           "cmd_lin": w["linear"], "cmd_ang": w["angular"], "wheel_fwd": rpm.mean(1),
           "wheel_turn": TURN_SIGN * 0.5 * ((rpm[:, 0] + rpm[:, 2]) - (rpm[:, 1] + rpm[:, 3])),
           "gyro_yaw": w["gyro"][:, 0]}
    m = max(LAGS)
    idx = np.arange(k0 - m, k0 + n + m)
    inside = (idx >= 0) & (idx < len(mo))
    out = {k: np.where(inside, v[np.clip(idx, 0, len(mo) - 1)], np.nan) for k, v in sig.items()}
    thr, yaw = np.full(n, np.nan), np.full(n, np.nan)
    for c in lab["chunks"]:
        j = c["k"]
        if 0 <= j < n and c.get("throttle") is not None and c.get("coverage", 1) >= min_cov:
            thr[j], yaw[j] = c["throttle"], c["yaw"]
    out["throttle"], out["yaw"] = thr, yaw
    out["clip"] = row["clip"]
    return out


def kappa(a, b, labels=(-1, 0, 1)):
    cm = np.array([[np.sum((a == i) & (b == j)) for j in labels] for i in labels], float)
    n = cm.sum()
    if n == 0:
        return np.nan
    po = np.trace(cm) / n
    pe = (cm.sum(1) @ cm.sum(0)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def spear(a, b):
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 5 or np.std(a[k]) == 0 or np.std(b[k]) == 0:
        return np.nan
    return float(stats.spearmanr(a[k], b[k])[0])


def pairs(tabs, axis, s, lag=0):
    m = max(LAGS)
    h = np.concatenate([t[axis] for t in tabs])
    x = np.concatenate([t[s][m + lag: m + lag + len(t[axis])] for t in tabs])
    k = np.isfinite(h) & np.isfinite(x)
    return h[k], x[k]


def metrics(h, x, dead):
    nz = h != 0
    hd, xd = np.sign(h), np.where(np.abs(x) < dead, 0, np.sign(x))
    cm = [[int(np.sum((h == hv) & (xd == xv))) for xv in (-1, 0, 1)] for hv in (-2, -1, 0, 1, 2)]
    return dict(n=int(len(h)), n_human_nonzero=int(nz.sum()),
                dir_agree_nonzero=float(np.mean(np.sign(x[nz]) == hd[nz])) if nz.any() else np.nan,
                kappa3=kappa(hd, xd), spearman_signed=spear(h, x),
                spearman_mag=spear(np.abs(h), np.abs(x)), spearman_mag_nz=spear(np.abs(h[nz]), np.abs(x[nz])),
                confusion_rows_human_m2_to_p2_cols_sig_neg_zero_pos=cm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=HERE / "labels")
    ap.add_argument("--manifest", type=Path, default=HERE / "clips/manifest.csv")
    ap.add_argument("--out", type=Path, default=HERE / "compare_results.json")
    ap.add_argument("--min-cov", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    man = {r["clip"]: r for r in csv.DictReader(open(a.manifest))}
    basis = load_basis()
    tabs, skipped, drafts = [], [], []
    sw = a.labels / "magnitude_swapped.json"   # clips labelled with big/small keys reversed
    swapped = set(json.loads(sw.read_text())["clips"]) if sw.exists() else set()
    for p in sorted(a.labels.glob("clip_*.json")):
        lab = json.loads(p.read_text())
        if lab["clip"] in swapped and not lab.get("magnitude_swap_applied"):
            for c in lab.get("chunks", []):
                for ax in ("throttle", "yaw"):
                    if c.get(ax) in (1, -1, 2, -2):
                        c[ax] = (3 - abs(c[ax])) * (1 if c[ax] > 0 else -1)
        if lab.get("skipped"):
            skipped.append(lab["clip"]); continue
        if lab.get("reviewed") is False:  # draft saved at clip end, never accepted after the replay
            drafts.append(lab["clip"]); continue
        tabs.append(clip_table(man[lab["clip"]], lab, basis, a.min_cov))
    if not tabs:
        sys.exit("no labelled clips")
    R = {"clips_labelled": len(tabs), "clips_skipped": skipped, "clips_unreviewed_drafts": drafts, "min_coverage": a.min_cov, "dead_zone": DEAD}
    H = {ax: np.concatenate([t[ax] for t in tabs]) for ax in AXES}
    for ax in AXES:
        h = H[ax][np.isfinite(H[ax])]
        R[f"human_{ax}_counts"] = {int(v): int(np.sum(h == v)) for v in (-2, -1, 0, 1, 2)}
    rng = np.random.default_rng(0)
    for ax, sigs in AXES.items():
        R[ax] = {}
        for s in sigs:
            h, x = pairs(tabs, ax, s)
            r = stats.pearsonr(h, x)[0] if len(h) > 2 and np.std(x) > 0 and np.std(h) > 0 else np.nan
            sign = 1.0 if not np.isfinite(r) or r >= 0 else -1.0
            if s == "pca_thr":
                sign = 1.0                            # a priori: PC0 > 0 is forward
            M = metrics(h, sign * x, DEAD[s])
            M["sign_applied"] = sign
            M["sign_source"] = "a priori" if s == "pca_thr" else "fitted on these labels (Pearson sign)"
            # clip bootstrap CIs at lag 0
            bs = {"dir_agree_nonzero": [], "kappa3": [], "spearman_mag": []}
            for _ in range(a.boot):
                T = [tabs[i] for i in rng.integers(0, len(tabs), len(tabs))]
                hb, xb = pairs(T, ax, s)
                if len(hb) == 0:
                    continue
                mb = metrics(hb, sign * xb, DEAD[s])
                for k in bs:
                    bs[k].append(mb[k])
            M["ci95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if v else None
                         for k, v in bs.items()}
            M["lag_scan"] = {}
            for L in LAGS:
                hl, xl = pairs(tabs, ax, s, L)
                nz = hl != 0
                M["lag_scan"][L] = dict(dir_agree_nonzero=float(np.mean(np.sign(sign * xl[nz]) == np.sign(hl[nz])))
                                        if nz.any() else np.nan, spearman_signed=spear(hl, sign * xl))
            R[ax][s] = M

    a.out.write_text(json.dumps(R, indent=1, default=float))
    print(f"clips labelled {len(tabs)}, skipped {len(skipped)}, unreviewed drafts left out {len(drafts)}")
    for ax in AXES:
        print(f"\n{ax}: human counts {R[f'human_{ax}_counts']}")
        print(f"  {'signal':11s} {'n':>5s} {'sign':>4s} {'dir_agree_nz':>12s} {'kappa3':>7s} {'sp_signed':>9s} "
              f"{'sp_mag':>7s} {'sp_mag_nz':>9s}  best lag (dir_agree_nz)")
        for s, M in R[ax].items():
            bl = max(M["lag_scan"], key=lambda L: np.nan_to_num(M["lag_scan"][L]["dir_agree_nonzero"], nan=-1))
            print(f"  {s:11s} {M['n']:5d} {M['sign_applied']:+4.0f} {M['dir_agree_nonzero']:12.3f} {M['kappa3']:7.3f} "
                  f"{M['spearman_signed']:9.3f} {M['spearman_mag']:7.3f} {M['spearman_mag_nz']:9.3f}  "
                  f"{bl:+d} ({M['lag_scan'][bl]['dir_agree_nonzero']:.3f})")
        for s, M in R[ax].items():
            print(f"  confusion {s} (rows human -2..+2, cols signal -,0,+):",
                  M["confusion_rows_human_m2_to_p2_cols_sig_neg_zero_pos"])
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dec-12 CARN pair inspection (user: see the two rollouts side by side, the alignment number that decides what gets cut,
and the old (global zoom + shift) vs new (global + per-tile shifts) alignment).

Input: pairs_s*_r*.pt dumped by the trainer (carn_pair_dump_dir): fn_in = rollout 1 (3 real seed chunks), fn_tg =
rollout 2 (1 real seed chunk, 2 more chunks of its own history), same ride positions, the exact pairs F trains on.
Per pair:
  old  = model/carn_align.estimate_align (deployed): residual r_old = ||warp(R1) - R2|| / ||R2||; run 1 CUT the pair if
         r_old > 0.55 (carn_align_reject);
  new  = carn_align_new.estimate_local on top of the same global transform: r_new, misaligned share, tiles moved.
Writes pairs.csv (every pair) and, per pair, a contact sheet PNG (middle frame) and a small 6-panel mp4:
  row 1: rollout 1 | rollout 2 | numbers;   row 2: |old-aligned R1 - R2| | |new-aligned R1 - R2| | tile shifts on R2.
    python carn_pair_view.py DUMP_DIR OUT_DIR
"""
import csv, glob, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/scratch/u6ye/as1748.u6ye/ARRWM"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carn_align_old as old          # noqa: E402  (deployed run-1 alignment)
import carn_align_new as new          # noqa: E402  (option A)
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402

dump, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
FF = os.environ.get("FFMPEG", "ffmpeg")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
wan = Path(os.environ.get("ARRWM_WAN", "/scratch/u6ye/as1748.u6ye/frodobots").rstrip("/"))
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(DEV, torch.bfloat16).eval()
PH, PW = 240, 416                      # panel size


def decode(lat):                       # [F_lat, C, H, W] -> [T, 480, 832, 3] float in [0, 1]
    vae.model.clear_cache()
    with torch.no_grad():
        px = vae.decode_to_pixel(lat[None].to(DEV, torch.bfloat16), use_cache=False)[0]
    vae.model.clear_cache()
    return ((px.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).contiguous()     # cuda


def lat_index(T):                      # pixel frame -> latent frame (first latent -> 1 frame, then 4 each)
    return [0] + [1 + (j - 1) // 4 for j in range(1, T)]


def warp_px(img, s, tx, ty, delta_lat):
    """img [T,H,W,3] cuda; delta_lat [F_lat,2,h,w] normalised or None -> warped img + valid [T,H,W]."""
    T, H, W, _ = img.shape
    li = lat_index(T)
    if delta_lat is None:
        d = torch.zeros(T, 2, H, W, device=img.device)
    else:
        dl = F.interpolate(delta_lat.float().to(img.device), size=(H, W), mode="bilinear", align_corners=False)
        d = dl[li]
    g = new._field_to_grid(s.view(1).expand(1).float().to(img.device), tx.view(1).float().to(img.device),
                           ty.view(1).float().to(img.device), d[None], H, W)[0]           # [T,H,W,2]
    y = F.grid_sample(img.permute(0, 3, 1, 2), g, mode="bilinear", padding_mode="zeros", align_corners=False)
    v = F.grid_sample(torch.ones(T, 1, H, W, device=img.device), g, mode="bilinear", padding_mode="zeros",
                      align_corners=False)[:, 0] > 0.999
    return y.permute(0, 2, 3, 1), v


def small(x):                          # [T,H,W,3] float cuda -> uint8 [T,PH,PW,3] numpy (RGB)
    y = F.interpolate(x.permute(0, 3, 1, 2), size=(PH, PW), mode="area")
    return (y.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def heat(a, b, v):                     # mean abs RGB diff in valid area -> colour map uint8 [T,PH,PW,3]
    d = ((a - b).abs().mean(-1) * v.float()).clamp(0, 0.5) / 0.5
    d = F.interpolate(d[:, None], size=(PH, PW), mode="area")[:, 0]
    out = []
    for t in range(d.shape[0]):
        m = (d[t].cpu().numpy() * 255).astype(np.uint8)
        out.append(cv2.cvtColor(cv2.applyColorMap(m, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))
    return np.stack(out), float(((a - b).abs().mean(-1) * v.float()).sum() / v.float().sum().clamp_min(1))


def put(img, lines, x=8, y=22, scale=0.55, col=(255, 255, 255)):
    for k, s in enumerate(lines):
        yy = y + int(k * 26 * scale / 0.55)
        cv2.putText(img, s, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def arrows(base, tile_px, t_lat):      # draw per-tile shift arrows (latent px x 8 = image px, scaled to panel)
    img = base.copy()
    gh, gw = tile_px.shape[-2:]
    for r in range(gh):
        for c in range(gw):
            cx, cy = int((c + 0.5) * PW / gw), int((r + 0.5) * PH / gh)
            dx, dy = tile_px[t_lat, 0, r, c] * 8 * PW / 832, tile_px[t_lat, 1, r, c] * 8 * PH / 480
            if abs(dx) + abs(dy) < 0.5:
                cv2.circle(img, (cx, cy), 2, (120, 120, 120), -1)
            else:
                cv2.arrowedLine(img, (cx, cy), (int(cx + 4 * dx), int(cy + 4 * dy)), (0, 255, 0), 2, tipLength=0.3)
    return img


rows = []
files = sorted(glob.glob(str(dump / "pairs_s*_r*.pt")))
print(f"[cpv] {len(files)} dump files", flush=True)
for f in files:
    d = torch.load(f, map_location="cpu", weights_only=False)
    x1_all, x2_all = (d["fn_tg"], d["fn_in"]) if d["reverse"] else (d["fn_in"], d["fn_tg"])   # x1 = R1 (3 seeds)
    thr = float(d["carn_align_reject"])
    ride = d.get("ride") or {}
    row_i = 0
    for k, (a0, nr) in enumerate(zip(d["pair_abs"], d["pair_rows"])):
        for b in range(nr):
            x1 = x1_all[row_i:row_i + 1].to(DEV); x2 = x2_all[row_i:row_i + 1].to(DEV); row_i += 1
            s, tx, ty, r_old = old.estimate_align(x1, x2)
            dl, st = new.estimate_local(x1, x2, s, tx, ty)
            H, W = x1.shape[-2:]
            tile = F.adaptive_avg_pool2d(dl[0].float(), new.LOCAL_GRID) * torch.tensor([W / 2.0, H / 2.0], device=dl.device).view(1, 2, 1, 1)
            name = f"s{d['step']:06d}_r{d['rank']}_a{a0:04d}_b{b}"
            rec = {"name": name, "step": d["step"], "rank": d["rank"], "zarr": ride.get("zarr"), "T": ride.get("T"),
                   "depth": ride.get("depth"), "pair_abs_frame": a0, "pair_chunk": a0 // 3, "r2_abs": d["r2_abs"],
                   "r_old": round(float(r_old[0]), 4), "cut_in_run1": bool(float(r_old[0]) > thr),
                   "scale": round(float(s[0]), 3), "shift_px_x": round(float(tx[0]) * W / 2 * 8, 1),
                   "shift_px_y": round(float(ty[0]) * H / 2 * 8, 1), "r_new": round(float(st["r_local"][0]), 4),
                   "misaligned_share": round(float(st["misaligned_share"][0]), 3),
                   "tiles_moved": round(float(st["moved_frac"][0]), 3),
                   "tile_shift_img_px": round(float(st["shift_px"][0]) * 8, 1)}
            p1, p2 = decode(x1[0]), decode(x2[0])
            o1, vo = warp_px(p1, s[0], tx[0], ty[0], None)
            n1, vn = warp_px(p1, s[0], tx[0], ty[0], dl[0])
            ho, mo = heat(o1, p2, vo); hn, mn = heat(n1, p2, vn)
            rec["pix_diff_old"], rec["pix_diff_new"] = round(mo, 4), round(mn, 4)
            rows.append(rec)
            A, B = small(p1), small(p2)
            T = A.shape[0]
            li = lat_index(T)
            frames = []
            for t in range(T):
                info = np.zeros((PH, PW, 3), np.uint8)
                verdict = "CUT in run 1" if rec["cut_in_run1"] else "KEPT in run 1"
                put(info, [f"chunk {rec['pair_chunk']} of the ride window", "",
                           f"OLD alignment residual {rec['r_old']:.3f}", f"  -> {verdict} (cut if > {thr})",
                           f"  zoom {rec['scale']}, shift {rec['shift_px_x']:+.0f},{rec['shift_px_y']:+.0f} px", "",
                           f"NEW residual {rec['r_new']:.3f}", f"  misaligned share {rec['misaligned_share']:.2f}",
                           f"  tiles moved {100 * rec['tiles_moved']:.0f}%, mean {rec['tile_shift_img_px']:.0f} px"],
                    scale=0.5, col=(255, 230, 120) if rec["cut_in_run1"] else (180, 255, 180))
                top = np.concatenate([A[t], np.full((PH, 4, 3), 255, np.uint8), B[t], np.full((PH, 4, 3), 255, np.uint8), info], 1)
                hA = ho[t].copy(); hB = hn[t].copy()
                put(hA, ["OLD: |aligned R1 - R2|"], scale=0.5); put(hB, ["NEW: |aligned R1 - R2|"], scale=0.5)
                ar = arrows(B[t], tile.cpu().numpy(), li[t]); put(ar, ["NEW: tile shifts (x4)"], scale=0.5)
                bot = np.concatenate([hA, np.full((PH, 4, 3), 255, np.uint8), hB, np.full((PH, 4, 3), 255, np.uint8), ar], 1)
                ta = top.copy(); put(ta, ["rollout 1 (3 real seed chunks)"], scale=0.5)
                put(ta[:, PW + 4:2 * PW + 4], ["rollout 2 (1 real seed chunk)"], scale=0.5)
                fr = np.concatenate([ta, np.full((4, ta.shape[1], 3), 255, np.uint8), bot], 0)
                frames.append(fr)
            mid = frames[len(frames) // 2]
            cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(mid, cv2.COLOR_RGB2BGR))
            # seed check sheet: first/middle/last frame of both rollouts at higher res (for the faces review)
            sheet = np.concatenate([np.concatenate([small(p1)[t] for t in (0, T // 2, T - 1)], 1),
                                    np.concatenate([small(p2)[t] for t in (0, T // 2, T - 1)], 1)], 0)
            cv2.imwrite(str(out / f"{name}_faces.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            vid = np.stack(frames * 3)
            hh, ww = vid.shape[1:3]
            hh2, ww2 = hh - hh % 2, ww - ww % 2
            p = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ww2}x{hh2}",
                                  "-r", "4", "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                                  str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
            p.stdin.write(np.ascontiguousarray(vid[:, :hh2, :ww2]).tobytes()); p.stdin.close(); p.wait()
            print(f"[cpv] {name} r_old {rec['r_old']} cut {rec['cut_in_run1']} r_new {rec['r_new']} "
                  f"share {rec['misaligned_share']} moved {rec['tiles_moved']}", flush=True)
with open(out / "pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"[cpv] DONE {len(rows)} pairs -> {out}", flush=True)

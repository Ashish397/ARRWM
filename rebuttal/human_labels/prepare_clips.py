#!/usr/bin/env python3
"""Stage 2: fetch video, cut 60 s clips on the motion-chunk grid, drop clips with faces.

Candidates from meta/candidates.json are taken in rank order (2 at a time) until every city
has its FINAL_QUOTA (select_segments.py) of accepted clips:
  0. face check first: copy only the playlist segments overlapping the window and run the YuNet
     face detector at 2 fps over [t0-1, t1+1] (score >= FACE_THR, any size); any hit -> the
     candidate is excluded, its raw files deleted, reason logged in meta/face_excluded.json;
  1. otherwise copy the ride's front-camera playlist segments from the stream start up to the segment
     that covers t1 (+1 spare) from Isambard into raw/<part>__<ride>/ and write a truncated
     local playlist (decoding from the stream start keeps frame indices identical to
     motion.npy, which ffmpeg-decoded the full playlist at fps=20 and dropped frame 0);
  2. cut frames [F, F+1200) of the fps=20 stream, F = chunk_start_frame(k0) = 12*k0+12 (the
     real motion.npy grid, see chunk_start_frame) -> H.264 mp4, 20 fps, native 1024x576, so
     clip frame f belongs to motion chunk k0 + f//12 (clip second t -> chunk k0 + floor(t/0.6));
Accepted clips are renamed in a seeded shuffled order (clip_001..) and listed in
clips/manifest.csv (sensor summary columns; never shown by the labelling page).
"""
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
META, RAW, CLIPS = HERE / "meta", HERE / "raw", HERE / "clips"
REMOTE = "as1748.u6ye@u6ye.aip2.isambard"
RROOT = "/projects/u6ye/fbots/frodobots_raw/frodobots_data"
SEG = 100
FACE_THR = 0.6
SEED = 20261024
NICE = ["nice", "-n", "15"]


def playlist(part, ride):
    p = next((META / part / ride / "recordings").glob("*uid_s_1000*video*.m3u8"))
    segs, dur = [], None
    for line in p.read_text().splitlines():
        if line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line and not line.startswith("#"):
            segs.append((line, dur))
    return p, segs


def _get(part, ride, names, dst):
    dst.mkdir(parents=True, exist_ok=True)
    missing = [n for n in names if not (dst / n).exists()]
    if missing:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPersist=600",
               "-o", f"ControlPath={Path.home()}/.ssh/cm-%C", REMOTE,
               f"cd {RROOT}/{part}/{ride}/recordings && tar cf - " + " ".join(missing)]
        for attempt in range(5):                    # the login node sometimes refuses a connection
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0:
                break
            time.sleep(5 + 10 * attempt)
        else:
            raise RuntimeError(f"ssh failed: {r.stderr.decode()[-300:]}")
        subprocess.run(["tar", "xf", "-", "-C", str(dst)], input=r.stdout, check=True)


def _write_m3u8(p, need, out):
    hdr = [l for l in p.read_text().splitlines() if l.startswith("#") and not l.startswith(("#EXTINF", "#EXT-X-ENDLIST"))]
    body = []
    for n, d in need:
        body += [f"#EXTINF:{d:.6f},", n]
    out.write_text("\n".join(hdr + body + ["#EXT-X-ENDLIST", ""]))
    return out


def fetch(c, overlap_only=False):
    """overlap_only: just the segments overlapping [t0-1, t1+1] (for the face check), returning
    (playlist, offset of t0 inside it). Otherwise all segments from the stream start to t1 (+1)."""
    part, ride = c["part"], c["ride"]
    p, segs = playlist(part, ride)
    starts = np.concatenate([[0], np.cumsum([d for _, d in segs])])
    dst = RAW / f"{part}__{ride}"
    if overlap_only:
        idx = [i for i in range(len(segs)) if starts[i + 1] > c["t0"] - 1 and starts[i] < c["t1"] + 1]
        need = [segs[i] for i in idx]
        _get(part, ride, [n for n, _ in need], dst)
        return _write_m3u8(p, need, dst / "overlap.m3u8"), c["t0"] - starts[idx[0]], dst
    j = int(np.searchsorted(starts, c["t1"] + 2.0)) + 1          # +1 spare segment
    need = segs[:min(j + 1, len(segs))]
    _get(part, ride, [n for n, _ in need], dst)
    return _write_m3u8(p, need, dst / "local.m3u8"), dst


def chunk_start_frame(k):
    """First fps=20 frame of motion.npy chunk k. pre_encode_motion.py reads 48-frame blocks and
    drops frame 0, so block 0 gives chunks 0-2 = frames [1,37) and discards frames 37-47; every
    later block of 48 gives 4 chunks. Hence chunk k >= 3 covers frames [12k+12, 12k+24), not
    [1+12k, 13+12k). Confirmed on the clips: frame-difference energy vs |motion| peaks at an
    11-frame shift from the [1+12k) grid (meta/alignment_check.json)."""
    return 1 + 12 * k if k < 3 else 12 * k + 12


def cut(m3u8, k0, out):
    s = chunk_start_frame(k0)
    e = s + 12 * SEG
    cmd = NICE + ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(m3u8), "-an", "-sn", "-dn",
                  "-vf", f"fps=20,trim=start_frame={s}:end_frame={e},setpts=PTS-STARTPTS",
                  "-r", "20", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-g", "20",
                  "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True, check=True).stdout.strip())
    return n


def faces(m3u8, off, det):
    """YuNet on the window [off-1, off+61] s of the playlist at 2 fps (input seek)."""
    w, h = 1024, 576
    cmd = NICE + ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0, off - 1):.3f}", "-i", str(m3u8),
                  "-t", "62", "-an", "-vf", f"fps=2,scale={w}:{h},format=bgr24", "-threads", "2",
                  "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    hits = []
    det.setInputSize((w, h))
    for i, im in enumerate(fr):
        _, r = det.detect(np.ascontiguousarray(im))
        if r is not None:
            for row in r:
                hits.append(dict(t=round(i / 2 - 1, 1), score=round(float(row[-1]), 3), box=[int(v) for v in row[:4]]))
    return hits, len(fr)


def process(c, det):
    """-> (status dict, accepted?)"""
    m3u8o, off, dst = fetch(c, overlap_only=True)
    hits, nfr = faces(m3u8o, off, det)
    if hits:
        shutil.rmtree(dst)
        return dict(status="face", k0=c["k0"], frames_checked=nfr, n_hits=len(hits),
                    max_score=max(h["score"] for h in hits), times=sorted({h["t"] for h in hits})[:30])
    m3u8, dst = fetch(c)
    out = CLIPS / "_tmp" / f"{c['part']}__{c['ride']}.mp4"
    n = cut(m3u8, c["k0"], out)
    if n != 12 * SEG:
        out.unlink(missing_ok=True)
        return dict(status="short", k0=c["k0"], frames=n)
    return dict(status="ok", k0=c["k0"], frames_checked=nfr)


def main():
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, str(HERE))
    from select_segments import FINAL_QUOTA
    cv2.setNumThreads(1)
    cands = json.loads((META / "candidates.json").read_text())
    (CLIPS / "_tmp").mkdir(parents=True, exist_ok=True)
    log_p = META / "prepare_log.json"
    log = json.loads(log_p.read_text()) if log_p.exists() else {}
    log = {r: v for r, v in log.items() if any(c["ride"] == r and c["k0"] == v.get("k0") for c in cands)}
    have = lambda city: sum(1 for c in cands if c["city"] == city and log.get(c["ride"], {}).get("status") == "ok")
    dets = [cv2.FaceDetectorYN.create(str(META / "models/face_detection_yunet_2023mar.onnx"), "", (1024, 576), FACE_THR)
            for _ in range(2)]
    def run(c, slot):
        try:
            return c, process(c, dets[slot])
        except Exception as e:
            return c, dict(status="error", k0=c["k0"], err=str(e)[:300])

    import concurrent.futures as cf
    total = sum(FINAL_QUOTA.values())
    # pass 1: per-city quotas; pass 2 (if a city ran out of face-free candidates): fill the
    # remaining slots from any city, still in rank order
    for quota in (FINAL_QUOTA, {k: total for k in FINAL_QUOTA}):
        todo = [c for c in cands if c["ride"] not in log]
        inflight = {}
        n_ok = lambda: sum(have(k) for k in FINAL_QUOTA)
        with ThreadPoolExecutor(2) as ex:
            free = [0, 1]
            while todo or inflight:
                while free and n_ok() + len(inflight) < total:
                    # first candidate (rank order) whose city still needs clips, counting in-flight
                    # ones; a city full only because of in-flight work keeps its candidates
                    pend = lambda city: sum(1 for x in inflight.values() if x["city"] == city)
                    todo = [c for c in todo if have(c["city"]) < quota[c["city"]]]
                    nxt = next((c for c in todo if have(c["city"]) + pend(c["city"]) < quota[c["city"]]), None)
                    if nxt is None:
                        break
                    todo.remove(nxt)
                    slot = free.pop()
                    inflight[ex.submit(run, nxt, slot)] = dict(nxt, slot=slot)
                if not inflight:
                    break
                done, _ = cf.wait(list(inflight), return_when=cf.FIRST_COMPLETED)
                for f in done:
                    info = inflight.pop(f); free.append(info["slot"])
                    c, st = f.result()
                    log[c["ride"]] = st
                    log_p.write_text(json.dumps(log, indent=1))
                    print(f"{time.strftime('%H:%M:%S')} {c['rank']:3d} {c['city']:10s} {c['ride']} {st['status']} "
                          f"{ {k: have(k) for k in FINAL_QUOTA} }", flush=True)
        if n_ok() >= total:
            break
    (META / "face_excluded.json").write_text(json.dumps(
        {r: v for r, v in log.items() if v["status"] == "face"}, indent=1))
    acc = [c for c in cands if log.get(c["ride"], {}).get("status") == "ok"]
    for c in acc:                                   # (re)cut any accepted clip whose file is missing
        out = CLIPS / "_tmp" / f"{c['part']}__{c['ride']}.mp4"
        if not out.exists():
            m3u8, _ = fetch(c)
            assert cut(m3u8, c["k0"], out) == 12 * SEG, c["ride"]

    # blind order: shuffle accepted clips with a fixed seed, name clip_001..
    acc = sorted(acc, key=lambda c: c["rank"])
    order = list(range(len(acc)))
    random.Random(SEED).shuffle(order)
    tmp = CLIPS / "_tmp"
    # sensor summary on the real chunk grid (candidates.json counts used timebase.py's grid)
    from select_segments import CATS, TURN_SIGN, chunk_cats
    from compare_labels import time_windows
    summ = {}
    for c in acc:
        z = np.load(HERE.parent / "analysis/data/sensors" / f"{c['part']}__{c['ride']}.npz")
        w = time_windows(z, c["n_motion"])
        rpm = w["rpm"][c["k0"]:c["k0"] + SEG]
        fwd = rpm.mean(1)
        turn = TURN_SIGN * 0.5 * ((rpm[:, 0] + rpm[:, 2]) - (rpm[:, 1] + rpm[:, 3]))
        cnt = chunk_cats(np.nan_to_num(fwd), np.nan_to_num(turn)).sum(0)
        summ[c["ride"]] = dict(**{f"n_{k}": int(v) for k, v in zip(CATS, cnt)},
                               wheel_fwd_mean=round(float(np.nanmean(fwd)), 1),
                               wheel_fwd_min=round(float(np.nanmin(fwd)), 1),
                               wheel_turn_absmean=round(float(np.nanmean(np.abs(turn))), 1),
                               cmd_lin_mean=round(float(np.nanmean(w["linear"][c["k0"]:c["k0"] + SEG])), 3),
                               cmd_ang_absmean=round(float(np.nanmean(np.abs(w["angular"][c["k0"]:c["k0"] + SEG]))), 3))
    for old in CLIPS.glob("clip_*.mp4"):
        old.unlink()
    rows = []
    for j, i in enumerate(order):
        c = acc[i]
        cid = f"clip_{j + 1:03d}"
        src = tmp / f"{c['part']}__{c['ride']}.mp4"
        os.link(src, CLIPS / f"{cid}.mp4")          # hard link; _tmp/ keeps the ride-named copy
        rows.append(dict(clip=cid, part=c["part"], ride=c["ride"], city=c["city"],
                         lat=round(c["lat"], 5), lon=round(c["lon"], 5),
                         gps_cluster=f"{round(c['lat'] * 2) / 2:+.1f},{round(c['lon'] * 2) / 2:+.1f}",
                         start_chunk=c["k0"], n_chunks=SEG, start_frame=chunk_start_frame(c["k0"]),
                         start_s=chunk_start_frame(c["k0"]) / 20, end_s=(chunk_start_frame(c["k0"]) + 12 * SEG) / 20, select_rank=c["rank"],
                         **summ[c["ride"]]))
    with open(CLIPS / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (CLIPS / "clips.json").write_text(json.dumps([r["clip"] for r in rows]))
    print("kept", len(rows), "face-excluded", sum(v["status"] == "face" for v in log.values()))


if __name__ == "__main__":
    main()

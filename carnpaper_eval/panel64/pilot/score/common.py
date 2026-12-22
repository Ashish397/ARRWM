"""Shared video reading for the automatic scorer.
Every video is put on the same footing: leading real frames cut (clock starts at the first generated frame),
sampled at FPS frames per second, centre-cropped to 832:480 aspect and resized to 832x480."""
import cv2, numpy as np, subprocess, json

W, H = 832, 480
FPS = 4.0
# leading real frames in each model's output (verified 2026-12-21: ours 36, minWM 13, LingBot/ABot/MG3/DreamX 1, SANA/Yume 0)
LEAD = {"ours": 36, "minwm": 13, "lingbot": 1, "abot": 1, "mg3": 1, "dreamx": 1, "sana": 0, "yume": 0,
        "abl_gauss": 36, "abl_notn": 36, "abl_nocarn": 36, "abl_mseode": 36, "real": 0}

def probe(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate,nb_frames",
                        "-of", "json", path], capture_output=True, text=True).stdout
    s = json.loads(o)["streams"][0]; a, b = s["r_frame_rate"].split("/")
    return float(a) / float(b), int(s.get("nb_frames", 0) or 0)

def fit(img):
    h, w = img.shape[:2]; r = W / H
    if w / h > r: nw = int(round(h * r)); x0 = (w - nw) // 2; img = img[:, x0:x0 + nw]
    else:          nh = int(round(w / r)); y0 = (h - nh) // 2; img = img[y0:y0 + nh]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

def frames(path, lead=0, fps=FPS, max_s=60.0, pair=False):
    """Yield (t_seconds, rgb uint8 HxWx3[, next native frame]) at `fps`, t=0 at the first generated frame."""
    vfps, n = probe(path); cap = cv2.VideoCapture(path); i = 0; want = 0; prev = None; pend = None
    while True:
        ok, f = cap.read()
        if not ok: break
        if pend is not None:
            yield pend[0], pend[1], fit(f)[:, :, ::-1].copy(); pend = None
        k = i - lead; i += 1
        if k < 0: continue
        t = k / vfps
        if t > max_s + 1e-6: break
        if t + 1e-9 >= want / fps:
            rgb = fit(f)[:, :, ::-1].copy(); want += 1
            if pair: pend = (t, rgb)
            else: yield t, rgb
    cap.release()

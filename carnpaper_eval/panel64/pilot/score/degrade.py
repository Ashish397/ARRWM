"""Positive controls: a real video with one known failure added from ONSET seconds on, ramping to full strength over RAMP seconds.
usage: python degrade.py <real.mp4> <kind> <out.mp4> [other_real.mp4 for 'cut']   kinds: blur desat dark smear cut freeze none
Output: 16 fps, 832x480, 60 s."""
import sys, cv2, numpy as np, subprocess
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import fit, W, H, probe
ONSET, RAMP, FPS, DUR = 20.0, 20.0, 16, 60.0
src, kind, out = sys.argv[1:4]; other = sys.argv[4] if len(sys.argv) > 4 else None

def read(p):
    """frames resampled to FPS (nearest earlier source frame), first DUR seconds"""
    vf, _ = probe(p); cap = cv2.VideoCapture(p); fr = []; i = 0
    while len(fr) < int(DUR * FPS):
        ok, f = cap.read()
        if not ok: break
        while len(fr) < int(DUR * FPS) and len(fr) / FPS <= i / vf + 1e-9: fr.append(fit(f))
        i += 1
    return fr
F = read(src); O = read(other) if other else None
rng = np.random.default_rng(0)
noise = cv2.GaussianBlur(rng.standard_normal((H, W, 2)).astype(np.float32), (0, 0), 12) * 12   # smooth displacement field
gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                      "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for i, f in enumerate(F):
    t = i / FPS; s = float(np.clip((t - ONSET) / RAMP, 0, 1)); g = f
    if s > 0:
        if kind == "blur": g = cv2.GaussianBlur(f, (0, 0), 0.01 + 3.0 * s)
        elif kind == "desat":
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32); hsv[..., 1] *= 1 - 0.7 * s
            g = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        elif kind == "dark": g = (f.astype(np.float32) * (1 - 0.5 * s)).astype(np.uint8)
        elif kind == "smear":   # melting: texture flattened and warped by a slowly changing displacement field
            k = 1 + 2 * int(4 * s); flat = cv2.medianBlur(f, k if k % 2 else k + 1)
            d = (noise * s * (1 + 0.3 * np.sin(t))).astype(np.float32); g = cv2.remap(flat, (gx + d[..., 0]).astype(np.float32), (gy + d[..., 1]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        elif kind == "cut": g = O[min(i, len(O) - 1)]        # different (real) scene from ONSET on, no ramp
        elif kind == "freeze": g = F[int(ONSET * FPS)]
    p.stdin.write(np.ascontiguousarray(g).tobytes())
p.stdin.close(); p.wait(); print("DEGRADED", kind, out, len(F), "frames")

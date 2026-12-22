"""Per-frame CPU measures. usage: python cpu_measures.py <video> <model key> <out.csv> [max_s]
Columns: t, hf1, hf2 (mean |Laplacian-of-Gaussian| of luminance at sigma 1 and 2 = fine and mid detail),
L (mean lightness), Lsd (contrast = std of lightness), chroma (mean saturation), a, b (colour cast), edge (Canny edge fraction)."""
import sys, cv2, numpy as np, csv
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import frames, LEAD

def measures(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100 / 255); a = lab[..., 1] - 128; b = lab[..., 2] - 128
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    hf = []
    for s in (1.0, 2.0):
        g = cv2.GaussianBlur(y, (0, 0), s); hf.append(float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean() * s * s))
    e = cv2.Canny((y * 255).astype(np.uint8), 100, 200)
    return dict(hf1=hf[0], hf2=hf[1], L=float(L.mean()), Lsd=float(L.std()), chroma=float(np.sqrt(a * a + b * b).mean()),
                a=float(a.mean()), b=float(b.mean()), edge=float((e > 0).mean()))

if __name__ == "__main__":
    v, key, out = sys.argv[1:4]; ms = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
    rows = [dict(t=round(t, 3), **measures(f)) for t, f in frames(v, LEAD[key], max_s=ms)]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"CPU_MEASURES {out} n={len(rows)}")

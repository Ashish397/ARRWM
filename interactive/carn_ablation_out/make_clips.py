"""Side-by-side comparison clips + contact sheets for the CARN commit ablation."""
import subprocess
import sys
from pathlib import Path

OUT = Path("/home/ashish/ARRWM/interactive/carn_ablation_out")
SEEDS = ["a00", "b40", "m33", "u37"]
A, B = "base_carnON", "nocommit_carnOFF"
LA = "A: base ckpt, CARN commit ON"
LB = "B: no_commit ckpt, CARN OFF"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def label(txt):
    return (f"drawtext=fontfile={FONT}:text='{txt}':x=8:y=6:fontsize=20:"
            f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=5")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode:
        print("FAIL:", p.stderr.decode()[:400])
    return p.returncode == 0


made = []
for s in SEEDS:
    a, b = OUT / s / A / "rollout.mp4", OUT / s / B / "rollout.mp4"
    if not (a.is_file() and b.is_file()):
        print(f"skip {s}: missing rollout")
        continue
    dst = OUT / f"compare_{s}.mp4"
    ok = run(["ffmpeg", "-v", "error", "-y", "-i", str(a), "-i", str(b),
              "-filter_complex",
              f"[0:v]{label(LA)}[l];[1:v]{label(LB)}[r];[l][r]hstack=inputs=2",
              "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
              "-pix_fmt", "yuv420p", str(dst)])
    if ok:
        made.append(dst)
        print("wrote", dst)
    # contact sheet: every 48th frame of the side-by-side
    run(["ffmpeg", "-v", "error", "-y", "-i", str(dst), "-vf",
         r"select='not(mod(n\,48))',scale=640:-1,tile=1x8",
         "-frames:v", "1", str(OUT / f"compare_{s}_contact.png")])

if made:
    lst = OUT / "_concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in made))
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", str(OUT / "compare_all4.mp4")])
    lst.unlink(missing_ok=True)
    print("wrote", OUT / "compare_all4.mp4")

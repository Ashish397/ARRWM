#!/usr/bin/env python3
"""Action-source cost sentence (Related Work), frame-rate sentence (Setup), resolution sentence (App F.1)."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    pat = re.compile(r"\s+".join(re.escape(w) for w in old.split()))
    c = len(pat.findall(T)); assert c == count, (c, old[:90]); T = pat.sub(lambda m: new, T); n += 1
R("""point displacements, without explicitly estimating camera pose, depth, or calibration.""",
  """point displacements, without explicitly estimating camera pose, depth, or calibration. Our actions come directly from tracked motion at negligible cost, whereas pose-derived actions require per-video camera estimation, which fails on some dynamic or low-texture footage (as Pi3X does on some rollouts here), and latent-action models require training a separate model. We do not claim that one action source gives better control than another.""")
R("""Our model generates video at $16$ FPS, so each generated $12$-frame chunk spans $0.75$\\,s and six seconds is eight chunks.""",
  """Actions are measured as displacement per frame; our model's $16$ FPS output rate is a playback setting and does not change per-frame motion. Each generated $12$-frame chunk spans $0.75$\\,s, and six seconds is eight chunks.""")
R("""Each model is evaluated at its native output resolution; no shared resizing is applied before the CoTracker--PCA controllability readout.""",
  """Each model is evaluated at its native output resolution; no shared resizing is applied before the CoTracker--PCA controllability readout. The no-op readout resizes every rollout to a common $832\\times448$. Rescoring seven models (Default, Batch64, minWM, LingBot~v2, and turn-matched Matrix-Game~3.0, Astra and WorldCam) after resizing to $832\\times480$ and resampling to $16$ FPS changes control failure by at most $0.8$ points for six of them; turn-matched WorldCam rises from $31.2\\%$ to $38.8\\%$.""")
open(P, "w").write(T); print("applied", n)

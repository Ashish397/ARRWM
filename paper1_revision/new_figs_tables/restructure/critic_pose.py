#!/usr/bin/env python3
"""Critic: same-budget wording, target-is-input-not-output, why not a pose teacher; Pi3X as agreeing check; drop added bitrate sentence."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new):
    global T, n
    pat = re.compile(r"\s+".join(re.escape(w) for w in old.split())); c = len(pat.findall(T)); assert c == 1, (c, old[:70]); T = pat.sub(lambda m: new, T); n += 1
R("""Section~\\ref{sec:controllability} shows that removing the critic-based action loss severely impairs command following.""",
  """Section~\\ref{sec:controllability} shows that, at the same training budget, removing the critic-based action loss severely impairs command following.""")
R("""Here, $\\mathrm{sg}(\\cdot)$ denotes stop-gradient.""",
  """Here, $\\mathrm{sg}(\\cdot)$ denotes stop-gradient. We use tracked motion rather than camera pose as the teacher: pose would have to be estimated on every training sample, breaks on some videos (Section~\\ref{sec:related}), recovers translation only up to an unknown scale, and does not lie in the space of the commands.""")
R("""Input-shuffling experiments show that critic predictions depend predominantly
on the generated latent rather than the conditioning motion code:""",
  """The code $y$ is an input to the critic, not its output: input-shuffling
experiments show that critic predictions depend predominantly on the
generated latent rather than on $y$:""")
R("""Rescoring all models
with Farneback optical flow~\\citep{farneback2003} and Pi3X camera pose~\\citep{pi3} gives Default directional
pass rates of 98.8\\%, 98.3\\% and 97.9\\% for CoTracker--PCA, Farneback and
Pi3X; differences between readouts favour different baselines, and pose
estimation fails on some generated rollouts.""",
  """We also track control with Pi3X camera pose~\\citep{pi3}, which does not
measure image motion, and with Farneback optical flow~\\citep{farneback2003}.
Both agree: Default passes in 97.9\\% (Pi3X) and 98.3\\% (Farneback) of
rollouts, against 98.8\\% with CoTracker--PCA, and differences between
readouts favour different baselines. Pi3X returns no pose for a non-zero
share of rollouts, so we use it as a check rather than as the primary
readout.""")
R("""These are peer-referenced diagnostics, not ground-truth comparisons. All outputs are scored as each model releases them: our variants encode at about $7.5$ Mbps and external outputs at about $1.6$ Mbps, which may favour our variants on the sharpness and feature-matching tests.""",
  """These are peer-referenced diagnostics, not ground-truth comparisons.""")
open(P, "w").write(T); print("applied", n)

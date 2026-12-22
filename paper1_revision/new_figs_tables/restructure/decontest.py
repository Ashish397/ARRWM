#!/usr/bin/env python3
"""Stop framing as a contest: abstract opening, 4.4 as context (significance -> appendix), limitations scope line, small fixes."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    pat = re.compile(r"\s+".join(re.escape(w) for w in old.split()))
    c = len(pat.findall(T)); assert c == count, (c, old[:90]); T = pat.sub(lambda m: new, T); n += 1
def grab(a, b):
    pat_a = re.compile(r"\s+".join(re.escape(w) for w in a.split())); m = pat_a.search(T)
    pat_b = re.compile(r"\s+".join(re.escape(w) for w in b.split())); mb = pat_b.search(T, m.start())
    return m.start(), mb.end()
# 1 abstract opening
R("""Synchronised action annotations are scarce, and existing approaches rely on instrumented platforms, manual annotation, game or simulated data, or latent actions that lack grounding. We show that unlabelled video suffices.""",
  """Synchronised action annotations are scarce outside instrumented platforms, games and simulators, so most real-world footage has none. We show that unlabelled video suffices.""")
R("""video with only ${\\sim}55$ minutes of sustained reverse motion""", """video with only an estimated ${\\sim}55$ minutes of sustained reverse motion""")
R("""sustained reverse windows (${\\sim}55$ minutes), found by their recovered throttle coordinate rather than by telemetry or commands.""",
  """sustained reverse windows (an estimated ${\\sim}55$ minutes), found by their recovered throttle coordinate rather than by telemetry or commands.""")
# 2 Section 4.4: context, not contest; move significance + threshold sensitivity to appendix
i, j = grab("The combined evaluation places our model among public world models", "to the treatment of near-static rollouts for models prone to stasis.")
old44 = T[i:j]
T = T[:i] + r"""Table~\ref{tab:quality_all} places our model among public world models
trained with action or camera-trajectory labels. These differ in training
data, domain and control interface, and only our model is trained on rover
video, so the table locates a label-free model relative to current systems;
it does not rank forms of supervision. Default passes the control test and all
five quality tests in $57.1\%$ of rollouts; the public models range from
$2.1\%$ to $56.7\%$. Confidence intervals and the sensitivity of these rates
to each threshold are given in Appendix~\ref{app:uncertainty}, and per-rollout
failure profiles in Appendix~\ref{app:failure_profiles}.""" + T[j:]; n += 1
k = old44.index("Across 21 settings")
sens = old44[k:].strip()
R("""This uncertainty analysis conditions on the trained checkpoints""", "\\paragraph{Threshold sensitivity.}\n" + sens + "\n\nThis uncertainty analysis conditions on the trained checkpoints")
# 3 limitations
R("""We have not compared PCA-derived, pose-derived, latent, and recorded-action supervision under matched training conditions.""",
  """Our claim is that action labels are not required; which action source is best for a given platform is a separate question that this work does not address.""")
# 4 small fixes
R("""We compare directly against minWM, WorldCam, Astra,""", """We evaluate alongside minWM, WorldCam, Astra,""")
R("""not a new matched comparison against \\texttt{v2}.""", """not rescored under the family-balanced reference.""")
R("""used by the released descriptor pack.""", """stored with the released reference descriptors.""")
R("""We release tables of per-input $d_{\\mathrm{blur}}$ values""", """We release tables of per-input sharpness-loss values""")
R("""These are peer-referenced diagnostics, not ground-truth comparisons.""",
  """These are peer-referenced diagnostics, not ground-truth comparisons. All outputs are scored as each model releases them: our variants encode at about $7.5$ Mbps and external outputs at about $1.6$ Mbps, which may favour our variants on the sharpness and feature-matching tests.""")
assert "paragraph{Threshold sensitivity.}" in T and T.count("Across 21 settings") == 1
open(P, "w").write(T); print("applied", n)

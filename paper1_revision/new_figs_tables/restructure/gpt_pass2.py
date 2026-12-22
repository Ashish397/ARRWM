#!/usr/bin/env python3
"""Second GPT pass (user: do everything except bitrate, turn calibration, No Critic conjuration rescoring, split check)."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read()
def pat(s): return re.compile(r"\s+".join(re.escape(w) for w in s.split()))
def R(old, new):
    global T
    p = pat(old); c = len(p.findall(T)); assert c == 1, (c, old[:70]); T = p.sub(lambda m: new, T)
def cut(a, b, new):
    global T
    m = pat(a).search(T); assert m, a[:60]; mb = pat(b).search(T, m.start()); assert mb, b[:60]
    T = T[:m.start()] + new + T[mb.end():]

# 2 abstract ending
cut("Because action-forced rollouts have no paired ground-truth continuation, we evaluate",
    "unlabelled real-world video can be used to train world models.",
r"""We evaluate action-forced rollouts with targeted control and quality
diagnostics, alongside eight released world models on held-out rover
footage. Ultimately, our results show that an interpretable control interface
and supervision of realised egomotion can both be recovered from unlabelled
real-world video.""")
# 3 intro
R("""Tellingly, even high-performing systems retreat from messy data when they can: \\citet{relic} abandons real world walking and drone data for unreal engine generated data, because real world data is dominated by forward motion and motion entangled across different dimensions.""",
  """Real-world video adds further difficulty: its motion is dominated by forward travel and entangled across dimensions, which led \\citet{relic} to train on Unreal Engine data rather than real walking and drone footage.""")
cut("\\item To evaluate action-forced rollouts, which have no paired reference",
    "These complement, rather than replace, conventional video metrics.",
r"""\item We evaluate the recovered controls through counterfactual action
forcing, independent motion readouts and targeted quality diagnostics,
demonstrating directional control, command scaling, simultaneous
throttle--yaw control and stationarity.""")
# 12 related work
R("""whereas tracked
motion yields an action for every window.""", """whereas tracking yielded a valid readout for every evaluated rollout.""")
# 5 flow loss
R("""\\left\\|v_\\theta(x_t,t,c)-(x_1-x_0)\\right\\|_2^2""", """\\left\\|v_\\theta(x_t,t,c,a)-(x_1-x_0)\\right\\|_2^2""")
# 4 critic pose sentence
R("""The teacher reads the same coordinates from generated video as from training video, so no camera-pose teacher is needed; pose would have to be estimated on every training sample, breaks on some videos (Section~\\ref{sec:related}), and recovers translation only up to scale.""",
  """The teacher measures the same motion coordinates used to condition the generator, without reconstructing explicit camera trajectories.""")
# 6 critic target sentence
R("""which $a=y_{1:2}$ was obtained; the critic is therefore also conditioned on its
own regression target, although the shuffling test shows that this input has
little influence on its predictions.""", """which $a=y_{1:2}$ was obtained. The critic remains fixed during this update:
the loss pushes the generator to produce motion matching $y$, rather than
training the critic to reproduce its input.""")
# 7 composition wording + resolution result
R("""\\paragraph{Backward composition distinguishes the models.}""", """\\paragraph{Control under compound commands.}""")
R("""added, showing that backward, backward-left, and backward-right are
not represented compositionally.""", """added, so they do not reliably retain backward motion when steering is
commanded at the same time.""")
R("""Pi3X returns no pose for some rollouts, so it serves as a check rather than the primary readout.""",
  """Pi3X returns no pose for some rollouts, so it serves as a check rather than the primary readout. Rescoring seven models at a common resolution and frame rate changes control failure by at most $0.8$ points for six of them, with WorldCam the exception ($31.2\\%$ to $38.8\\%$; Appendix~\\ref{app:action_forcing_details}).""")
# 12 coverage wording
R("""Response strength thus depends on the coverage of
the observed motion distribution, whereas""", """Response strength is consistent with the observed motion coverage, whereas""")
# 9 combined evaluation
cut("Table~\\ref{tab:quality_all} places our model among public world models",
    "failure profiles in Appendix~\\ref{app:failure_profiles}.",
r"""Table~\ref{tab:quality_all} places our model alongside released world models
that differ in training data, domain and control interface. The comparison
therefore contextualises the performance of our label-free model rather than
ranking forms of action supervision. Default achieves a joint pass rate of
$57.1\%$, comparable to minWM ($56.7\%$) under context-level bootstrap
uncertainty; its lead over Matrix-Game~3.0 is also not statistically
significant. Across 21 threshold settings, Default's joint pass rate stays
within 54--59\%, while minWM's ranges over 38--68\% as the near-stasis
threshold varies. Confidence intervals, threshold sensitivity and per-rollout
failure profiles are given in Appendices~\ref{app:uncertainty}
and~\ref{app:failure_profiles}.""")
# 12 conclusion
R("""its robustness in
(rare) scenes dominated""", """its robustness in scenes dominated""")
R("""As a final takeaway, we wish to highlight that controllable world models can
be trained from video without recorded action labels.""", """Controllable world models can be trained from video without recorded action labels.""")
open(P, "w").write(T); print("ok")

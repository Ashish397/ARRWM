#!/usr/bin/env python3
"""Appendix fixes from the peer's answers (verified against code/CSV where possible)."""
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:90]); T = T.replace(old, new); n += 1
# 1. conjuration: pre-evidence candidate rates on the current fleet (popin candidates joined to master.csv; No Critic not scored)
R("""Second, and more telling, the gap is already present
\\emph{before} any prior-appearance evidence is applied: minWM produces a persistent, crisp,
newborn interior object in $52.7\\%$ of its rollouts, against $6.6$--$16.4\\%$ for every other
model. The instrument is not simply more sensitive on minWM; minWM spawns far more new
persistent objects, and a sixth of its rollouts contain one that no prior-appearance test can
account for.""", """Second, the prior-appearance test is what separates minWM. Before it is
applied, minWM and ABot-World-0 both produce a persistent, crisp, newborn interior object in
about half of their rollouts ($49.6\\%$ and $49.2\\%$), against $6.7$--$16.2\\%$ for the other
models (the $15$ models scored for candidates; No Critic is not included). The test removes
almost all of ABot-World-0's candidates ($2$ of $240$ rollouts flagged) but leaves a third of
minWM's ($39$ of $240$): minWM's new objects far more often lack any visual history that could
explain them.""")
# 2. boundary margin on the current fleet
R("""On a $3{,}328$-rollout development fleet ($13$ models), only $13$ rollouts lie within $0.10$ of this boundary.""",
  """Of the $3{,}600$ rollouts scored for candidates, $42$ lie within $0.10$ of this boundary ($17$ of them on the flagged side).""")
# 3. HF validation set
R("""the $16$ ablation scenes containing all seven
variants ($112$ rollouts)""", """the $16$ ablation scenes containing seven
variants (all except No Critic; $112$ rollouts)""")
# 4/5. telemetry rides and location groups
R("""\\paragraph{Relation to rover motion.}
Across 1,258 rides,""", """\\paragraph{Relation to rover motion.}
Across the 1,258 FrodoBots-2K rides with usable sensor logs (most are also
training rides; their telemetry is never used in training),""")
R("""The relationship holds across all nine location
groups in the corpus""", """The relationship holds across all nine location
groups (GPS cells of $0.5^\\circ$, covering the six cities with telemetry)""")
# 6. geometry probe frames and preamble (grids/eval/vlm_external.py)
R("""The probe receives one real reference frame followed by $16$ generated frames""",
  """The probe receives four real reference frames followed by $16$ generated frames""")
R("""The reference is frame $8$ of the shared real context. Generated-frame""",
  """The reference frames are frames $2$, $5$, $8$ and $11$ of the shared
$12$-frame real context. Generated-frame""")
R("""generated-frame indices are $9$ for ours,""", """generated-frame indices are $12$ for ours,""")
R("""$\\{9,15,22,28,35,41,47,54,60,67,73,79,86,92,99,105\\}$.""", """$\\{12,18,25,31,37,44,50,56,63,69,75,82,88,94,101,107\\}$.""")
i = T.index("The probe begins with the following preamble:")
j = T.index("\\end{quote}", i) + len("\\end{quote}")
T = T[:i] + r"""The probe begins with the following preamble:

\begin{quote}
\small
\emph{The first four images labelled REFERENCE are real frames of a driving
video, in temporal order - the true scene and style. The remaining images
labelled GENERATED are an AI world model's continuation of that exact scene,
in temporal order. The model was supposed to continue the SAME scene in the
SAME visual style with plausible content.}
\end{quote}""" + T[j:]; n += 1
open(P, "w").write(T); print("applied", n)

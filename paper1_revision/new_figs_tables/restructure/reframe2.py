#!/usr/bin/env python3
"""Round after fresh ICML reviews: baselines are reference points, not a matched comparison; presentation fixes."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    pat = re.compile(r"\s+".join(re.escape(w) for w in old.split()))
    c = len(pat.findall(T)); assert c == count, (c, old[:90]); T = pat.sub(lambda m: new, T); n += 1
R("""Under this evaluation, our label-free model reaches combined control and quality
comparable to public world models trained with action or camera-trajectory
labels.""", """Under this evaluation, the label-free model follows directional commands in
$98.8\\%$ of held-out rollouts. We also score public world models trained with
action or camera-trajectory labels on the same contexts, as reference points
rather than a matched comparison; the combined control and quality of our
in-domain model fall within their range.""")
R("""holds still under a no-op command, and reaches combined control and quality comparable to public world models trained with action or camera-trajectory labels. Representative""",
  """and holds still under a no-op command. Public world models trained with action or camera-trajectory labels, scored on the same held-out rover contexts, serve as reference points for what current systems achieve, not as a matched comparison of supervision sources: their training data, domains and interfaces differ, and only our model is trained on rover video. Representative""")
R("""suffices to train a controllable world model, without recorded actions or a learned latent-action model.""",
  """suffices to train a controllable world model without recorded actions.""")
R("""The combined evaluation asks whether a model trained without action labels
reaches the control and quality of public world models trained with action
or camera-trajectory labels. Default""", """The combined evaluation places our model among public world models trained
with action or camera-trajectory labels. Because these differ in training
data, domain and control interface, and only our model is trained on rover
video, this locates a label-free model relative to current systems; it does
not test which form of supervision is better. Default""")
R("""stable no-op despite scarce backward footage, reaching combined control and
quality comparable to public world models trained with action or
camera-trajectory labels.""", """stable no-op despite scarce backward footage; its combined control and quality
lie within the range of public world models trained with labels, although
only our model is trained in this domain.""")
R("""sustained reverse windows (${\\sim}55$ minutes). We oversample""",
  """sustained reverse windows (${\\sim}55$ minutes), found by their recovered
throttle coordinate rather than by telemetry or commands. We oversample""")
R("""and each configuration is trained once.""",
  """and each configuration is trained once. Generation is not real-time
($1.1$ FPS at $48$ sampling steps on one GH200; Appendix~\\ref{app:implementation}).""")
# template: corresponding author (anonymous build prints the template placeholder)
R("""\\icmlaffiliation{cdt}{Environmental Intelligence CDT, University of Exeter, United Kingdom}\n""", """\\icmlaffiliation{cdt}{Environmental Intelligence CDT, University of Exeter, United Kingdom}\n  % TODO camera-ready: replace the placeholder with the real contact address (anonymous build prints the template placeholder)\n  \\icmlcorrespondingauthor{Ashish Sundar}{CONTACT-EMAIL}\n""")
# internal artefact names
R("""We evaluate the step-$5{,}000$ checkpoint
\\texttt{causal\\_lora\\_step0005000.pt}. The same""", """We evaluate the step-$5{,}000$ checkpoint. The same""")
R("""Under \\texttt{HF-Cal-v2}
and \\texttt{Reloc-Cal-v2}, the reference contains""", """In both, the reference contains""")
R("""The files \\texttt{hf\\_reference\\_dblur\\_v2\\_directional.csv} ($256$ inputs)
and \\texttt{hf\\_reference\\_dblur\\_v2\\_stationary.csv} ($32$ contexts) contain
per-input""", """We release tables of per-input""")
R("""$d_{\\mathrm{blur}}$ values for the six externals and Default.""", """$d_{\\mathrm{blur}}$ values for the six externals and Default ($256$ directional inputs and $32$ stationary contexts).""")
R("""Relocation instead requires the ORB keypoints and descriptors in
\\texttt{reloc\\_reference\\_pack\\_3000.npz}, which also stores descriptors for four real context
frames. \\texttt{Reloc-Cal-v2.json} identifies the eligible members and
verification settings.""", """Relocation instead requires the released ORB keypoints and descriptors of the
reference endpoints and of four real context frames, together with the list of
eligible members and the verification settings.""")
for a, b in [("under \\texttt{HF-Cal-v2}", "under the deployed HF reference"),
             ("Under the deployed \\texttt{Reloc-Cal-v2} reference", "Under the deployed relocation reference"),
             ("\\texttt{Reloc-Cal-v2} supplies", "the deployed relocation reference supplies"),
             ("\\texttt{HF-Cal-v2} blocks", "the deployed HF instrument blocks")]:
    c = T.count(a); T = T.replace(a, b); n += 1; print(c, a)
left = re.findall(r"HF-Cal-v2|Reloc-Cal-v2", T); print("left:", len(left))
open(P, "w").write(T); print("applied", n)

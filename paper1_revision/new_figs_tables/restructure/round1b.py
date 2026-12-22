#!/usr/bin/env python3
"""Round-1b edits from the clarity/consistency reviewer. Editing only."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:90]); T = T.replace(old, new); n += 1

# abstract evaluation list + unused abbreviation
R("controllable world models (WMs) are scarce.", "controllable world models are scarce.")
R("""introduce an evaluation of \\textit{controllability}, \\textit{plausibility},
\\textit{conjuring} (creating objects out of thin air) and
\\textit{geometric integrity}.""", """introduce an evaluation of \\textit{controllability}, \\textit{stationarity}
and five human-checked quality failures, including \\textit{conjuring}
(creating objects out of thin air) and geometric corruption.""")
# intro
R("Large video diffusion transformers have recently", "Large video diffusion transformers (DiTs) have recently")
R("the domain of videogames", "the domain of video games")
R("adapting Wan2.1 on a coherent $88$ hour subset composed of 11 cities from the larger $2000$ hour FrodoBots",
  "adapting Wan2.1 on a coherent $88$-hour subset composed of eleven cities from the larger $2{,}000$-hour FrodoBots")
R("""measures controllability, stationarity, geometric integrity, and plausibility, with each""",
  """measures controllability, stationarity, and five quality failures (style shift, geometric corruption, scene relocation, conjuration, and high-frequency degradation), with each""")
# 3.2 tracker name, indexing, pointer
R("""We run a
pretrained point tracker~\\cite{cotracker} on""", """We run a
pretrained point tracker, CoTracker~\\cite{cotracker}, on""")
R("""successive commands can be composed autoregressively (examples in
Appendix~\\ref{app:pca_components}).""", """successive commands can be composed autoregressively. Tracked examples
are shown in Appendix~\\ref{app:pca_components}.""")
R("""while the second captures yaw and
explains 20.2\\% (Figure~\\ref{fig:basis}a,b).""", """while the second captures yaw and
explains 20.2\\% (Figure~\\ref{fig:basis}a,b). We write $g_k$ for the $(k{+}1)$th
coordinate, so the control input is $a=(g_0,g_1)$.""")
# 3.3: c constant, tau
R("""\\mathcal{L}_{\\mathrm{crit}}
=
c\\left\\|""", """\\mathcal{L}_{\\mathrm{crit}}
=
\\tfrac{1}{16}\\left\\|""")
R("Here $c = 1/16$ and $W_c=", "Here $W_c=")
R("""It also receives the sampled flow timestep
$\\tau$, because""", """It also receives the sampled flow time
$\\tau$ (the $t$ of $x_t$), because""")
# 4 setup compass list spacing
R("""$\\uparrow$ (forward),$\\downarrow$ (back),$\\leftarrow$ (left),$\\rightarrow$ (right),$\\nearrow$ (forward right),$\\searrow$ (back right),$\\swarrow$ (back left),$\\nwarrow$ (forward left), giving""",
  """$\\uparrow$ (forward), $\\downarrow$ (back), $\\leftarrow$ (left), $\\rightarrow$ (right), $\\nearrow$ (forward right), $\\searrow$ (back right), $\\swarrow$ (back left), and $\\nwarrow$ (forward left), giving""")
# 4.2 define legitimacy early; Cohen's kappa; orphan sentence; repetition in 4.4
R("""Each instrument was chosen among candidates on the same annotations it is
reported on,""", """We call a rollout \\emph{legitimate} when it passes the control criterion and
all five quality tests. Each instrument was chosen among candidates on the
same annotations it is reported on,""")
R("rollouts ($\\kappa=0.40$).", "rollouts (Cohen's $\\kappa=0.40$).")
R("""but these gains accompany poor action following.""", """but these gains accompany poor action following. HF score distributions are
given in Appendix~\\ref{app:quality_results}.""")
R("""\nFull degradation analyses are reported in Appendix~\\ref{app:quality_results}.\n""", "\n")
R("""We call a rollout \\emph{legitimate} when it passes the control criterion and
all five quality tests. Default and minWM""", """Default and minWM""")
R(""" Its remaining failures are
spread across geometric corruption, relocation and HF degradation.""", "")
# Table 1 caption: Reloc-Cal-v2 jargon
R("""$^{*}$Scored with the deployed \\texttt{Reloc-Cal-v2} inlier count, so
the three labelled videos from the excluded wet-lens contexts are omitted.""",
"""$^{*}$Scored against the deployed relocation reference, so the three
labelled videos from the excluded wet-lens contexts are omitted. Agreement is
threshold-free AUC, except conjuration ($F_1$ at the deployed rule).""")
# Table 2 caption
R("""Each command has $30$ rollouts; All covers $240$.""", """Each command has $30$ rollouts (one rollout $\\approx3$ points); All covers $240$.""")
# Table 3 caption: spell out columns
R("""Failure rates (\\%) for the five quality tests and for control, and legitimacy""",
  """Failure rates (\\%) for the five quality tests (style shift, geometric corruption, scene relocation, conjuration, high-frequency degradation) and for control (Ctrl.), and legitimacy""")
# Fig 2 caption
R("""Settled throttle and steering responses of the ablation variants, measured
    by the CoTracker--PCA readout.""", """Settled throttle and steering responses of the ablation variants: realised
    CoTracker--PCA coordinate (squashed units) against the commanded
    coordinate, after discarding the first two generated chunks; bands show
    $\\pm1$ SEM (Appendix~\\ref{app:response_details}).""")
# Fig 3 caption
R("""Each wedge is a collation of one direction; opacity shows density,""",
  """Each wedge pools the $30$ rollouts of one command; opacity shows density,""")
# conclusion wording
R("using a simple pixel tracker to derive pixel vector fields", "using a point tracker to derive pixel displacement fields")
R("We do not separately ablate reverse-motion oversampling.",
  "We do not separately ablate reverse-motion oversampling, and each configuration is trained once.")

# --- appendix fixes ---
R("""Variants of our model do not
receive same-family peer support. HF uses all
seven entries, including the candidate. No variant receives same-family
peer support;""", """Variants of our model do not
receive same-family peer support. HF uses all
seven entries, including the candidate when it is a panel member;""")
R("""family-balanced \\texttt{v2} reference (one seat per family;
a variant of ours occupies our seat itself when scored);""", """frozen reference panel (six baselines and one representative of our family;
a variant of ours occupies our seat itself when scored);""")
R("""discarding the first two generated chunks of each rollout. This is because there is a finite acceleration in the data and rapid direction changes induce a penalty from this acceleration. We find this in a lot of the other baseline models too, so all models use this protocol.""",
  """discarding the first two generated chunks of each rollout. Motion in the data accelerates gradually, so an abrupt command change produces a transient in the first chunks; the same transient appears in several baselines, so all models use this protocol.""")
R("""A strange by-product of training on third-person video games is that there will always be an
actor in the foreground who is controlled via commands, with the camera view rotating around
them. Sometimes these models create such an actor even when the scene does not have one, and we
label these as videos with conjured objects present, as they seem to apparate as if by magic.""",
"""Models trained on third-person video games see a commanded actor in the foreground, with the
camera view rotating around them. Such models sometimes create an actor or object even when the
scene does not contain one; we call objects that appear without any prior visual evidence
\\emph{conjured}.""")
R("""It should be noted that evaluating these rollouts qualitatively without a reference requires nuance and subtlety; which means that some rollouts will inevitably be wrongly evaluated, however this is an unavoidable consequence of such an evaluation process, and we leave further performance gains and ensembling approaches.""",
  """Judging rollouts without a reference is inherently uncertain, so some rollouts will be misclassified; improving the instruments, for example by ensembling, is left to future work.""")
R("""the geometry / warping metric earns its keep but it classifies one of the scene relocated rollouts (yume\\_r27) as clean, we note that this is because the metric does not find any geometry warping and it is not designed to identify scene relocation. This further necessitates separate axes controls.""",
  """the geometry probe separates corrupted from clean rollouts, but it classifies one relocated rollout (yume\\_r27) as clean because that rollout contains no geometric warping. The probe is not designed to detect relocation, which therefore needs its own instrument.""")
R("and uncommon in most other baselines video,", "and uncommon in most baselines' videos,")
R("Among the three new baselines, ABot-World-0", "Among the three later-added baselines (LingBot~v2, Matrix-Game~3.0 and ABot-World-0), ABot-World-0")
R("\\paragraph{Animation}", "\\paragraph{Animation.}")
R("\\paragraph{Annotator Agreement.}", "\\paragraph{Annotator agreement.}")

# --- App G: GT/FLIP subsection before the conditioning ablation; drop duplicate ablation wedge figure ---
i = T.index("\\subsection{Training-Time Command Following}"); j = T.index("\\subsection{Batch-Size and Critic-Supervision Ablations}")
sub = T[i:j]; T = T[:i] + T[j:]
k = T.index("\\subsection{Conditioning-Pathway Ablation}"); T = T[:k] + sub + T[k:]; n += 1
R("""Figure~\\ref{fig:following_8pca} extends the main-paper training analysis to all""",
  """Figure~\\ref{fig:following_8pca} extends Figure~\\ref{fig:following_dir} to all""")
nc = T.index("\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{Figures/wedge_throttle_ablation.png}")
T = T[:nc] + T[T.index("\\end{figure}", nc) + len("\\end{figure}"):]; n += 1
R("""Table~\\ref{tab:control_ablation} gives control failure by command for the ablations, and
Figure~\\ref{fig:no_critic_wedges} their realised-throttle wedges, in the format of
Table~\\ref{tab:control_external} and Figure~\\ref{fig:wedge_all_g0}.""",
"""Table~\\ref{tab:control_ablation} gives control failure by command for the ablations in the
format of Table~\\ref{tab:control_external}; Figures~\\ref{fig:wedge_g0} and~\\ref{fig:wedge_g1}
show their realised-throttle and steering wedges.""")

# --- British spelling in running text (skip lines with labels/refs/files/texttt) ---
SP = [("realizations","realisations"),("realization","realisation"),("Realization","Realisation"),("realized","realised"),("Realized","Realised"),
      ("realize","realise"),("localized","localised"),("emphasizes","emphasises"),("visualizes","visualises"),("Normalizing","Normalising"),
      ("normalizing","normalising"),("normalized","normalised"),("normalization","normalisation"),("finalized","finalised"),
      ("behaviors","behaviours"),("behavior","behaviour"),("summarized","summarised"),("summarize","summarise"),("optimized","optimised"),
      ("hypothesize","hypothesise"),("unlabeled","unlabelled"),("artifacts","artefacts"),("artifact","artefact"),("ego-motion","egomotion")]
out = []; cnt = 0
for ln in T.split("\n"):
    if re.search(r"\\(label|ref|includegraphics|texttt|cite|url|href)\b", ln) is None or True:
        def fix(seg):
            global cnt
            for a, b in SP:
                seg, k2 = re.subn(r"\b" + a + r"\b", b, seg); cnt += k2
            return seg
        # protect braces of label/ref/includegraphics/texttt/cite
        parts = re.split(r"(\\(?:label|ref|includegraphics(?:\[[^\]]*\])?|texttt|cite[pt]?|url|href|eqref)\{[^}]*\})", ln)
        ln = "".join(p if p.startswith("\\") else fix(p) for p in parts)
    out.append(ln)
T = "\n".join(out)
print("spelling replacements", cnt)
open(P, "w").write(T); print("applied", n)

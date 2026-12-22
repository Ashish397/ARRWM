#!/usr/bin/env python3
"""Switch ActionForcing.tex from the preprint style to the anonymous ICML 2026 template."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read()
i = T.index("\\begin{document}")
pre = r"""\documentclass{article}

% ICML 2026 submission template (anonymous). For camera-ready use \usepackage[accepted]{icml2026}.
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{subcaption}
\usepackage{booktabs}
\usepackage{hyperref}
\newcommand{\theHalgorithm}{\arabic{algorithm}}
\usepackage{icml2026}

\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{tabularx}
\usepackage{placeins}
\usepackage[hyphens]{url}
\frenchspacing
\setcounter{secnumdepth}{2}

\makeatletter
\providecommand{\reviewoldlabel}[2]{%
\begingroup
\def\@currentlabel{#2}%
\label{#1}%
\endgroup
}
\makeatother

\icmltitlerunning{Action Forcing: Training World Models on Unsupervised Video}

"""
body = T[i:]
body = body.replace("\\begin{document}\n\n\\maketitle\n", r"""\begin{document}

\twocolumn[
  \icmltitle{Action Forcing: Training World Models on Unsupervised Video by\\
    Recovering Underlying Egomotion Bases}

  % Author information is removed automatically by the style file unless [accepted] is used.
  \begin{icmlauthorlist}
    \icmlauthor{Ashish Sundar}{exe,cdt}
    \icmlauthor{Tiankuo Hou}{exe}
    \icmlauthor{Zhong Fan}{exe}
    \icmlauthor{Chunbo Luo}{exe}
    \icmlauthor{Xiaoyang Wang}{exe}
  \end{icmlauthorlist}

  \icmlaffiliation{exe}{University of Exeter, Exeter, United Kingdom}
  \icmlaffiliation{cdt}{Environmental Intelligence CDT, University of Exeter, United Kingdom}

  \icmlcorrespondingauthor{Ashish Sundar}{as1748@exeter.ac.uk}

  \icmlkeywords{world models, video generation, egomotion, action-conditioned generation, evaluation}

  \vskip 0.3in
]

\printAffiliationsAndNotice{}
""", 1)
assert "\\icmltitle" in body
# remove the old links comment block
body = re.sub(r"% Uncomment the following to link to your code.*?% \\end\{links\}\n", "", body, flags=re.S)
# acknowledgements -> camera-ready only; add impact statement
ack = re.search(r"\\section\*\{Acknowledgements\}\n.*?licence\.\n", body, flags=re.S); assert ack
body = body.replace(ack.group(0), r"""% Acknowledgements are omitted from the anonymous submission; restore for camera-ready:
% \section*{Acknowledgements}
% This work made use of the Isambard high-performance computing facility.
% We thank the FrodoBots team for making the FrodoBots-2K dataset available
% under the CC BY-SA 4.0 licence.

\section*{Impact Statement}

This paper presents work whose goal is to advance the field of machine
learning. Our models are trained on public street-level rover video
(FrodoBots-2K, CC BY-SA 4.0) that contains members of the public; no figure or
example in this paper shows an identifiable face, and windows with visible
faces were excluded by manual review rather than blurred. Controllable video
world models could be misused to generate misleading footage; our models
operate at low resolution on a single robot domain. We do not foresee other
consequences that must be specifically highlighted here.
""")
# bibliography style
body = body.replace("\\bibliographystyle{unsrtnat}", "\\bibliographystyle{icml2026}")
assert "\\bibliographystyle{icml2026}" in body
# author-year citations: textual uses keep \citet; parenthetical \cite -> \citep
body = body.replace("Hirose et al.~\\cite{mbra}", "\\citet{mbra}")
body = re.sub(r"\\cite\{", r"\\citep{", body)
open(P, "w").write(pre + body); print("ok")

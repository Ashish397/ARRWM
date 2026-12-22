# Prompt for a second Claude agent: update the Action Forcing paper (paper 1) from the AAAI-27 rebuttal

You are helping me revise my paper **"Action Forcing: Training World Models on Unsupervised Video by Recovering Underlying
Egomotion Bases"** (AAAI-27 submission 40129; I call it "paper 1"). During the rebuttal we promised reviewers a set of
changes and re-scored the evaluation under a new protocol. Your job is to turn the paper into the corrected version:
apply every promised change, with every number taken from the canonical sources below. Another agent is working on a
different paper (paper 2, the autoregressive world model with CARN) in the same machine and on the same Isambard account;
do not touch that work.

## Start here (read these first, in this order)

Everything is in the offline **flight pack**: `~/ARRWM/rebuttal/flight_pack/` (also zipped as `flight_pack.zip`).

1. `paper_changes.md` — **the master checklist.** Every item is a change a rebuttal box promised, tagged with the reviewer
   it answers (R1 = ruK1, R2 = cUmd, R3 = 6tm1, R4 = GnTf, R5 = bxvi, AI = the AI review). It also contains the final
   rebuttal box texts, the reference numbers, an "Open items to check before camera-ready" list, and a file table.
2. `CANONICAL_NUMBERS.md` — the only source for headline numbers.
3. `AAAI27_reviews.md` and `AI_review.md` — the reviews, verbatim.
4. `pdfs/` — the submitted paper and technical supplement as PDFs (what reviewers read).
5. `paper_source/ActionForcing_updated.zip` — the LaTeX source (main paper, supplement, bib, figures). Unzip it into a NEW
   working folder (e.g. `~/ARRWM/paper1_revision/`) and edit the copy; never edit the zip or the PDFs.
6. `results/` — the CSV/JSON behind the new numbers (final_tables.csv, matched_tables.csv, threshold sweeps, AUC tables,
   back_readouts.csv, command lag / dropout summaries, PCA-to-rover map, per-location correlations, critic shuffle test).

Background, if you need it: `~/ARRWM/rebuttal/` (REBUTTAL_PLAN.md, drafts_v1/v2.md, INTERNAL_NOTES.md,
eval_methods_inventory.md, the per-reviewer box .tex files, rebuttals_online_version.tex = the final rebuttal) and
`~/ARRWM/rebuttal/analysis/` (scripts and raw outputs for the new analyses).

## Rules that are not negotiable

- **One protocol everywhere:** per-axis sign test for control, ORB>600 stillness, **one reference seat per model family**,
  240 feature-valid rollouts, context bootstrap (30 contexts, 20,000 reps) for 95% CIs. Headline legitimacy: ours 57.1,
  minWM 56.7 (+0.4, not significant). Never quote submitted-reference numbers (e.g. 71.7 / 72.5) as headlines; if a value
  only exists under the old protocol (e.g. No-Critic one-seat legitimacy is NOT computed), say so explicitly instead of
  substituting another variant. I have been burned by mixed protocols before — check every number against
  `CANONICAL_NUMBERS.md`.
- **Framing:** the paper now shows a world model can learn control from unlabelled video and is on par with the best
  label-trained baseline; it is not "the best". Remove every superiority claim over minWM and Matrix-Game 3.0.
- **Baselines:** drop WorldPlay; add LingBot v2, Matrix-Game 3.0 and ABot-World-0. WorldCam, Astra and MG3 are
  turn-matched; others at release settings (say why).
- **Faces:** FrodoBots footage contains real people. No figure, clip or example may show a visible human face; pick a
  different window of the ride instead (no blurring).
- **No new experiments, training, or GPU jobs without asking me first.** If a promised number does not exist yet (see the
  open-items list), list it for me with what would be needed to compute it; do not invent or approximate it.
- **Do not touch paper 2 or its jobs.** On Isambard (`u6ye.aip2.isambard`, user `as1748.u6ye`) never cancel or modify
  jobs named `tn-*`, `nt*`, `h9x*` or `care-*`, and never change anything under
  `/projects/u6ye/as1748.u6ye/iclr_dec/` or `/scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/`. Only create files inside my own
  space (`/projects/u6ye/as1748.u6ye/...` or `/scratch/u6ye/as1748.u6ye/...`), never new top-level folders, and keep to one
  SSH connection at a time.
- **No dangerous commands:** no `rm -rf` with variables or globs; write new outputs to fresh folders instead of deleting.
- **Writing style for anything I read:** plain words, exact metric names with their definitions in tables, no unexplained
  shorthand, answer exactly what I ask.

## What to do

1. Read the flight pack (items 1-4 above) and the LaTeX source, then give me a short plan: which checklist items map to
   which sections/tables/figures of the main paper and supplement, and which items are blocked (open items, missing
   numbers, figures that need regenerating).
2. Ask me which venue/format this revision targets (camera-ready vs resubmission, page limit, template) before you start
   restructuring for length.
3. Apply the changes in the working copy, one checklist section at a time (protocol + Tables 1-3, abstract/intro/claims,
   method equations and constants, evaluation section, related work, limitations, supplement). Tick items off in a copy of
   `paper_changes.md` in the working folder, noting the file/line where each was done.
4. Build the PDF (pdflatex/bibtex as the source expects) and show me a diff summary of what changed, plus the list of
   items still open and why.

If anything in the checklist conflicts with the source, the rebuttal box text, or the canonical numbers, stop and ask me
rather than choosing.

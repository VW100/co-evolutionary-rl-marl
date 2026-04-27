# Workshop Paper Draft — Overleaf-ready package

This folder is **self-contained** and Overleaf-uploadable as-is.
Target venue: AAMAS Adaptive and Learning Agents (ALA) Workshop, 2026.

## Contents

- `paper.tex` — main document (4–8 pages depending on packages enabled).
- `figs/` — three figures referenced by `paper.tex`:
  - `asymmetry_vs_condition.png` (main result)
  - `crossplay6_seed1_adv_return.png` (on-policy 6×6)
  - `crossplay_maddpg_seed1_adv_return.png` (off-policy 3×3)

## Build

### On Overleaf (recommended)
1. Zip this entire folder: `zip -r paper_draft.zip paper_draft/`
2. Upload to Overleaf (`Menu → New Project → Upload Project`).
3. Set `paper.tex` as the main document.
4. Compile (pdflatex). Run twice for cross-refs.

### Locally
```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended  # one-time
cd reports/paper_draft/
pdflatex paper.tex && pdflatex paper.tex
```

If you cannot install the extra package set, comment out the
`\usepackage{booktabs}`, `\usepackage{subcaption}`, `\usepackage{hyperref}`,
`\usepackage{xcolor}`, `\usepackage{caption}` lines and replace
`\toprule/\midrule/\bottomrule` with `\hline`.

## Polish-for-submission checklist

- [ ] Replace anonymised author + code-link with final values.
- [ ] Replace `[anonymised for review]` footnote with the GitHub URL.
- [ ] Convert `thebibliography` to BibTeX with proper venue formatting.
- [ ] Check the venue's specific style file (likely `aaai24.sty` or
      similar) and adapt the documentclass.
- [ ] Add an appendix with full hyperparameter table (currently in the IS
      report).
- [ ] Re-run sweep at $n=5$ seeds × 1M env steps for the headline cells
      to tighten the CIs before submission.

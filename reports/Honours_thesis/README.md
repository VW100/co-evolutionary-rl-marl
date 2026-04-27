# Honours Thesis — Overleaf-ready package

This folder is **self-contained** and Overleaf-uploadable as-is.

## Contents

- `thesis.tex` — main document (`\documentclass{report}`, ~25 pages compiled).
- `figs/` — all figures referenced by `thesis.tex` (PNG, copies of the
  IS report's figures).
- `thesis_outline.md` — Markdown outline kept for high-level editing.

## Build

### On Overleaf
1. Zip this entire folder: `zip -r Honours_thesis.zip Honours_thesis/`
2. Upload to Overleaf (`Menu → New Project → Upload Project`).
3. Set `thesis.tex` as the main document.
4. Compile (pdflatex). Run twice for table-of-contents + cross-refs.

### Locally
```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended  # one-time
cd reports/Honours_thesis/
pdflatex thesis.tex && pdflatex thesis.tex
```

## Status

The Methodology and Results chapters are essentially final (real numbers
from the 27-run sweep). The Background, Discussion, and Future Work
chapters contain `TODO[...]` markers indicating sections to expand — see
the in-document markers for what to write.

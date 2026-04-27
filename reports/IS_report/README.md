# Independent Study Report — Overleaf-ready package

This folder is **self-contained** and Overleaf-uploadable as-is.

## Contents

- `IS_report.tex` — main document (~15 pages compiled).
- `figs/` — all figures referenced by `IS_report.tex` (PNG).
- `IS_report.md` — Markdown source kept for editing convenience.
- `results_summary.md` — one-page executive summary.

## Build

### On Overleaf
1. Zip this entire folder: `zip -r IS_report.zip IS_report/`
2. Upload to Overleaf (`Menu → New Project → Upload Project`).
3. Set `IS_report.tex` as the main document if Overleaf doesn't auto-detect.
4. Compile (pdflatex). Run twice for cross-references.

### Locally (requires full TeX Live)
```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended  # one-time
cd reports/IS_report/
pdflatex IS_report.tex && pdflatex IS_report.tex
```

## Status

All 9-condition results are real (from a 27-run sweep). All figures are
referenced from the local `figs/` subfolder — no `..` paths.

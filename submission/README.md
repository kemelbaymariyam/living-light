# Submission: KAIST AIC313, Fall 2026

| Requirement | File |
|---|---|
| Poster: course template, PDF, ≤ 10 MB, named `Team_{TEAM ID}_poster.pdf` | `Team_{ID}_poster.pdf` (built by `make_poster.py` with the template's geometry, 48 × 24 in) |
| Write-up: PDF, A4, ≤ 4 pages excluding references, ≤ 10 MB, named `Team_{TEAM ID}_writeup.pdf` | `Team_{ID}_writeup.pdf` (LaTeX source in [`../writeup/`](../writeup/)) |
| Write-up contents: title; names and student IDs; visual content (§1); technical aspects (§2); artistic aspects (§3); reproduction steps (§4) | `writeup/main.tex` |
| Source code and data that reproduce the results | this repository: [`../README_KAIST.md`](../README_KAIST.md) "Reproduce", [`../tools/window/`](../tools/window/), [`../requirements.txt`](../requirements.txt) |
| All code and resources cited | §5 of the write-up (`refs.py`, numbered the same on the poster), [`../NOTICE.md`](../NOTICE.md), [`../CONTROLNET.md`](../CONTROLNET.md) |

## Before submitting

1. Fill in [`team.json`](team.json):
   - the team ID
   - each member's name and student ID
   - one line per member on their contribution
2. Rebuild both PDFs (from the repository root):

   ```bash
   python submission/make_figures.py      # figures -> writeup/figures/ (from reports/kaist/ and src/sunsky.py)
   python submission/make_latex.py        # -> submission/Team_<ID>_writeup.pdf (+ Overleaf zip); needs pdflatex
   python submission/make_poster.py       # -> submission/Team_<ID>_poster.pdf
   ```

   `make_latex.py` reports the page on which the References start. The main text must end by page 4.
3. Rename nothing by hand: the file names come from `team_id` in `team.json`.

## How the files are made

- **`make_figures.py`:**
  - the four stills come from `reports/kaist/` (rendered by `src/v2/render2.py`)
  - the sun/moon chart is computed with the project's `src/sunsky.py`
  - the baseline refinement chart comes from `assets/gate4_strength_sweep.json`
  - the window and painting figures are the team's, from `writeup/draft_two_column/figures/`
  - the ControlNet example comes from the ControlNet release's `examples/`
  - the ablation figure comes from `reports/kaist/` (made by `tools/window/controlnet_ablation.py`)
- **`refs.py`:** the single reference list. The poster and the write-up use the same numbers.
- **`make_latex.py`:** writes `writeup/team.tex` and `writeup/refs.tex` from `team.json` and `refs.py`, then runs pdfLaTeX twice.
- **`make_poster.py`:** draws the course template's layout with reportlab: title bar, KAIST block, Team ID box, and the Problem Definition, Method, Results and Key Ideas boxes. It uses Liberation Sans in place of the template's Source Sans Pro.

Packages: `matplotlib`, `reportlab`, `pillow`, `numpy` (see `../requirements.txt`) and TeX Live with `latex-extra` for the write-up.

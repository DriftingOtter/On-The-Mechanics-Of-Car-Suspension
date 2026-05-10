# Springs and Suspension (course paper + simulations)

## Submission layout

- **Paper (LaTeX):** `src/springsandsuspension/main.tex`, `quater_car.tex`, `references.bib`
- **Figures:** `src/springsandsuspension/images/` (`fig_jerk.png`, `fig_normal_force.png`, `fig_transient.png`)
- **Simulation code:** `src/springsandsuspension/main.py`, `run_and_export_csv.py`
- **Exported numerics:** `src/springsandsuspension/exports/` (regenerate with the script below)

Build the PDF from the LaTeX directory so graphic paths resolve:

```bash
cd src/springsandsuspension
latexmk -pdf main.tex
```

Regenerate figures and CSV outputs (from the repository root):

```bash
poetry install
cd src/springsandsuspension
poetry run python main.py          # writes PNGs into images/
poetry run python run_and_export_csv.py
```

Intermediate LaTeX artefacts (`*.aux`, `*.log`, `*.bcf`, …) are omitted from version control; see `.gitignore`.

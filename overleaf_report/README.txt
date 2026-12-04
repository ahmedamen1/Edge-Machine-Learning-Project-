HERA TECHNICAL REPORT — OVERLEAF PROJECT

QUICK START
1. In Overleaf, choose New Project > Upload Project.
2. Upload the companion overleaf_report.zip file.
   Alternatively, create a blank project and upload this folder's contents.
3. Set main.tex as the main document and select pdfLaTeX.
4. Click Recompile. The report is designed as four A4 pages, including references.

CONTENTS
main.tex                 Complete report in simple English.
main.pdf                 Compiled and visually checked four-page report.
assets/                  Included PDF figures and PNG copies.
tables/final_results.tex Seven-row results table used by main.tex.
data/                    Source metrics, model costs, run audit, split manifest,
                         figure evidence and recomputed report checks.
tools/build_assets.py    Optional script to rebuild figures and the results table.

The LaTeX project is self-contained. It needs no Python, shell escape, external
image URLs, external fonts or bibliography service to compile in Overleaf.
References are included directly in main.tex; no separate BibTeX run is needed.

EDITING
The four pages use explicit page breaks to keep the requested length.
Edit the author line in main.tex if full names are preferred. The first names
follow the supplied presentation: Fatma, Christiana, Ahmed and Samuel.
Substantial additions may require shortening text or adjusting page breaks.

OPTIONAL FIGURE REBUILD
Install numpy, matplotlib and Pillow, then run:
    python tools/build_assets.py
The figures already exist, so this step is unnecessary for Overleaf.

EVIDENCE AND INTERPRETATION
The report follows the supplied presentation's topic and model explanations.
Final quantitative claims use results/kaggle_run/budget_comparison.csv and its
source_audit.json, with the 340/49/97 RFI-balanced grouped partition.
The older 335/47/104 and 341/49/96 partitions are separate experiments.
The measured final FP32 baseline is 5.967071 ms; 4.5 ms is a historical reference.
The audited CSV also records a 1.209401 ms worst-round p99 for Flat D3 FP16+graph,
so that configuration passes the timing stability check, despite a conflicting
flag in presentation slide 55. It still fails the bright-map accuracy guard.
The report does not repeat that conflicting slide flag.

Figure 1 reuses source-backed visualizations of actual training inputs and truth
masks from results/story_assets/data.json. The faint and bright examples share
a mask pattern within training. Each amplitude image uses its own display scale.
The example mask contains about 6.06% RFI; it is illustrative and does not represent
the dataset's overall prevalence. These images are not final-model predictions.
Figure 2 is regenerated directly from the seven-row final results CSV.

Dataset attribution: Mesarcik et al., Zenodo record 6724065, CC BY 4.0.
https://doi.org/10.5281/zenodo.6724065
Source metadata and the dataset attribution are retained in the report.

The original training data, model weights and full presentation are intentionally
outside this small upload package; they are not required to compile the report.
The evidence files reproduce reported numbers and plots, not the full experiment.

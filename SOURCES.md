# Sources and evidence

The HERA loaders, baseline topology and several training/profiling helpers originate from the [AIMS FastML course repository](https://github.com/SagarA17/aims-fastml-labs). Project adaptations add duplicate audits, mask-group partitions, memory-bounded experiments, and the final standalone budget notebooks. Original source comments are retained. This repository does not assign a new license to third-party material.

The simulated HERA data are from Michael Mesarcik and collaborators, *Learning to detect RFI in radio astronomy without seeing it*, [Zenodo record 6724065](https://doi.org/10.5281/zenodo.6724065), released under CC BY 4.0. The dataset is downloaded rather than committed. Retain the dataset attribution when reusing it.

The NLN experiments adapt [Mesarcik et al. (2022)](https://arxiv.org/abs/2207.00351) and the [authors' implementation](https://github.com/mesarcik/RFI-NLN). They use project-specific preprocessing, weak masks, training settings and reference search; they are not exact paper reproductions.

The supplied presentation identifies the project team as Fatma, Christiana, Ahmed and Samuel. No individual contribution breakdown is inferred.

## Notebook provenance

`HERA_NLN_Capstone_ran.ipynb` and `hera_preprocessing_study.ipynb` are copied without changing code or saved outputs. The historical baseline and corrected NLN comparison also retain their original contents.

The corrected baseline notebook has one publication adjustment: it calls its existing data-cache builder before reading `grouped_split.json`. This lets the audit run in a fresh clone. Training and metric code are unchanged, and saved outputs remain from the original run. Its subprocess helper defaults to the current interpreter, with `HERA_TRAIN_PYTHON` available as an override, instead of depending on the author's Windows environment path.

The executed final Kaggle notebook is copied byte for byte from the recorded run. Its SHA256 is checked against `results/kaggle_run/source_audit.json`. The Colab and Kaggle source notebooks are retained as runnable entry points. Hashes and publication notes are in `docs/notebook_provenance.json`.

## Which measurements are final?

`results/kaggle_run/budget_comparison.csv` is the authoritative seven-row final comparison. The report, README and summary use its metrics. The recorded execution uses one T4 and the 340/49/97 RFI-balanced grouped partition.

The earlier baseline and NLN runs under `results/deduplicated/` use the 341/49/96 grouped partition. Published-split and exact-input-only results are historical; do not mix them into the final same-run comparison.

Presentation slide 55 has a conflicting stability flag for Flat D3 FP16+graph. The final CSV records worst-round p99 of 1.209401 ms, which passes the timing stability check. It still fails the separate bright-map accuracy guard. The final FP32 baseline is 5.967071 ms, rather than the earlier 4.5 ms reference.

Figures in the Overleaf report use the saved training input visualizations and final CSV. The illustrated waterfall masks are ground truth, not model predictions. Report references preserve the dataset and paper citations.

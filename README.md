# Real-Time RFI Detection in HERA Data

AIMS Edge ML for Science capstone project by **Fatma, Christiana, Ahmed and Samuel**.

We detect radio-frequency interference (RFI) in simulated HERA radio telescope observations. Each input is a `512 × 512` waterfall, and the model predicts an RFI score for every pixel. The deployment target is one NVIDIA T4, batch size 1, test AUPRC of at least **0.98**, transfer-inclusive p99 latency of at most **2 ms**, and GPU memory of at most **1,000 MB**.

## Start here

| File | Purpose |
|---|---|
| [Final Kaggle notebook](notebooks/06_HERA_all_budget_candidates_Kaggle.ipynb) | Recommended for reproducing the complete final experiment. Standalone notebook with three architectures and seven deployment configurations. |
| [Executed final Kaggle notebook](notebooks/06_HERA_all_budget_candidates_Kaggle_executed.ipynb) | Saved outputs from the actual T4 run. Its SHA256 matches the source audit. |
| [Final Colab notebook](notebooks/06_HERA_all_budget_candidates.ipynb) | The same final experiment prepared for Colab. |
| [Corrected baseline notebook](notebooks/00_baseline_deduplicated.ipynb) | Eight-epoch baseline with duplicate inputs removed and disjoint mask-pattern groups. Uses the earlier 341/49/96 partition. |
| [Executed NLN notebook](HERA_NLN_Capstone_ran.ipynb) | Requested Nearest-Latent-Neighbours experiment, including saved outputs. |
| [Preprocessing study](hera_preprocessing_study.ipynb) | Requested train/validation study of brightness, normalization and statistical detectors. |
| [Historical baseline](notebooks/00_baseline_run.ipynb) | Original published-split run, retained as historical evidence. Its split has known leakage. |
| [Corrected NLN comparison](notebooks/03_NLN_paper_deduplicated.ipynb) | Separate grouped-holdout weak-mask and oracle-control experiments. |

## Final measured results

These results come from the **same final Kaggle run on one Tesla T4**. C means compilation, G means CUDA graph, and H means FP16 input transfer.

| Configuration | Test AUPRC | F1 | p99 (ms) | GPU MB | Overall budget | Brightness guard |
|---|---:|---:|---:|---:|---|---|
| Baseline U-Net, FP32 | 0.994810 | 0.978665 | 5.967 | 318.8 | Fail | Pass |
| Baseline U-Net, FP16+C+G | 0.994784 | 0.978677 | 1.244 | 281.0 | Pass | Pass |
| Narrow U-Net, FP16+H | 0.994709 | 0.968128 | 1.624 | 281.0 | Pass | Pass |
| Narrow U-Net, FP16+G+H | 0.994709 | 0.968128 | 1.162 | 262.1 | Pass | Pass |
| Flat CNN D3, FP32 | 0.990681 | 0.963927 | 2.311 | 302.0 | Fail | Fail |
| Flat CNN D3, FP16+G | 0.990674 | 0.963945 | 0.923 | 262.1 | Pass | Fail |
| Flat CNN D3, FP16+C+G | 0.990675 | 0.963944 | 0.773 | 260.0 | Pass | Fail |

**Five of seven configurations pass the overall budget.** Three also reach AP ≥ 0.98 on both faint and bright maps. Of those three, the graphed narrow U-Net and compiled/graphed baseline also keep every timing round's p99 below 2 ms. The narrow model without a graph has a worst-round p99 of 2.101 ms.

Flat D3 is fastest, but its bright-map AP falls below the separate accuracy guard. The graphed narrow U-Net is a compact option that passes all three checks. The compiled baseline has higher F1 among budget passes.

The timing path is raw FP32 CPU input to completed FP32 CPU logits, including staging, preprocessing and both GPU transfers. Binary thresholding after the returned logits is outside this boundary. Measurement uses 100 warmups and five rounds of 1,000 calls. The reported p99 is the **median of the five round p99 values**; the worst round is saved separately. Memory is measured in decimal MB.

See the [full CSV](results/kaggle_run/budget_comparison.csv), [run audit](results/kaggle_run/source_audit.json), and [HTML results summary](results/kaggle_run/summary.html) for the source numbers and details. Download the HTML file to view it locally.

## Run the final experiment

### Kaggle

1. Import `notebooks/06_HERA_all_budget_candidates_Kaggle.ipynb` into Kaggle Code.
2. Choose **GPU T4 x2** and enable **Internet**. The notebook uses GPU 0 only.
3. Run all cells. No repository clone or extra Python source is required.
4. Save the executed notebook and download the output ZIP.

The original `hera.npz` is downloaded and checked automatically. For offline data, attach the original archive as a Kaggle dataset. See the [Kaggle instructions](notebooks/06_HERA_all_budget_candidates_Kaggle_README.txt) for output paths, offline use and resume settings.

### Google Colab

Upload `notebooks/06_HERA_all_budget_candidates.ipynb`, select a T4 runtime, and run all cells. This edition is also standalone and can save results to Google Drive. See the [Colab instructions](notebooks/06_HERA_all_budget_candidates_README.txt).

### Baseline and companion notebooks locally

```bash
git clone https://github.com/ahmedamen1/Edge-Machine-Learning-Project-.git
cd Edge-Machine-Learning-Project-
python -m pip install -r requirements.txt
jupyter lab
```

Use a Python environment with a suitable PyTorch build for your CPU or CUDA GPU. `requirements.txt` lists the main packages; the exact final measured versions are recorded in the run audit. The optional historical ONNX cells need `requirements-onnx.txt` as well.

Open the corrected baseline from inside this repository. Its first data-audit step creates the grouped data cache when needed. It uses the current notebook interpreter for training unless `HERA_TRAIN_PYTHON` names another Python executable. You can also train it directly:

```bash
python scripts/run_experiment.py baseline --epochs 8
```

Run `HERA_NLN_Capstone_ran.ipynb` and `hera_preprocessing_study.ipynb` with the working directory set to the repository root. Their original code and saved outputs are retained. The NLN notebook's original Colab bootstrap clones the upstream course repository, so use the local instructions here when you want this repository's included loader. The preprocessing notebook requires the repository loader; its claimed synthetic fallback is not a supported reproduction path.

## Data splits and interpretation

The original archive contains 560 maps. Removing 74 exact duplicate inputs leaves 486 unique maps. The **final budget experiment** uses 340/49/97 train/validation/test maps in 28/4/8 disjoint mask-pattern groups, with about 2.76275% RFI pixels in every split. It trains all three architectures for 24 epochs using brightness-balanced loss and validation checkpoint selection by the weakest overall/faint/bright AP.

The corrected eight-epoch baseline and corrected NLN comparison use the **earlier 341/49/96 grouped partition**. Other saved notebooks reflect earlier loaders or published splits. Their results are separate experiments, rather than a controlled comparison with the final Kaggle run. The earlier 4.5 ms baseline reference is also separate; the final same-run FP32 baseline is 5.967 ms.

Mask-pattern grouping prevents shared exact masks across partitions, but true simulation-run independence remains unverified. The final run uses one training seed; 20 million sampled test pixels are used for overall AP, while F1 uses every test pixel. See the [report](overleaf_report/main.pdf) for limitations.

## Report, presentation and supporting files

- [Four-page technical report](overleaf_report/main.pdf).
- [Complete Overleaf source folder](overleaf_report/) and [upload-ready ZIP](overleaf_report.zip). Upload the ZIP to Overleaf and compile `main.tex`.
- [Final presentation PDF](<Edge_ML_Final_Presentation (1).pdf>).
- [Offline interactive presentation](HERA_Presentation.html); download and open in a browser.
- [Baseline results and review](results/deduplicated/review_and_results.html), clearly separate from the final budget run.
- `common/`, `capstone/data/` and `scripts/run_experiment.py`: supporting code for the repository-based notebooks.
- [Notebook provenance](docs/notebook_provenance.json): hashes and publication notes.

Raw datasets, caches, checkpoints, full prediction arrays, temporary build tools and environment folders are excluded from version control. The notebooks download data when needed.

## Checks

```bash
python tests/test_hera_integrity.py
```

These regression checks cover duplicate detection, split isolation, label conflicts, threshold semantics and baseline topology. A local check does not verify the T4 latency budget. The recorded Kaggle execution is the evidence for those measurements.

## Sources and attribution

The project builds on the [AIMS FastML course materials](https://github.com/SagarA17/aims-fastml-labs). The HERA simulation dataset is from Mesarcik et al., [Zenodo record 6724065](https://doi.org/10.5281/zenodo.6724065), under **CC BY 4.0**. NLN is adapted from [Mesarcik et al. (2022)](https://arxiv.org/abs/2207.00351) and the [authors' code](https://github.com/mesarcik/RFI-NLN). See [SOURCES.md](SOURCES.md) for attribution and evidence notes.

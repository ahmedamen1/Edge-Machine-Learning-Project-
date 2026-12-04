HERA: ALL SIX BUDGET CANDIDATES - KAGGLE EDITION

1. Create a Kaggle Code notebook and import
   06_HERA_all_budget_candidates_Kaggle.ipynb.
2. In Settings select Accelerator > GPU T4 x2 and enable Internet.
3. Run all. The experiment uses GPU 0 only and preserves the batch-1 budget.
   No Google Drive, repository clone or additional Python source is required.

EXPERIMENT
The three architectures, seven final rows (six requested configurations plus
baseline FP32), balanced split, training recipe and full timing schedule are
identical to notebook 06's Colab edition. Compile and graph configurations stay
enabled on Kaggle/Linux. Unsupported or failed runtimes remain in the report.
RFI prevalence is approximately 2.76275% in all splits (340/49/97 maps).
Every executable row gets 100 warmups and 1000 calls x 5 rounds, including
CPU staging, preprocessing and both transfers. Full measured results decide
budget pass/fail. Local development tests cannot verify the T4 budget.

DATA AND OFFLINE USE
The original ~114 MB hera.npz downloads automatically and its SHA256 is checked.
Alternatively upload data/hera/hera.npz as a Kaggle dataset and attach it via
Add Input. A single attached hera.npz is discovered automatically.
For multiple copies, set DATA_SOURCE to the exact /kaggle/input/.../hera.npz.
Use the original archive, not hera_grouped.npz or hera_deduplicated.npz.
Inputs are only read. Data caches and results always use writable storage.
Offline: attach the data and set INSTALL_RUNTIME_PACKAGES=False. Kaggle's
installed scientific stack is used. Optional NVML installation failure falls
back to a clearly labeled whole-device memory estimate. Compilation uses
Kaggle's installed PyTorch/Triton; there are no automatic core-stack upgrades.

OUTPUTS
/kaggle/working/HERA_All_Configurations contains the split caches and run folder.
Each run contains summary.html, budget_comparison.csv, budget_vs_baseline.png,
winners.json, histories/checkpoints, frozen thresholds and raw timing samples.
The last cell creates a ZIP and download link. Files are also in the Output panel.
Save a Kaggle version with outputs to keep files after the session ends.
Download the executed notebook separately from Kaggle.

RESUME
For an in-session rerun, keep RESUME_FROM=None. Matching epoch checkpoints and
completed results are reused; changing experiment settings creates a new run.
For a new session, attach the full prior notebook output as input and set:
RESUME_FROM = '/kaggle/input/<saved-output>/HERA_All_Configurations'
Keep the same writable output root, RUN_TAG, package versions and experiment
settings. Start with an empty output directory; restore copies inputs into
writable storage without modifying them. Resume needs the complete saved
directory including latest.pt, not only the final ZIP with best checkpoints.
Leave RESUME_FROM=None on subsequent reruns in that session.

REBUILD
Run scripts/build_onepass_budget_notebook.py for changes to the shared
experiment, then scripts/build_onepass_kaggle_notebook.py to refresh this edition.

HERA: ONE RUN FOR ALL SIX BUDGET CANDIDATES

For Kaggle use 06_HERA_all_budget_candidates_Kaggle.ipynb and its matching
Kaggle README. Select GPU T4 x2, enable Internet, then Run all; only GPU 0 is used.

Upload 06_HERA_all_budget_candidates.ipynb to Google Colab.
Choose Runtime > Change runtime type > T4 GPU, then Run all.
The notebook includes all code, downloads the verified source data and saves
checkpoints/results to Drive. No repository or old checkpoint is needed.

THREE ARCHITECTURES, SEVEN FINAL ROWS
Flat CNN D3: FP16+compile+graph; FP16+graph; FP32.
Narrow U-Net: FP16+graph+FP16 input; FP16+FP16 input.
Baseline U-Net: FP16+compile+graph; FP32 reference.
These include all six configurations from the earlier screening table.
Every configuration gets full final timing and test accuracy if executable.
Failed/unavailable rows remain in the comparison, with their reason.
There is no finalist filter or short latency screening exclusion.

CHANGES TO INVESTIGATE THE EARLIER FAILURES
24 epochs for every architecture, equal faint/bright loss contribution,
training-only amplitude scaling approximately 0.79-1.26, and checkpoint selection
by min(overall, faint, bright validation AP), with overall AP breaking ties.
All maps/tiles are used; original evaluation inputs and masks are unmodified.
FP16 channels-last, compiler autotuning, persistent pinned buffers, CUDA graphs,
one CPU tensor thread and a dedicated CUDA stream with a completed-output event.
All copies and preprocessing remain within the measured inference boundary.
These changes aim to improve the result; they cannot guarantee a budget pass.

RFI-BALANCED PARTITION
340/49/97 train/validation/test maps in 28/4/8 disjoint mask-pattern groups.
RFI fractions: 2.762756%, 2.762744%, 2.762745%, respectively.
74 exact duplicate inputs removed. Default audited assignment is embedded.
The source hash, row mapping and actual mask fractions are independently checked.
Mask-pattern groups are proxies; true simulation-run independence is unverified.

PROTOCOL
Train all models, validate all runtimes and freeze all thresholds before test.
Batch 1; fp32 raw CPU 512x512 map -> fp32 CPU logits, including CPU staging,
GPU log preprocessing, inference, H2D and D2H.
Every executable configuration: 100 warmups, 1000 calls x 5 rounds.
Report median round p99, worst-round p99 and all raw latency samples.
No slow-sample removal or timing retries until passing. Matching completed
results are reused on restart; training resumes from epoch optimizer states.
The compiled configurations are unavailable in the local Windows smoke check;
they remain enabled by default on Linux/Colab and require that environment.

BUDGET FLAGS
overall_budget_verified: full T4 run, test AP>=0.98, p99<=2 ms, memory<=1 GB,
independent mask groups. strict_budget_verified also requires both brightness
levels AP>=0.98. worst_round_latency_pass is a separate stability check.
Memory uses allocator peaks plus process/context samples (whole-device upper
bound if process readings are unavailable). Brief native peaks may be missed.
Only complete budget passes can appear in winners.json.

OUTPUTS
summary.html, budget_comparison.csv, budget_vs_baseline.png, winners.json.
Every requested row appears in the report. CSV is saved after each final row.
The ZIP contains split audits, best checkpoints, histories, frozen choices,
runtime failures, software/GPU settings, and raw timing samples.
Save the executed notebook separately via File > Download > .ipynb.

Historical screening figures are not reused as measurements. The balanced
holdout and new training recipe differ from those prior experiments. Test
metrics describe the predeclared comparisons and must not guide further tuning.

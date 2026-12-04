"""Rebuild the report's figures and tables from the included evidence files.

Run from any directory: python tools/build_assets.py
Requires Python 3, numpy, matplotlib and Pillow. LaTeX does not need Python.
"""
from pathlib import Path
import base64
import csv
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
TABLES = ROOT / "tables"
ASSETS.mkdir(exist_ok=True)
TABLES.mkdir(exist_ok=True)
rows = list(csv.DictReader((ROOT / "data/budget_comparison.csv").open(encoding="utf-8")))
evidence = json.loads((ROOT / "data/figure_evidence.json").read_text(encoding="utf-8"))
by_key = {r["key"]: r for r in rows}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})

# These images are existing visualizations of real training data, not predictions.
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05))
for ax, key, title in zip(axes, ["waterfall", "bright", "mask"],
                         ["(a) Faint training map", "(b) Bright training map", "(c) Shared RFI mask"]):
    raw = base64.b64decode(evidence["images"][key].split(",", 1)[1])
    ax.imshow(Image.open(io.BytesIO(raw)), extent=(0, 512, 0, 512))
    ax.set_title(title, fontsize=9, pad=5)
    ax.set_xlabel("Frequency-channel index", fontsize=8)
    ax.set_xticks([0, 256, 512])
    ax.set_yticks([0, 256, 512])
axes[0].set_ylabel("Time-sample index", fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(ASSETS / "waterfall_example.pdf")
fig.savefig(ASSETS / "waterfall_example.png", dpi=220)
plt.close(fig)

order = ["baseline__eager_fp32", "baseline__compiled_graph_fp16",
         "narrow_unet__fp16_half_input", "narrow_unet__graph_fp16_half_input",
         "flat_d3__eager_fp32", "flat_d3__graph_fp16", "flat_d3__compiled_graph_fp16"]
labels = ["Baseline / FP32", "Baseline / FP16+C+G", "Narrow / FP16+H",
          "Narrow / FP16+G+H", "Flat D3 / FP32", "Flat D3 / FP16+G", "Flat D3 / FP16+C+G"]
ordered = [by_key[k] for k in order]
colors = {"baseline": "#526d91", "narrow_unet": "#16766b", "flat_d3": "#c37927"}
fig, ax = plt.subplots(figsize=(7.0, 2.55))
y = np.arange(len(ordered))
values = [float(r["p99_ms"]) for r in ordered]
worst = [float(r["worst_round_p99_ms"]) for r in ordered]
ax.barh(y, values, color=[colors[r["design"]] for r in ordered], height=.59)
ax.scatter(worst, y, marker="|", s=95, c="#182b3a", zorder=3, label="Worst-round p99")
ax.axvline(2, ls="--", color="#a83b3b", lw=1.3, label="2 ms limit")
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(0, 6.8)
ax.set_xlabel("Transfer-inclusive latency (ms); bars show median of five round p99 values")
for yi, value in zip(y, values):
    ax.text(value-.08, yi, f"{value:.3f}", va="center", ha="right", color="white", fontsize=8)
ax.grid(axis="x", alpha=.17)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(ASSETS / "latency_comparison.pdf")
fig.savefig(ASSETS / "latency_comparison.png", dpi=220)
plt.close(fig)

table = []
for label, r in zip(labels, ordered):
    overall = "Yes" if r["overall_budget_verified"] == "True" else "No"
    bright = "Yes" if r["brightness_pass"] == "True" else "No"
    table.append(f"{label.replace(' / ', ' -- ')} & {float(r['test_auprc']):.6f} & "
                 f"{float(r['test_f1']):.4f} & {float(r['p99_ms']):.3f} & "
                 f"{float(r['memory_MB']):.1f} & {overall} & {bright} " + chr(92)*2)
(TABLES / "final_results.tex").write_text(
    "\\newcommand{\\FinalResultRows}{%\n" + "\n".join(table) + "\n}\n", encoding="utf-8")

checks = {
    "rows": len(rows),
    "overall_passes": sum(float(r["test_auprc"]) >= .98 and float(r["p99_ms"]) <= 2
                          and float(r["memory_MB"]) <= 1000 for r in rows),
    "brightness_and_overall_passes": sum(r["strict_budget_verified"] == "True" for r in rows),
    "stable_strict_passes": sum(r["strict_budget_verified"] == "True" and
                                float(r["worst_round_p99_ms"]) <= 2 for r in rows),
    "narrow_parameter_reduction_percent": 100*(1-1805/7065),
    "narrow_mac_reduction_percent": 100*(1-.293601280/1.153433600),
    "narrow_speedup": float(by_key["baseline__eager_fp32"]["p99_ms"])/float(by_key["narrow_unet__graph_fp16_half_input"]["p99_ms"]),
    "flat_speedup": float(by_key["baseline__eager_fp32"]["p99_ms"])/float(by_key["flat_d3__compiled_graph_fp16"]["p99_ms"]),
}
assert checks["rows"] == 7
assert (checks["overall_passes"], checks["brightness_and_overall_passes"], checks["stable_strict_passes"]) == (5, 3, 2)
(ROOT / "data/report_checks.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
print(json.dumps(checks, indent=2))

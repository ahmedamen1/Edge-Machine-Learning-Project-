"""Train with any installed Python (including a CUDA environment without Jupyter)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser()
parser.add_argument("experiment", choices=["baseline", "nln"])
parser.add_argument("--epochs", type=int, required=True)
parser.add_argument("--mask-mode", default="robust_weak")
args = parser.parse_args()
if args.experiment == "baseline":
    from common.hera_experiments import baseline_experiment
    baseline_experiment(epochs=args.epochs)
else:
    from common.hera_nln import nln_experiment
    nln_experiment(epochs=args.epochs, mask_mode=args.mask_mode)

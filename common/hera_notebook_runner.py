"""Notebook bridge to an existing training interpreter; installs nothing."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_experiment(name, epochs, mask_mode=None):
    python = os.environ.get("HERA_TRAIN_PYTHON", sys.executable)
    command = [python, "-X", "utf8", str(ROOT / "scripts/run_experiment.py"), name, "--epochs", str(epochs)]
    if mask_mode:
        command += ["--mask-mode", mask_mode]
    print("Training interpreter:", python, flush=True)
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError(f"Training subprocess failed with code {process.returncode}")
    file = "baseline_results.json" if name == "baseline" else f"nln_{mask_mode}_results.json"
    return json.loads((ROOT / "results/deduplicated" / file).read_text(encoding="utf-8"))

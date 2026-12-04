"""Memory-bounded training and evaluation shared by the corrected HERA notebooks."""
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "results" / "deduplicated"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
AP_PIXELS = 2_000_000


def environment(seed=0):
    if os.environ.get("FASTML_SYNTHETIC") == "1" or os.environ.get("FASTML_FAST") == "1":
        raise RuntimeError("Real experiments require FASTML_SYNTHETIC and FASTML_FAST to be disabled.")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("HERA_THREADS", "4")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = dict(seed=seed, python=sys.version.split()[0], interpreter=sys.executable, numpy=np.__version__, torch=str(torch.__version__),
                device=device, hardware=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                threads=torch.get_num_threads(), ap_pixels=AP_PIXELS, protocol="mask_grouped")
    print(json.dumps(info, indent=2), flush=True)
    return device, info


def cached_split(split):
    """Keep arrays on disk, with cache keys tied to source and retained indices."""
    from capstone.data import fetch
    from capstone.data.hera import CHIT, NAME, KEYS, build, load
    from capstone.data.hera_integrity import build_grouped_dataset, file_sha256
    source = fetch.get_npz(CHIT, NAME, KEYS, build)
    folder = source.parent / "grouped_cache"
    manifest = source.with_name("grouped_split.json")
    paths = [folder / f"{kind}_{split}.npy" for kind in ("X", "y")]
    if not manifest.exists() or not all(p.exists() for p in paths):
        build_grouped_dataset(source)
    if json.loads(manifest.read_text())["source_sha256"] != file_sha256(source):
        raise ValueError("HERA source changed: rebuild grouped data")
    return tuple(np.load(p, mmap_mode="r") for p in paths)


def patchify(array, size):
    n, c, h, w = array.shape
    if h % size or w % size:
        raise ValueError("Patch size must divide the waterfall dimensions")
    return array.reshape(n, c, h // size, size, w // size, size).transpose(0, 2, 4, 1, 3, 5).reshape(-1, c, size, size)


def unpatchify(patches, shape):
    n, c, h, w = shape
    size = patches.shape[-1]
    return patches.reshape(n, h // size, w // size, c, size, size).transpose(0, 3, 1, 4, 2, 5).reshape(shape)


def tile_batch(X, y, indices, size=128):
    # Same waterfall/row/column ordering as the original baseline's tile lambda.
    grid = X.shape[-1] // size
    xb, yb = [], []
    for index in indices:
        wf, offset = divmod(int(index), grid * grid)
        row, col = divmod(offset, grid)
        sl = np.s_[wf, :, row * size:(row + 1) * size, col * size:(col + 1) * size]
        xb.append(X[sl])
        yb.append(y[sl])
    return torch.from_numpy(np.array(xb, dtype=np.float32)), torch.from_numpy(np.array(yb, dtype=np.float32))


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class Prep(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("sd", torch.tensor(float(sd)))

    def forward(self, x):
        return (torch.log10(x + 1e-6) - self.mu) / self.sd


class TinyUNet(nn.Module):
    """Exact course baseline topology and preprocessing, with serializable statistics."""
    def __init__(self, mu, sd, c=8):
        super().__init__()
        self.prep = Prep(mu, sd)
        self.enc, self.down = block(1, c), block(c, 2 * c, stride=2)
        self.up = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(2 * c, c, 3, padding=1), nn.ReLU())
        self.dec, self.out = block(2 * c, c), nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e = self.enc(self.prep(x))
        return self.out(self.dec(torch.cat([e, self.up(self.down(e))], 1)))


def fit_baseline(model, X, y, device, epochs=8, bs=32, lr=2e-3):
    torch.manual_seed(0)
    model.to(device).train()
    count = len(X) * 16
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(count / bs))
    history = []
    for epoch in range(epochs):
        t0, total = time.perf_counter(), 0.0
        for ids in torch.randperm(count).split(bs):
            xb, yb = tile_batch(X, y, ids)
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = F.binary_cross_entropy_with_logits(out, yb, pos_weight=torch.tensor(5., device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            total += float(loss.detach()) * len(ids)
        row = dict(epoch=epoch + 1, loss=total / count, seconds=time.perf_counter() - t0)
        history.append(row)
        print(row, flush=True)
        save_json("baseline_training_progress", history)
    return model.eval(), history


@torch.inference_mode()
def predict_to_disk(model, X, name, device):
    path = ARTIFACTS / f"{name}.npy"
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=X.shape)
    model.to(device).eval()
    for i in range(len(X)):
        xb = torch.from_numpy(np.array(X[i:i + 1], dtype=np.float32)).to(device)
        out[i:i + 1] = model(xb).cpu().numpy()
    out.flush()
    return out


def flagger_to_disk(X, name):
    from capstone.data.hera import threshold_flagger
    out = np.lib.format.open_memmap(ARTIFACTS / f"{name}.npy", mode="w+", dtype=np.float32, shape=X.shape)
    for i in range(len(X)):
        out[i:i + 1] = threshold_flagger(np.array(X[i:i + 1], dtype=np.float32))
    out.flush()
    return out


def sample_pixels(y, scores, limit=AP_PIXELS):
    y, scores = y.reshape(-1), scores.reshape(-1)
    # Same deterministic pixel indices for all models on each split.
    ids = np.random.default_rng(0).choice(len(y), min(limit, len(y)), replace=False)
    return np.asarray(y[ids]), np.asarray(scores[ids], dtype=np.float32)


def confusion_grid(y, scores, thresholds):
    """Exact full-split counts with score > threshold, bounded by one waterfall."""
    thresholds = np.asarray(thresholds)
    pos, neg = np.zeros(len(thresholds) + 1, np.int64), np.zeros(len(thresholds) + 1, np.int64)
    for mask, score in zip(y, scores):
        mask = mask.ravel().astype(bool)
        values = score.ravel()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite predictions")
        bins = np.searchsorted(thresholds, values, side="left")
        pos += np.bincount(bins[mask], minlength=len(pos))
        neg += np.bincount(bins[~mask], minlength=len(neg))
    tp = np.cumsum(pos[::-1])[::-1][1:]
    fp = np.cumsum(neg[::-1])[::-1][1:]
    fn = pos.sum() - tp
    return tp, fp, fn


def choose_threshold(y, scores):
    _, sub = sample_pixels(y, scores)
    thresholds = np.unique(np.quantile(sub, np.linspace(0.5, 0.9999, 200)))
    # An additional value below the minimum supports constant-score predictors.
    thresholds = np.r_[np.nextafter(float(np.min(scores)), -np.inf), thresholds]
    tp, fp, fn = confusion_grid(y, scores, thresholds)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def metrics(y, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score
    ys, ss = sample_pixels(y, scores)
    tp, fp, fn = (int(v[0]) for v in confusion_grid(y, scores, [threshold]))
    return dict(auprc=float(average_precision_score(ys, ss)), auroc=float(roc_auc_score(ys, ss)),
                f1=2 * tp / max(1, 2 * tp + fp + fn), threshold=float(threshold),
                tp=tp, fp=fp, fn=fn, ap_pixels=len(ys), f1_pixels=int(y.size), waterfalls=len(y))


def save_json(name, value):
    path = ARTIFACTS / f"{name}.json"
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    return path


def baseline_experiment(epochs=8):
    device, info = environment()
    t0 = time.perf_counter()
    Xtr, ytr = cached_split("train")
    lx = np.log10(np.array(Xtr[:, :, ::8, ::8], dtype=np.float32) + 1e-6)
    mu, sd = float(lx.mean()), float(lx.std())
    del lx
    model = TinyUNet(mu, sd)
    from common.budget import profile
    cost = profile(model, (1, 512, 512), bytes_per_weight=4, bytes_per_act=4)
    print("Baseline cost:", {k: v for k, v in cost.items() if k != "layers"}, flush=True)
    model, history = fit_baseline(model, Xtr, ytr, device, epochs=epochs)
    torch.save(dict(state_dict=model.cpu().state_dict(), mu=mu, sd=sd, environment=info,
                    history=history), ARTIFACTS / "baseline.pt")
    del Xtr, ytr
    gc.collect()
    Xva, yva = cached_split("val")
    va = predict_to_disk(model, Xva, "baseline_val_scores", device)
    threshold, _ = choose_threshold(yva, va)
    val_metric = metrics(yva, va, threshold)
    fva = flagger_to_disk(Xva, "flagger_val_scores")
    flag_threshold, _ = choose_threshold(yva, fva)
    flag_val = metrics(yva, fva, flag_threshold)
    # Freeze both thresholds before any test prediction or metric.
    save_json("baseline_frozen_validation", dict(network=val_metric, flagger=flag_val))
    del Xva, yva, va, fva
    gc.collect()
    Xte, yte = cached_split("test")
    te = predict_to_disk(model, Xte, "baseline_test_scores", device)
    test_metric = metrics(yte, te, threshold)
    fte = flagger_to_disk(Xte, "flagger_test_scores")
    flag_test = metrics(yte, fte, flag_threshold)
    from common.timing import measure, cpu_call, gpu_call
    x1 = torch.from_numpy(np.array(Xte[:1], dtype=np.float32))
    model.to(device).eval()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        latency = measure(gpu_call(model, x1), cuda=True, n=100, warmup=10, repeats=3)
        gpu_peak_bytes = torch.cuda.max_memory_allocated()
    else:
        torch.set_num_threads(1)
        latency = measure(cpu_call(model, x1), n=50, warmup=5, repeats=3)
        gpu_peak_bytes = None
    result = dict(environment=info, epochs=epochs, normalization=dict(mu=mu, sd=sd), history=history,
                  train_waterfalls=len(cached_split("train")[0]), validation=val_metric, test=test_metric,
                  flagger_validation=flag_val, flagger_test=flag_test, cost=cost,
                  latency={**latency, "device": device, "threads": 1 if device == "cpu" else info["threads"],
                           "target_verified": device == "cuda" and "T4" in info["hardware"]},
                  gpu_peak_bytes=gpu_peak_bytes, seconds=time.perf_counter() - t0)
    save_json("baseline_results", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cost", "history")}, indent=2), flush=True)
    return result

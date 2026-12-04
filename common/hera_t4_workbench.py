"""Standalone definitions embedded into the Colab notebook by its builder.

No imports from this repository: copying the notebook alone is sufficient.
Sections marked # %% become separate notebook cells.
"""
# %% Imports and reproducibility
import copy
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import threading
import time
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SOURCE_URL = "https://github.com/SagarA17/aims-fastml-labs/releases/download/data-capstone-v1/hera.npz"
SOURCE_SHA256 = "d59dcc73c3f635bf3ab4b858a24c599b962dc8c2791d8d8c741c63dfc4bb89b0"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_config(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def implementation_stamp():
    if "WORKBENCH_SOURCE_SHA" in globals():
        return WORKBENCH_SOURCE_SHA
    return sha_file(__file__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_cuda():
    gc.collect()
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# %% Data integrity and independent mask-pattern groups
def acquire_data(folder, local_source=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(local_source) if local_source else folder / "hera.npz"
    if not source.exists():
        print("Downloading real HERA source (~114 MB)...", flush=True)
        part = source.with_suffix(".part")
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "HERA-T4-workbench"})
        with urllib.request.urlopen(request, timeout=90) as response, part.open("wb") as stream:
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
        part.replace(source)
    actual = sha_file(source)
    if actual != SOURCE_SHA256:
        raise ValueError(f"Unexpected source SHA256 {actual}; investigate before changing the split.")
    return source


def prepare_data(source, folder, protocol="mask_grouped"):
    """Source labels define a split only; model fitting never uses held-out labels."""
    if protocol not in ("mask_grouped", "published"):
        raise ValueError("Choose mask_grouped or published explicitly")
    folder = Path(folder) / protocol
    folder.mkdir(parents=True, exist_ok=True)
    signature = digest_config(dict(source=sha_file(source), protocol=protocol, split_seed=0, version=1))
    manifest_path = folder / "split_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except (ValueError, OSError):
            manifest = {}
        paths = [folder / f"{k}_{s}.npy" for s in ("train", "val", "test") for k in ("X", "y")]
        if manifest.get("signature") == signature and all(p.exists() for p in paths):
            return {s: tuple(np.load(folder / f"{k}_{s}.npy", mmap_mode="r") for k in ("X", "y"))
                    for s in ("train", "val", "test")}, manifest
    # An interrupted rebuild must never leave an old success manifest alongside
    # newly truncated/partially written arrays.
    manifest_path.unlink(missing_ok=True)
    seen, rows, raw_counts = {}, [], {}
    with np.load(source, allow_pickle=False) as z:
        for original in ("train", "val", "test"):
            X, y = z[f"X_{original}"], z[f"y_{original}"]
            raw_counts[original] = len(X)
            if X.shape != y.shape or X.shape[1:] != (1, 512, 512):
                raise ValueError("Unexpected source array shapes")
            for i, (x, mask) in enumerate(zip(X, y)):
                if not np.isfinite(x).all() or np.any(x < 0) or not np.isin(mask, [0, 1]).all():
                    raise ValueError("Invalid source amplitudes or labels")
                h = hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()
                mh = hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()
                duplicate = h in seen
                if duplicate and seen[h] != mh:
                    raise ValueError("Same input has conflicting masks")
                seen[h] = mh
                rows.append(dict(original_split=original, original_index=i, input_hash=h,
                                 mask_group=mh, retained=(not duplicate or protocol == "published")))
            del X, y
    groups = np.array(sorted({r["mask_group"] for r in rows if r["retained"]}))
    order = np.random.default_rng(0).permutation(len(groups))
    ntest, nval = max(1, round(.2 * len(groups))), max(1, round(.1 * len(groups)))
    assignments = {}
    for split, idx in [("test", order[:ntest]), ("val", order[ntest:ntest+nval]), ("train", order[ntest+nval:])]:
        assignments.update({str(groups[j]): split for j in idx})
    for row in rows:
        row["split"] = (assignments[row["mask_group"]] if protocol == "mask_grouped" else row["original_split"]) if row["retained"] else "removed"
    selected = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    caches = {}
    for s, records in selected.items():
        for kind, dtype in [("X", np.float16), ("y", np.uint8)]:
            caches[kind, s] = np.lib.format.open_memmap(folder / f"{kind}_{s}.npy", mode="w+", dtype=dtype,
                                                       shape=(len(records), 1, 512, 512))
    with np.load(source, allow_pickle=False) as z:
        for original in ("train", "val", "test"):
            for kind in ("X", "y"):
                source_array = z[f"{kind}_{original}"]
                for s, records in selected.items():
                    for j, row in enumerate(records):
                        if row["original_split"] == original:
                            caches[kind, s][j] = source_array[row["original_index"]]
                del source_array
    for array in caches.values():
        array.flush()
    overlaps = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for key in ("input_hash", "mask_group"):
            overlaps[f"{a}_{b}_{key}"] = len({r[key] for r in selected[a]} & {r[key] for r in selected[b]})
    if protocol == "mask_grouped":
        assert not any(overlaps.values())
    manifest = dict(signature=signature, source_sha256=sha_file(source), protocol=protocol, seed=0,
                    original_counts=raw_counts, unique_inputs=len(seen), removed=len(rows)-sum(map(len, selected.values())),
                    splits={s: dict(n=len(records), mask_groups=len({r["mask_group"] for r in records}),
                                    rfi_fraction=float(caches["y", s].mean())) for s, records in selected.items()},
                    overlaps=overlaps, independent_patterns=(not any(overlaps.values())),
                    limit="Mask patterns are grouping proxies; true simulation identifiers are unavailable.")
    with (folder / "original_row_mapping.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(manifest_path, manifest)
    del caches
    return {s: tuple(np.load(folder / f"{k}_{s}.npy", mmap_mode="r") for k in ("X", "y"))
            for s in selected}, manifest


# %% Model family: preprocessing remains inside every exported/timed forward
class InputPrep(nn.Module):
    def __init__(self, mu, sd, norm="global"):
        super().__init__()
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("sd", torch.tensor(float(sd)))
        self.norm = norm

    def forward(self, x):
        z = torch.log10(x.float().clamp_min(0) + 1e-6)
        if self.norm == "instance":
            sub = z[:, :, ::4, ::4]
            m = sub.mean((2, 3), keepdim=True)
            scale = ((sub-m).square().mean((2, 3), keepdim=True) + 1e-4).sqrt()
            return ((z-m)/scale).clamp(-8, 12)
        return (z-self.mu)/self.sd


def conv_block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class OneLevelUNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.enc, self.down = conv_block(1, c), conv_block(c, 2*c, stride=2)
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(2*c, c, 3, padding=1), nn.ReLU())
        self.dec, self.out = conv_block(2*c, c), nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e = self.enc(x)
        return self.out(self.dec(torch.cat([e, self.up(self.down(e))], dim=1)))


class DensePixels(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(a, b, 3, padding=1) for a, b in zip([1]+list(widths[:-1]), widths)])
        self.out = nn.Conv2d(widths[-1], 1, 1)

    def forward(self, x):
        for layer in self.layers:
            x = F.relu(layer(x))
        return self.out(x)


class SeparablePixels(nn.Module):
    def __init__(self, c, depth):
        super().__init__()
        self.stem = nn.Conv2d(1, c, 3, padding=1)
        layers = []
        for _ in range(depth-1):
            layers += [nn.Conv2d(c, c, 3, padding=1, groups=c), nn.ReLU(), nn.Conv2d(c, c, 1), nn.ReLU()]
        self.layers, self.out = nn.Sequential(*layers), nn.Conv2d(c, 1, 1)

    def forward(self, x):
        return self.out(self.layers(F.relu(self.stem(x))))


class EarlyDownsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.low = nn.Sequential(nn.Conv2d(1, c, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, 1, 1))
        self.fine = nn.Conv2d(1, 1, 1)

    def forward(self, x):
        low = self.low(x)
        return self.fine(x) + F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)


class Segmenter(nn.Module):
    def __init__(self, cfg, mu, sd):
        super().__init__()
        self.cfg = dict(cfg)
        self.register_buffer("_cast_anchor", torch.empty(0), persistent=False)
        self.prep = InputPrep(mu, sd, cfg.get("norm", "global"))
        self.scale = float(cfg.get("scale", 1))
        kind, c = cfg["kind"], cfg["width"]
        if kind == "unet":
            self.body = OneLevelUNet(c)
        elif kind == "flat":
            self.body = DensePixels(cfg.get("widths", [c]*cfg.get("depth", 3)))
        elif kind == "separable":
            self.body = SeparablePixels(c, cfg.get("depth", 3))
        elif kind == "early":
            self.body = EarlyDownsample(c)
        else:
            raise ValueError(kind)

    def forward(self, x):
        size = x.shape[-2:]
        z = self.prep(x)
        if self.scale != 1:
            z = F.interpolate(z, scale_factor=self.scale, mode="bilinear", align_corners=False)
        z = z.to(self._cast_anchor.dtype)
        out = self.body(z)
        if self.scale != 1:
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
        return out


def model_cost(model, shape=(1, 512, 512)):
    """Same Conv/Linear MAC convention as common/budget.py; not a memory measurement."""
    macs, largest = [], []
    def hook(layer, inputs, out):
        if isinstance(layer, nn.Conv2d):
            macs.append(out.numel() * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size))
        elif isinstance(layer, nn.Linear):
            macs.append(layer.in_features * out.numel())
        largest.append((inputs[0].numel()+out.numel())*4)
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.inference_mode():
            model.cpu().float().eval()(torch.ones(1, *shape))
    finally:
        for h in handles:
            h.remove()
    return dict(params=sum(p.numel() for p in model.parameters()), macs=sum(macs),
                layer_activation_proxy_bytes=max(largest), weight_bytes_fp32=sum(p.numel()*4 for p in model.parameters()))


# %% Real channel pruning: remove filters and all affected downstream channels
def important_channels(conv, n):
    rank = conv.weight.detach().abs().sum((1, 2, 3)).argsort(descending=True)[:n]
    return rank.sort().values.cpu()


def copy_conv(source, target, outputs, inputs):
    with torch.no_grad():
        target.weight.copy_(source.weight.detach().cpu()[outputs][:, inputs])
        if source.bias is not None:
            target.bias.copy_(source.bias.detach().cpu()[outputs])


def structured_prune(model, keep):
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")
    old = copy.deepcopy(model).cpu().float().eval()
    cfg = dict(old.cfg)
    mu, sd = old.prep.mu.item(), old.prep.sd.item()
    if cfg["kind"] == "flat":
        widths = [max(2, round(layer.out_channels*keep)) for layer in old.body.layers]
        cfg.update(width=widths[0], widths=widths, depth=len(widths))
        new = Segmenter(cfg, mu, sd)
        previous = torch.arange(1)
        for a, b in zip(old.body.layers, new.body.layers):
            selected = important_channels(a, b.out_channels)
            copy_conv(a, b, selected, previous)
            previous = selected
        copy_conv(old.body.out, new.body.out, torch.arange(1), previous)
    elif cfg["kind"] == "unet":
        cfg["width"] = max(2, round(cfg["width"]*keep))
        new = Segmenter(cfg, mu, sd)
        a, b = old.body, new.body
        e0 = important_channels(a.enc[0], b.enc[0].out_channels)
        e = important_channels(a.enc[2], b.enc[2].out_channels)
        d0 = important_channels(a.down[0], b.down[0].out_channels)
        d = important_channels(a.down[2], b.down[2].out_channels)
        u = important_channels(a.up[1], b.up[1].out_channels)
        dec0 = important_channels(a.dec[0], b.dec[0].out_channels)
        dec = important_channels(a.dec[2], b.dec[2].out_channels)
        for x, y, oi, ii in [(a.enc[0], b.enc[0], e0, torch.arange(1)), (a.enc[2], b.enc[2], e, e0),
                              (a.down[0], b.down[0], d0, e), (a.down[2], b.down[2], d, d0),
                              (a.up[1], b.up[1], u, d),
                              (a.dec[0], b.dec[0], dec0, torch.cat([e, a.enc[2].out_channels+u])),
                              (a.dec[2], b.dec[2], dec, dec0), (a.out, b.out, torch.arange(1), dec)]:
            copy_conv(x, y, oi, ii)
    else:
        raise ValueError("Physical pruning is implemented for flat CNN and one-level U-Net")
    new.eval()
    if keep < 1:
        assert sum(p.numel() for p in new.parameters()) < sum(p.numel() for p in old.parameters())
    return new


# %% Pixel metrics: fixed sample for AP; full split for F1; validation thresholds only
def ap_sample(y, score, count=2_000_000):
    from sklearn.metrics import average_precision_score
    labels, values = np.asarray(y).reshape(-1), np.asarray(score).reshape(-1)
    idx = np.random.default_rng(0).choice(len(labels), len(labels) if count is None else min(count, len(labels)), replace=False)
    return float(average_precision_score(labels[idx], values[idx]))


def confusion(y, score, thresholds):
    thresholds = np.asarray(thresholds)
    pos, neg = np.zeros(len(thresholds)+1, np.int64), np.zeros(len(thresholds)+1, np.int64)
    for label, values in zip(y, score):
        label, values = label.reshape(-1).astype(bool), values.reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite logits")
        b = np.searchsorted(thresholds, values, side="left")
        pos += np.bincount(b[label], minlength=len(pos))
        neg += np.bincount(b[~label], minlength=len(neg))
    tp, fp = np.cumsum(pos[::-1])[::-1][1:], np.cumsum(neg[::-1])[::-1][1:]
    return tp, fp, pos.sum()-tp


def validation_threshold(y, score):
    flat = np.asarray(score).reshape(-1)
    idx = np.random.default_rng(0).choice(len(flat), min(2_000_000, len(flat)), replace=False)
    ts = np.unique(np.quantile(flat[idx], np.linspace(.5, .9999, 250)))
    ts = np.r_[np.nextafter(float(flat.min()), -np.inf), ts]
    tp, fp, fn = confusion(y, score, ts)
    f = 2*tp / np.maximum(1, 2*tp+fp+fn)
    j = int(np.argmax(f))
    return float(ts[j]), float(f[j])


def score_metrics(y, scores, threshold, ap_pixels=2_000_000):
    tp, fp, fn = (int(a[0]) for a in confusion(y, scores, [threshold]))
    return dict(auprc=ap_sample(y, scores, ap_pixels), f1=2*tp/max(1, 2*tp+fp+fn),
                threshold=float(threshold), tp=tp, fp=fp, fn=fn,
                ap_pixels=int(y.size) if ap_pixels is None else min(ap_pixels, int(y.size)), f1_pixels=int(y.size), waterfalls=len(y))


def brightness_groups(X, train_cut):
    medians = np.array([float(np.median(np.log10(np.asarray(a[:, ::8, ::8], np.float32)+1e-6))) for a in X])
    return medians, {"faint": np.flatnonzero(medians <= train_cut), "bright": np.flatnonzero(medians > train_cut)}


def per_brightness_metrics(X, y, scores, threshold, cut, ap_pixels):
    _, groups = brightness_groups(X, cut)
    result = {}
    for name, ids in groups.items():
        if len(ids):
            result[name] = score_metrics(y[ids], scores[ids], threshold, ap_pixels)
    return result


# %% Runtime adapters: same raw host fp32 -> host fp32 logits contract
def deployment_copy(cpu_model, precision, device, channels_last=False):
    if precision not in ("fp32", "fp16"):
        raise ValueError("Deployment precision must be fp32 or fp16")
    model = copy.deepcopy(cpu_model).to(device).float().eval()
    dtype = torch.float16 if precision == "fp16" else torch.float32
    # Cast only convolution weights and their input anchor. Casting the entire
    # module to half then restoring prep.float() would round mu/sd irreversibly.
    model.body.to(dtype=dtype)
    model._cast_anchor = model._cast_anchor.to(dtype=dtype)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    return model


class TorchRuntime:
    def __init__(self, cpu_model, variant, sample):
        self.variant = dict(variant)
        self.dtype = torch.float16 if variant.get("precision") == "fp16" else torch.float32
        self.host_dtype = torch.float16 if variant.get("half_input_transfer", False) else torch.float32
        self.model = deployment_copy(cpu_model, variant.get("precision", "fp32"), "cuda", variant.get("channels_last", False))
        self.host_in = torch.empty((1, 1, 512, 512), dtype=self.host_dtype, pin_memory=True)
        self.host_out = torch.empty((1, 1, 512, 512), dtype=torch.float32, pin_memory=True)
        self.device_in = torch.empty_like(self.host_in, device="cuda")
        self.host_in.copy_(sample)
        self.device_in.copy_(self.host_in, non_blocking=True)
        torch.cuda.synchronize()
        self.graph, self.graph_output = None, None
        if variant.get("compile"):
            # Manual graph combinations require compilation without an inner graph.
            self.model = torch.compile(self.model, fullgraph=True, options={"triton.cudagraphs": False})
        with torch.inference_mode():
            self.model(self.device_in)
            torch.cuda.synchronize()
            if variant.get("graph"):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        self.model(self.device_in)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    # Both memcpy nodes use fixed pinned host buffers. Actual
                    # new raw data is staged into host_in on every timed call.
                    self.device_in.copy_(self.host_in, non_blocking=True)
                    self.graph_output = self.model(self.device_in).float()
                    self.host_out.copy_(self.graph_output, non_blocking=True)
                torch.cuda.synchronize()

    @torch.inference_mode()
    def __call__(self, raw):
        if tuple(raw.shape) != (1, 1, 512, 512) or raw.device.type != "cpu" or raw.dtype != torch.float32:
            raise ValueError("Runtime contract requires one full raw fp32 CPU waterfall")
        self.host_in.copy_(raw)  # includes staging and optional CPU fp32 -> fp16 cast
        if self.graph is not None:
            self.graph.replay()
        else:
            self.device_in.copy_(self.host_in, non_blocking=True)
            out = self.model(self.device_in).float()
            self.host_out.copy_(out, non_blocking=True)
        torch.cuda.synchronize()  # wait until the complete host result is available
        return self.host_out.numpy()

    def close(self):
        self.graph = self.graph_output = self.model = self.device_in = self.host_in = self.host_out = None


class ExportFP32Output(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).float()


class OrtRuntime:
    def __init__(self, cpu_model, variant, sample, export_path):
        import onnx
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDA provider unavailable; CPU fallback is not a GPU result")
        model = deployment_copy(cpu_model, variant.get("precision", "fp32"), "cpu")
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(ExportFP32Output(model), sample, str(export_path), input_names=["raw"],
                          output_names=["logits"], opset_version=17, dynamo=False)
        onnx.checker.check_model(str(export_path))
        del model
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        provider = dict(device_id=0, gpu_mem_limit=512_000_000, arena_extend_strategy="kSameAsRequested",
                        cudnn_conv_algo_search="HEURISTIC", cudnn_conv_use_max_workspace="0",
                        use_tf32="0",
                        user_compute_stream=str(torch.cuda.current_stream().cuda_stream))
        self.session = ort.InferenceSession(str(export_path), sess_options=options,
                                             providers=[("CUDAExecutionProvider", provider)])
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime did not activate CUDA")
        self.io = None
        self.host_in = torch.empty((1, 1, 512, 512), dtype=torch.float32, pin_memory=True)
        self.host_out = torch.empty_like(self.host_in, pin_memory=True)
        self.device_in = self.device_out = None
        if variant.get("io_binding"):
            self.device_in = torch.empty_like(self.host_in, device="cuda")
            self.device_out = torch.empty_like(self.host_out, device="cuda")
            self.io = self.session.io_binding()
            self.io.bind_input("raw", "cuda", 0, np.float32, tuple(self.device_in.shape), self.device_in.data_ptr())
            self.io.bind_output("logits", "cuda", 0, np.float32, tuple(self.device_out.shape), self.device_out.data_ptr())
        self.providers = self.session.get_providers()
        self.export_path = str(export_path)

    @torch.inference_mode()
    def __call__(self, raw):
        if tuple(raw.shape) != (1, 1, 512, 512) or raw.device.type != "cpu" or raw.dtype != torch.float32:
            raise ValueError("ORT also requires one raw fp32 CPU waterfall")
        self.host_in.copy_(raw)
        if self.io is None:
            # CPU input/output session.run includes its internal H2D and D2H copies.
            result = self.session.run(["logits"], {"raw": self.host_in.numpy()})[0]
            torch.cuda.synchronize()
            return result
        self.device_in.copy_(self.host_in, non_blocking=True)
        self.session.run_with_iobinding(self.io)
        self.host_out.copy_(self.device_out, non_blocking=True)
        torch.cuda.synchronize()
        return self.host_out.numpy()

    def close(self):
        self.io = self.session = self.device_in = self.device_out = self.host_in = self.host_out = None


def make_runtime(model, variant, sample, export_path):
    if variant["backend"] == "onnxruntime":
        return OrtRuntime(model, variant, sample, export_path)
    if variant["backend"] == "torch":
        return TorchRuntime(model, variant, sample)
    raise ValueError("Unknown runtime backend")


@torch.inference_mode()
def runtime_scores(runtime, X):
    scores = np.empty(X.shape, dtype=np.float32)
    for i in range(len(X)):
        raw = torch.from_numpy(np.array(X[i:i+1], dtype=np.float32))
        scores[i:i+1] = runtime(raw)
    return scores


def runtime_parity(runtime, model, X, variant):
    """Check two different waterfalls against matching eager precision before timing."""
    ids = [0, len(X)-1]
    dtype = torch.float16 if variant.get("precision") == "fp16" else torch.float32
    ref = deployment_copy(model, variant.get("precision", "fp32"), "cuda", variant.get("channels_last", False))
    max_error = 0.
    with torch.inference_mode():
        for i in ids:
            raw = torch.from_numpy(np.array(X[i:i+1], dtype=np.float32))
            wire = raw.half() if variant.get("half_input_transfer") else raw
            expected = ref(wire.cuda()).float().cpu().numpy()
            actual = runtime(raw).copy()
            np.testing.assert_allclose(actual, expected, rtol=.02 if dtype == torch.float16 else .002,
                                       atol=.2 if dtype == torch.float16 else .02)
            max_error = max(max_error, float(np.max(np.abs(actual-expected))))
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    return max_error


# %% Transfer-inclusive timing and conservative memory accounting
def course_measure(fn, cuda=False, n=1000, warmup=100, repeats=5):
    """Same timing definition as common/timing.measure; also preserve round p99s."""
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    meds, p99s, rows = [], [], []
    for _ in range(repeats):
        elapsed = np.empty(n)
        for j in range(n):
            t0 = time.perf_counter()
            fn()
            if cuda:
                torch.cuda.synchronize()
            elapsed[j] = (time.perf_counter()-t0)*1e6
        meds.append(float(np.median(elapsed)))
        p99s.append(float(np.percentile(elapsed, 99)))
        rows.append(elapsed.tolist())
    return dict(median_us=float(np.median(meds)), p99_us=float(np.median(p99s)),
                worst_round_p99_us=max(p99s), round_p99_us=p99s, raw_us=rows,
                calls_per_round=n, repeats=repeats, warmup=warmup)


def process_gpu_memory():
    """NVML process usage, otherwise a conservative whole-device upper bound."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        values = [int(p.usedGpuMemory) for p in processes if p.pid == os.getpid() and 0 < p.usedGpuMemory < 1 << 60]
        if values:
            return max(values), "NVML process"
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used), "NVML whole-device upper bound"
    except Exception:
        free, total = torch.cuda.mem_get_info()
        return int(total-free), "CUDA whole-device upper bound"


def memory_probe(runtime, raw, calls=100):
    # A separate phase avoids adding a sampler thread to the latency measurement.
    observed, non_torch, sources = [], [], set()
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            value, source = process_gpu_memory()
            observed.append(value)
            non_torch.append(max(0, value-int(torch.cuda.memory_reserved())))
            sources.add(source)
            stop.wait(.001)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        for _ in range(calls):
            runtime(raw)
    finally:
        stop.set()
        sampler.join()
    value, source = process_gpu_memory()
    observed.append(value)
    non_torch.append(max(0, value-int(torch.cuda.memory_reserved())))
    sources.add(source)
    reserved = int(torch.cuda.max_memory_reserved())
    allocated = int(torch.cuda.max_memory_allocated())
    # Add the untracked context/native estimate to the allocator peak, instead
    # of taking their maximum and potentially hiding a brief PyTorch peak.
    bound = max(max(observed), max(non_torch)+reserved)
    return dict(memory_bytes=bound, torch_peak_allocated_bytes=allocated,
                torch_peak_reserved_bytes=reserved, observed_device_or_process_peak=max(observed),
                estimated_non_torch_bytes=max(non_torch),
                memory_source="; ".join(sorted(sources)),
                memory_limit_note="Includes retained runtime pools/context via device/process sampling; brief native transients can be missed.")


def measure_runtime(runtime, X, timing):
    # Stage only data-format decoding before timing: contract input is already fp32.
    medians = np.array([np.median(np.log10(np.asarray(a[:, ::8, ::8], np.float32)+1e-6)) for a in X])
    indices = np.argsort(medians)[np.linspace(0, len(X)-1, min(12, len(X)), dtype=int)]
    inputs = [torch.from_numpy(np.array(X[i:i+1], dtype=np.float32)) for i in indices]
    cursor = 0
    def call():
        nonlocal cursor
        runtime(inputs[cursor % len(inputs)])
        cursor += 1
    result = course_measure(call, n=timing["n"], warmup=timing["warmup"], repeats=timing["repeats"])
    result.update(memory_probe(runtime, inputs[0], calls=timing.get("memory_calls", 50)))
    return result


def screen_variant(record, variant, data, output, ap_pixels, brightness_cut, timing, split_signature):
    output = Path(output)
    key = f"{record['name']}__{variant['name']}"
    folder = output / "deployments" / key
    folder.mkdir(parents=True, exist_ok=True)
    metadata = dict(design=record["name"], variant=variant, checkpoint=record["checkpoint"],
                    model_fingerprint=record["fingerprint"], split_signature=split_signature,
                    device=torch.cuda.get_device_name(0), torch=str(torch.__version__))
    runtime, model = None, None
    t0 = time.perf_counter()
    print("Preparing deployment:", key, "(compilation/export/capture may take time)", flush=True)
    try:
        clear_cuda()
        model = checkpoint_model(record)
        sample = torch.from_numpy(np.array(data["val"][0][:1], dtype=np.float32))
        runtime = make_runtime(model, variant, sample, folder / "model.onnx")
        cold_seconds = time.perf_counter()-t0
        parity = runtime_parity(runtime, model, data["val"][0], variant)
        scores = runtime_scores(runtime, data["val"][0])
        threshold, _ = validation_threshold(data["val"][1], scores)
        validation = score_metrics(data["val"][1], scores, threshold, ap_pixels)
        groups = per_brightness_metrics(*data["val"], scores, threshold, brightness_cut, ap_pixels)
        latency = measure_runtime(runtime, data["val"][0], timing)
        raw_latency = latency.pop("raw_us")
        np.save(folder / "screen_latency_us.npy", np.asarray(raw_latency))
        result = dict(key=key, status="ok", **metadata, validation=validation, brightness=groups,
                      latency=latency, setup_seconds=cold_seconds, max_parity_logit_error=parity,
                      descriptor_path=str(folder / "screen.json"))
        print(key, "val AP", round(validation["auprc"], 5), "p99 ms", round(latency["p99_us"]/1000, 3), flush=True)
    except Exception as error:
        result = dict(key=key, status="failed", **metadata, error=f"{type(error).__name__}: {str(error)[:1600]}")
        print("Recorded failed variant:", key, result["error"], flush=True)
    finally:
        if runtime is not None:
            runtime.close()
        del runtime, model
        clear_cuda()
    write_json(folder / "screen.json", result)
    return result


# %% Training with epoch checkpoints and validation-only model selection
def make_tiles(X, y, ids, tile=128):
    grid = X.shape[-1] // tile
    xs, ys = [], []
    for index in ids:
        wf, offset = divmod(int(index), grid*grid)
        row, col = divmod(offset, grid)
        sl = np.s_[wf, :, row*tile:(row+1)*tile, col*tile:(col+1)*tile]
        xs.append(X[sl])
        ys.append(y[sl])
    return torch.from_numpy(np.array(xs, np.float32)), torch.from_numpy(np.array(ys, np.float32))


@torch.inference_mode()
def eager_scores(model, X, device="cuda"):
    model.to(device).float().eval()
    output = np.empty(X.shape, dtype=np.float32)
    for i in range(len(X)):
        raw = torch.from_numpy(np.array(X[i:i+1], dtype=np.float32)).to(device)
        output[i:i+1] = model(raw).float().cpu().numpy()
    return output


def checkpoint_model(record):
    payload = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    model = Segmenter(payload["model_cfg"], **payload["normalization"])
    model.load_state_dict(payload["weights"])
    return model.eval()


def train_design(name, cfg, data, normalization, train_cfg, output, split_signature, initial=None):
    """Resume only an identical experiment; best checkpoint selected by validation AP."""
    output = Path(output)
    specification = dict(name=name, cfg=cfg, normalization=normalization, training=train_cfg,
                         split=split_signature, implementation=implementation_stamp(), torch=str(torch.__version__), numpy=np.__version__,
                         sample_counts={s: len(a[0]) for s, a in data.items()},
                         initial_weights=(digest_config({k: v.detach().cpu().numpy().tobytes().hex()
                                           for k, v in initial.state_dict().items()}) if initial is not None else None))
    fingerprint = digest_config(specification)
    folder = output / "models" / f"{name}_{fingerprint}"
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "record.json"
    if result_path.exists():
        print("Reuse completed matching experiment:", name, fingerprint, flush=True)
        return json.loads(result_path.read_text())
    seed_all(train_cfg["seed"])
    model = copy.deepcopy(initial) if initial is not None else Segmenter(cfg, **normalization)
    model = model.cuda().float().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    X, y = data["train"]
    Xva, yva = data["val"]
    ntiles = len(X)*(512//train_cfg["tile"])**2
    steps = math.ceil(ntiles/train_cfg["batch_size"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, train_cfg["epochs"]*steps)
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["amp"])
    generator = torch.Generator().manual_seed(train_cfg["seed"])
    latest, best_path = folder / "latest.pt", folder / "best.pt"
    start, best_ap, history = 0, -1., []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume fingerprint mismatch")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator_state"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start, best_ap, history = state["epoch"], state["best_ap"], state["history"]
        print("Resuming", name, "after epoch", start, flush=True)
    for epoch in range(start, train_cfg["epochs"]):
        t0, total = time.perf_counter(), 0.
        model.train()
        for ids in torch.randperm(ntiles, generator=generator).split(train_cfg["batch_size"]):
            xb, yb = make_tiles(X, y, ids, train_cfg["tile"])
            xb, yb = xb.cuda(), yb.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=train_cfg["amp"]):
                loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=torch.tensor(train_cfg["pos_weight"], device="cuda"))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += float(loss.detach())*len(ids)
        val_ap = None
        if epoch == 0 or (epoch+1) % train_cfg["validate_every"] == 0 or epoch+1 == train_cfg["epochs"]:
            validation = eager_scores(model, Xva)
            val_ap = ap_sample(yva, validation, train_cfg["ap_pixels"])
            if val_ap > best_ap:
                best_ap = val_ap
                atomic_torch_save(dict(weights={k: v.detach().cpu() for k, v in model.state_dict().items()}, model_cfg=cfg,
                                normalization=normalization, epoch=epoch+1, best_ap=best_ap, fingerprint=fingerprint), best_path)
            del validation
        history.append(dict(epoch=epoch+1, loss=total/ntiles, val_auprc=val_ap, seconds=time.perf_counter()-t0))
        print(name, history[-1], flush=True)
        atomic_torch_save(dict(weights={k: v.detach().cpu() for k, v in model.state_dict().items()}, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), generator_state=generator.get_state(),
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                        epoch=epoch+1, best_ap=best_ap, history=history, fingerprint=fingerprint), latest)
        write_json(folder / "history.json", history)
    del optimizer, scheduler, scaler, model
    clear_cuda()
    payload = torch.load(best_path, map_location="cpu", weights_only=True)
    best_model = Segmenter(cfg, **normalization)
    best_model.load_state_dict(payload["weights"])
    validation = eager_scores(best_model, Xva)
    threshold, _ = validation_threshold(yva, validation)
    val_metrics = score_metrics(yva, validation, threshold, train_cfg["ap_pixels"])
    best_model.cpu()
    result = dict(name=name, model_cfg=cfg, checkpoint=str(best_path), fingerprint=fingerprint,
                  training=train_cfg, best_epoch=payload["epoch"], history=history, validation=val_metrics,
                  cost=model_cost(best_model), specification=specification)
    write_json(result_path, result)
    del best_model, validation
    clear_cuda()
    return result


# %% Freeze finalists before test access; strict final timing and deployment verdicts
def choose_finalists(screens, budget, limit=2):
    candidates = [r for r in screens if r["status"] == "ok"]
    if not candidates:
        raise RuntimeError("No valid deployment variant; inspect recorded failures")
    def rank(row):
        good = row["validation"]["auprc"] >= budget["auprc"] and row["latency"]["memory_bytes"] <= budget["memory_bytes"]
        if budget.get("require_both_brightness", False):
            good = good and len(row["brightness"]) == 2 and min(r["auprc"] for r in row["brightness"].values()) >= budget["auprc"]
        return (not good, row["latency"]["p99_us"] if good else -row["validation"]["auprc"], row["latency"]["p99_us"])
    chosen, designs = [], set()
    for row in sorted(candidates, key=rank):
        if row["design"] not in designs:
            chosen.append(row)
            designs.add(row["design"])
        if len(chosen) == limit:
            break
    return chosen


def freeze_finalists(screens, output, budget, run_signature, limit=2):
    path = Path(output) / "frozen_finalists.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        if frozen["run_signature"] != run_signature:
            raise ValueError("Frozen selection belongs to a different configuration")
        print("Reusing already frozen validation-only finalists", flush=True)
        return frozen
    finalists = choose_finalists(screens, budget, limit)
    frozen = dict(run_signature=run_signature, budget=budget, selected=finalists,
                  selection="Validation AP, then measured transfer-inclusive latency and memory; distinct designs",
                  timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(path, frozen)
    return frozen


def evaluate_finalist(frozen_row, record, data, output, budget, timing, ap_pixels, brightness_cut,
                      is_t4, independent_patterns, smoke=False, save_scores=False):
    key, variant = frozen_row["key"], frozen_row["variant"]
    if frozen_row["model_fingerprint"] != record["fingerprint"]:
        raise ValueError("Frozen finalist does not match the current model checkpoint")
    folder = Path(output) / "deployments" / key
    model = checkpoint_model(record)
    runtime = None
    try:
        clear_cuda()
        sample = torch.from_numpy(np.array(data["val"][0][:1], dtype=np.float32))
        runtime = make_runtime(model, variant, sample, folder / "model.onnx")
        runtime_parity(runtime, model, data["val"][0], variant)
        # Use validation frames for latency measurement; image processing remains
        # inside the timed runtime. The test set never picks a deployment variant.
        latency = measure_runtime(runtime, data["val"][0], timing)
        np.save(folder / "final_latency_us.npy", np.asarray(latency.pop("raw_us")))
        threshold = frozen_row["validation"]["threshold"]
        scores = runtime_scores(runtime, data["test"][0])
        metrics = score_metrics(data["test"][1], scores, threshold, ap_pixels)
        brightness = per_brightness_metrics(*data["test"], scores, threshold, brightness_cut, ap_pixels)
        if save_scores:
            np.save(folder / "test_logits.npy", scores)
        ids = np.linspace(0, len(scores)-1, min(4, len(scores)), dtype=int)
        np.savez_compressed(folder / "test_examples.npz", indices=ids,
                            raw=np.array(data["test"][0][ids]), labels=np.array(data["test"][1][ids]),
                            logits=scores[ids], threshold=np.array(threshold))
        accuracy_pass = metrics["auprc"] >= budget["auprc"]
        latency_pass = latency["p99_us"] <= budget["p99_ms"]*1000
        memory_pass = latency["memory_bytes"] <= budget["memory_bytes"]
        both_brightness_pass = len(brightness) == 2 and min(r["auprc"] for r in brightness.values()) >= budget["auprc"]
        result = dict(key=key, design=record["name"], variant=variant, test=metrics, brightness=brightness,
                      latency=latency, validation_threshold=threshold, checkpoint=record["checkpoint"],
                      device=torch.cuda.get_device_name(0), is_t4=is_t4, independent_patterns=independent_patterns,
                      accuracy_pass=accuracy_pass, latency_pass=latency_pass, memory_pass=memory_pass,
                      both_brightness_pass=both_brightness_pass,
                      robust_latency_pass=latency["worst_round_p99_us"] <= budget["p99_ms"]*1000,
                      budget_verified=bool(is_t4 and not smoke and independent_patterns and accuracy_pass and latency_pass and memory_pass
                                           and (both_brightness_pass or not budget.get("require_both_brightness", False))),
                      smoke=smoke, cost=record["cost"])
        write_json(folder / "final_results.json", result)
        print(key, "test AP", round(metrics["auprc"], 5), "T4 budget verified:", result["budget_verified"], flush=True)
        return result
    finally:
        if runtime is not None:
            runtime.close()
        del model, runtime
        clear_cuda()


def persist_tables(records, screens, finals, output):
    import pandas as pd
    output = Path(output)
    training = pd.DataFrame([dict(design=r["name"], val_auprc=r["validation"]["auprc"],
                                 val_f1=r["validation"]["f1"], best_epoch=r["best_epoch"],
                                 params=r["cost"]["params"], gmac=r["cost"]["macs"]/1e9) for r in records])
    deployment = pd.DataFrame([dict(key=r["key"], design=r["design"], status=r["status"],
                                  val_auprc=r.get("validation", {}).get("auprc"),
                                  p99_ms=r.get("latency", {}).get("p99_us", float("nan"))/1000,
                                  median_ms=r.get("latency", {}).get("median_us", float("nan"))/1000,
                                  memory_mb=r.get("latency", {}).get("memory_bytes", float("nan"))/1e6,
                                  error=r.get("error", "")) for r in screens])
    final = pd.DataFrame([dict(key=r["key"], test_auprc=r["test"]["auprc"], test_f1=r["test"]["f1"],
                             median_ms=r["latency"]["median_us"]/1000, p99_ms=r["latency"]["p99_us"]/1000,
                             worst_round_p99_ms=r["latency"]["worst_round_p99_us"]/1000,
                             memory_mb=r["latency"]["memory_bytes"]/1e6,
                             accuracy_pass=r["accuracy_pass"], latency_pass=r["latency_pass"],
                             memory_pass=r["memory_pass"], t4_budget_verified=r["budget_verified"]) for r in finals])
    for name, frame in [("training_summary", training), ("deployment_validation", deployment), ("final_test_results", final)]:
        frame.to_csv(output / (name+".csv"), index=False)
    write_json(output / "all_records.json", dict(training=records, screening=screens, final=finals))
    return training, deployment, final

"""Extensions embedded after the base workbench definitions in notebook 06.

These definitions intentionally use the base notebook's Segmenter, metric,
checkpoint, and timing helpers. They contain no repository imports.
"""
import contextlib
import copy
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F


def deployment_plan():
    """The six user-requested configurations, plus an unoptimized reference."""
    return [
        dict(design="flat_d3", variant=dict(name="compiled_graph_fp16", backend="torch", precision="fp16",
                                           channels_last=True, compile=True, graph=True)),
        dict(design="flat_d3", variant=dict(name="graph_fp16", backend="torch", precision="fp16",
                                           channels_last=True, graph=True)),
        dict(design="narrow_unet", variant=dict(name="graph_fp16_half_input", backend="torch", precision="fp16",
                                               channels_last=True, graph=True, half_input_transfer=True)),
        dict(design="baseline", variant=dict(name="compiled_graph_fp16", backend="torch", precision="fp16",
                                            channels_last=True, compile=True, graph=True)),
        dict(design="flat_d3", variant=dict(name="eager_fp32", backend="torch", precision="fp32")),
        dict(design="narrow_unet", variant=dict(name="fp16_half_input", backend="torch", precision="fp16",
                                               channels_last=True, half_input_transfer=True)),
        dict(design="baseline", variant=dict(name="eager_fp32", backend="torch", precision="fp32")),
    ]


def brightness_tile_weights(map_groups, n_maps, tiles_per_map):
    """Equal total loss contribution per brightness level without dropping maps."""
    weights = np.zeros(n_maps, dtype=np.float32)
    if len(map_groups) != 2 or any(len(ids) == 0 for ids in map_groups.values()):
        raise ValueError("Both training brightness levels are required")
    for ids in map_groups.values():
        weights[ids] = n_maps / (2*len(ids))
    if not np.isclose(weights.mean(), 1) or np.any(weights <= 0):
        raise ValueError("Invalid training brightness groups")
    return torch.from_numpy(np.repeat(weights, tiles_per_map))


def weighted_tile_loss(logits, labels, weights, pos_weight):
    losses = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="none")
    return (losses.mean(dim=(1, 2, 3))*weights).mean()


def robust_checkpoint_key(overall_ap, brightness_ap):
    if set(brightness_ap) != {"faint", "bright"}:
        raise ValueError("Checkpoint selection requires both validation brightness groups")
    values = [float(overall_ap)] + [float(brightness_ap[k]) for k in ("faint", "bright")]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite checkpoint metric")
    return (min(values), float(overall_ap))


def train_onepass_design(name, cfg, data, normalization, train_cfg, output, split_signature, brightness_cut):
    """Train all maps, balance brightness loss, and checkpoint by worst-group AP."""
    output = Path(output)
    specification = dict(name=name, cfg=cfg, normalization=normalization, training=train_cfg,
                         split=split_signature, brightness_cut=brightness_cut,
                         selection="min(overall,faint,bright) validation AP; overall AP tie-break",
                         implementation=implementation_stamp(), torch=str(torch.__version__), numpy=np.__version__,
                         sample_counts={s: len(v[0]) for s, v in data.items()})
    fingerprint = digest_config(specification)
    folder = output / "models" / f"{name}_{fingerprint}"
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "record.json"
    if result_path.exists():
        print("Reusing completed matching training:", name, flush=True)
        return json.loads(result_path.read_text())
    seed_all(train_cfg["seed"])
    model = Segmenter(cfg, **normalization).cuda().float().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    X, y = data["train"]
    Xva, yva = data["val"]
    tiles_per_map = (512//train_cfg["tile"])**2
    ntiles = len(X)*tiles_per_map
    steps = math.ceil(ntiles/train_cfg["batch_size"])
    _, train_groups = brightness_groups(X, brightness_cut)
    _, val_groups = brightness_groups(Xva, brightness_cut)
    tile_weights = brightness_tile_weights(train_groups, len(X), tiles_per_map)
    if any(len(ids) == 0 for ids in val_groups.values()):
        raise ValueError("Both validation brightness levels are required")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, train_cfg["epochs"]*steps)
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["amp"])
    positive_weight = torch.tensor(train_cfg["pos_weight"], device="cuda")
    generator = torch.Generator().manual_seed(train_cfg["seed"])
    latest, best_path = folder / "latest.pt", folder / "best.pt"
    start, best_key, history = 0, (-1., -1.), []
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
        start, best_key, history = state["epoch"], tuple(state["best_key"]), state["history"]
        print("Resuming", name, "after epoch", start, flush=True)
    for epoch in range(start, train_cfg["epochs"]):
        t0, total = time.perf_counter(), 0.
        model.train()
        for ids in torch.randperm(ntiles, generator=generator).split(train_cfg["batch_size"]):
            xb, yb = make_tiles(X, y, ids, train_cfg["tile"])
            xb, yb = xb.cuda(), yb.cuda()
            # Modest amplitude augmentation preserves the complete binary mask.
            # It is training-only; inference uses the unmodified raw input.
            jitter = train_cfg.get("log10_amplitude_jitter", 0.)
            if jitter:
                gains = torch.pow(10., (2*torch.rand(len(ids), generator=generator)-1)*jitter)
                xb = xb*gains.to(device="cuda").reshape(-1, 1, 1, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=train_cfg["amp"]):
                loss = weighted_tile_loss(model(xb), yb, tile_weights[ids].cuda(), positive_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += float(loss.detach())*len(ids)
        scores = eager_scores(model, Xva)
        overall = ap_sample(yva, scores, train_cfg["ap_pixels"])
        group_ap = {k: ap_sample(yva[ids], scores[ids], train_cfg["ap_pixels"]) for k, ids in val_groups.items()}
        key = robust_checkpoint_key(overall, group_ap)
        if key > best_key:
            best_key = key
            atomic_torch_save(dict(weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                   model_cfg=cfg, normalization=normalization, epoch=epoch+1,
                                   best_key=best_key, fingerprint=fingerprint), best_path)
        del scores
        history.append(dict(epoch=epoch+1, loss=total/ntiles, val_auprc=overall,
                            faint_auprc=group_ap["faint"], bright_auprc=group_ap["bright"],
                            worst_group_auprc=key[0], seconds=time.perf_counter()-t0))
        print(name, history[-1], flush=True)
        atomic_torch_save(dict(weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                               optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                               generator_state=generator.get_state(), cpu_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state_all(), epoch=epoch+1, best_key=best_key,
                               history=history, fingerprint=fingerprint), latest)
        write_json(folder / "history.json", history)
    del optimizer, scheduler, scaler, model
    clear_cuda()
    payload = torch.load(best_path, map_location="cpu", weights_only=True)
    best_model = Segmenter(cfg, **normalization)
    best_model.load_state_dict(payload["weights"])
    scores = eager_scores(best_model, Xva)
    threshold, _ = validation_threshold(yva, scores)
    metrics = score_metrics(yva, scores, threshold, train_cfg["ap_pixels"])
    groups = per_brightness_metrics(Xva, yva, scores, threshold, brightness_cut, train_cfg["ap_pixels"])
    best_model.cpu()
    result = dict(name=name, model_cfg=cfg, checkpoint=str(best_path), fingerprint=fingerprint,
                  training=train_cfg, best_epoch=payload["epoch"], history=history, validation=metrics,
                  brightness=groups, best_key=list(payload["best_key"]),
                  cost=model_cost(best_model), specification=specification)
    write_json(result_path, result)
    del scores, best_model
    clear_cuda()
    return result


class OnePassTorchRuntime:
    """Pinned buffers and a dedicated stream; wait for this call's D2H event."""
    def __init__(self, cpu_model, variant, sample):
        self.variant = dict(variant)
        self.model = deployment_copy(cpu_model, variant.get("precision", "fp32"), "cuda",
                                     variant.get("channels_last", False))
        self.host_dtype = torch.float16 if variant.get("half_input_transfer") else torch.float32
        self.host_in = torch.empty((1, 1, 512, 512), dtype=self.host_dtype, pin_memory=True)
        self.host_out = torch.empty((1, 1, 512, 512), dtype=torch.float32, pin_memory=True)
        self.device_in = torch.empty_like(self.host_in, device="cuda")
        self.stream = torch.cuda.Stream()
        self.done = torch.cuda.Event(enable_timing=False)
        self.stream.wait_stream(torch.cuda.current_stream())
        self.graph, self.graph_output = None, None
        if variant.get("compile"):
            # Keep graph ownership here so both copies and inference are captured.
            self.model = torch.compile(self.model, fullgraph=True, mode="max-autotune-no-cudagraphs")
        self.host_in.copy_(sample)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            self.device_in.copy_(self.host_in, non_blocking=True)
            for _ in range(5):
                out = self.model(self.device_in).float()
                self.host_out.copy_(out, non_blocking=True)
        self.stream.synchronize()
        if variant.get("graph"):
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph, stream=self.stream):
                self.device_in.copy_(self.host_in, non_blocking=True)
                self.graph_output = self.model(self.device_in).float()
                self.host_out.copy_(self.graph_output, non_blocking=True)
            self.stream.synchronize()

    @torch.inference_mode()
    def __call__(self, raw):
        if raw.shape != (1, 1, 512, 512) or raw.device.type != "cpu" or raw.dtype != torch.float32:
            raise ValueError("Expected one raw fp32 CPU 512x512 map")
        # The prior call's completion event has already been synchronized before
        # any host buffer can be overwritten. Conversion/staging is timed.
        self.host_in.copy_(raw)
        with torch.cuda.stream(self.stream):
            if self.graph is not None:
                self.graph.replay()
            else:
                self.device_in.copy_(self.host_in, non_blocking=True)
                out = self.model(self.device_in).float()
                self.host_out.copy_(out, non_blocking=True)
            self.done.record(self.stream)
        self.done.synchronize()  # CPU output is complete; no other stream is waited on.
        return self.host_out.numpy()

    def close(self):
        if self.stream is not None:
            self.stream.synchronize()
        self.graph = self.graph_output = self.model = self.device_in = self.host_in = self.host_out = None
        self.done = self.stream = None


def make_runtime(model, variant, sample, export_path):
    return OnePassTorchRuntime(model, variant, sample)


def freeze_all_deployments(plan, records, data, output, run_signature, ap_pixels, brightness_cut, allow_compile):
    """Validate every predeclared runtime; freeze all thresholds before any test inference."""
    output = Path(output)
    path = output / "frozen_all_deployments.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        if frozen["run_signature"] != run_signature or frozen["plan"] != plan:
            raise ValueError("Frozen deployment plan mismatch")
        return frozen
    rows = []
    for item in plan:
        record = next(r for r in records if r["name"] == item["design"])
        variant = item["variant"]
        key = item["design"]+"__"+variant["name"]
        folder = output / "deployments" / key
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(key=key, design=item["design"], variant=variant, model_fingerprint=record["fingerprint"],
                   run_signature=run_signature, status="pending")
        runtime = model = None
        try:
            if variant.get("compile") and not allow_compile:
                row.update(status="unavailable", error="Compilation disabled on this development platform; not substituted.")
            else:
                clear_cuda()
                model = checkpoint_model(record)
                sample = torch.from_numpy(np.array(data["val"][0][:1], dtype=np.float32))
                t0 = time.perf_counter()
                runtime = make_runtime(model, variant, sample, folder / "unused.onnx")
                parity = runtime_parity(runtime, model, data["val"][0], variant)
                startup = time.perf_counter()-t0
                scores = runtime_scores(runtime, data["val"][0])
                threshold, _ = validation_threshold(data["val"][1], scores)
                metrics = score_metrics(data["val"][1], scores, threshold, ap_pixels)
                groups = per_brightness_metrics(*data["val"], scores, threshold, brightness_cut, ap_pixels)
                row.update(status="ok", validation=metrics, brightness=groups,
                           setup_seconds=startup, max_parity_logit_error=parity)
                print(key, "validation AP", round(metrics["auprc"], 5), flush=True)
                del scores
        except Exception as error:
            row.update(status="failed", stage="validation", error=f"{type(error).__name__}: {str(error)[:1800]}")
            print(key, row["status"], row["error"], flush=True)
        finally:
            if runtime is not None:
                runtime.close()
            del runtime, model
            clear_cuda()
        write_json(folder / "validation.json", row)
        rows.append(row)
        write_json(output / "validation_progress.json", rows)
    frozen = dict(run_signature=run_signature, plan=plan, selected=rows,
                  protocol="All predeclared configurations; no validation or test pruning")
    write_json(path, frozen)
    return frozen


def evaluate_onepass_row(row, record, data, output, budget, timing, ap_pixels, brightness_cut,
                         is_t4, independent_patterns, smoke):
    """Keep unavailable/failed rows, continue the run, reuse matching completed results."""
    if row["status"] != "ok":
        return dict(row)
    folder = Path(output) / "deployments" / row["key"]
    path = folder / "onepass_final.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if (previous["run_signature"] == row["run_signature"]
                and previous["model_fingerprint"] == record["fingerprint"]
                and previous.get("status") == "ok"):
            return previous
    try:
        result = evaluate_finalist(row, record, data, output, budget, timing, ap_pixels,
                                   brightness_cut, is_t4, independent_patterns, smoke=smoke)
        result.update(status="ok", run_signature=row["run_signature"], model_fingerprint=record["fingerprint"],
                      validation=row["validation"], validation_brightness=row["brightness"])
    except Exception as error:
        result = dict(row, status="failed", stage="final", error=f"{type(error).__name__}: {str(error)[:1800]}")
        print(row["key"], "final failure:", result["error"], flush=True)
    write_json(path, result)
    return result


def onepass_comparison(finals):
    """Every requested configuration receives a row, including unsupported ones."""
    import pandas as pd
    rows = []
    for result in finals:
        r = dict(key=result["key"], design=result["design"], runtime=result["variant"]["name"],
                 status=result["status"], error=result.get("error", ""))
        if result["status"] == "ok":
            latency = result["latency"]
            r.update(params=result["cost"]["params"], GMAC=result["cost"]["macs"]/1e9,
                     validation_auprc=result["validation"]["auprc"], test_auprc=result["test"]["auprc"],
                     test_f1=result["test"]["f1"], faint_auprc=result["brightness"].get("faint", {}).get("auprc"),
                     bright_auprc=result["brightness"].get("bright", {}).get("auprc"),
                     median_ms=latency["median_us"]/1000, p99_ms=latency["p99_us"]/1000,
                     worst_round_p99_ms=latency["worst_round_p99_us"]/1000, memory_MB=latency["memory_bytes"]/1e6,
                     memory_source=latency["memory_source"], accuracy_pass=result["accuracy_pass"],
                     latency_pass=result["latency_pass"], memory_pass=result["memory_pass"],
                     brightness_pass=result["both_brightness_pass"], worst_round_latency_pass=result["robust_latency_pass"],
                     overall_budget_verified=bool(result["is_t4"] and not result["smoke"] and result["independent_patterns"]
                                                  and result["accuracy_pass"] and result["latency_pass"] and result["memory_pass"]),
                     strict_budget_verified=result["budget_verified"])
        else:
            r.update(overall_budget_verified=False, strict_budget_verified=False)
        rows.append(r)
    table = pd.DataFrame(rows)
    baseline = next((r for r in rows if r["key"] == "baseline__eager_fp32" and r["status"] == "ok"), None)
    if "p99_ms" in table:
        table["speedup_vs_baseline_fp32"] = np.nan if baseline is None else baseline["p99_ms"]/table["p99_ms"]
    return table

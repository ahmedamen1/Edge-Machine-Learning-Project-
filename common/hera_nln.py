"""PyTorch implementation of the NLN detector in arXiv:2207.00351, Eqs. 4-7.

This is an adapted experiment, not an exact reproduction of the AOFlagger study.
The default weak masks come from the course robust flagger. An explicit oracle
control can use simulator masks; neither path accesses test labels during fitting.
"""
import gc
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common.hera_experiments import (ARTIFACTS, cached_split, choose_threshold,
                                     environment, metrics, patchify, save_json, unpatchify)

PAPER = "https://arxiv.org/abs/2207.00351"


class PaperPreprocessing(nn.Module):
    """Clip/log/[0,1], with clipping bounds fitted on training unflagged pixels."""
    def __init__(self, low, high):
        super().__init__()
        if not 0 < low < high:
            raise ValueError("Invalid clipping bounds")
        self.register_buffer("low", torch.tensor(float(low)))
        self.register_buffer("high", torch.tensor(float(high)))

    def forward(self, x):
        x = torch.clamp(x, min=self.low, max=self.high)
        return (torch.log(x) - torch.log(self.low)) / (torch.log(self.high) - torch.log(self.low))


def encoder_layers():
    # Paper section 3.3: two stride-2 convolutions, base width 32, BN/dropout.
    # Follow the text's increasing encoder widths; upstream code uses 64 -> 32.
    return nn.Sequential(nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),
                         nn.BatchNorm2d(32), nn.Dropout(.05),
                         nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                         nn.BatchNorm2d(64), nn.Dropout(.05), nn.Flatten())


class DiscriminativeAE(nn.Module):
    def __init__(self, latent=8):
        super().__init__()
        self.encoder = nn.Sequential(encoder_layers(), nn.Linear(64 * 8 * 8, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 64 * 8 * 8), nn.ReLU(),
                                     nn.Unflatten(1, (64, 8, 8)),
                                     nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
                                     nn.ReLU(), nn.BatchNorm2d(32), nn.Dropout(.05),
                                     nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
                                     nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(encoder_layers(), nn.Linear(64 * 8 * 8, 1))

    def forward(self, x):
        return self.net(x)


def training_selection(X, y, mode, name, weak_threshold=5.):
    if mode not in ("robust_weak", "simulator_oracle"):
        raise ValueError("mask mode must be robust_weak or simulator_oracle")
    if mode == "simulator_oracle":
        mask = y
    else:
        from capstone.data.hera import threshold_flagger
        mask = np.lib.format.open_memmap(ARTIFACTS / f"{name}_training_weak_masks.npy", mode="w+",
                                        dtype=np.uint8, shape=y.shape)
        for i in range(len(X)):
            mask[i:i + 1] = threshold_flagger(np.array(X[i:i + 1], dtype=np.float32)) > weak_threshold
        mask.flush()
    clean_ids, count, total, squares = [], 0, 0., 0.
    for i, (x, flag) in enumerate(zip(X, mask)):
        patches = patchify(flag[None], 32)
        clean_ids.extend((i * 256 + np.flatnonzero(~patches.any(axis=(1, 2, 3)))).tolist())
        values = x.astype(np.float32)[~flag.astype(bool)]
        count += len(values)
        total += values.sum(dtype=np.float64)
        squares += np.square(values, dtype=np.float64).sum()
    if len(clean_ids) < 21 or count == 0:
        raise ValueError("Too few clean training patches for K=20")
    mean = float(total / count)
    sd = math.sqrt(max(0., squares / count - mean * mean))
    low, high = max(abs(mean - sd), 1e-6), mean + 4 * sd
    prep = PaperPreprocessing(low, high)
    return np.asarray(clean_ids, dtype=np.int64), prep, dict(mask_mode=mode, weak_threshold=weak_threshold if mode == "robust_weak" else None,
                                                          clean_patches=len(clean_ids), total_patches=len(X) * 256,
                                                          unflagged_pixels=count, mean=mean, sd=sd, low=low, high=high)


def raw_patch_batch(X, ids):
    batch = []
    for index in ids:
        wf, offset = divmod(int(index), 256)
        row, col = divmod(offset, 16)
        batch.append(X[wf, :, row * 32:(row + 1) * 32, col * 32:(col + 1) * 32])
    return torch.from_numpy(np.array(batch, dtype=np.float32))


def train_dae(ae, discriminator, prep, X, ids, device, name, epochs=10, bs=128, alpha=.6):
    ae.to(device)
    discriminator.to(device)
    prep.to(device)
    optimizer_ae = torch.optim.Adam(ae.parameters(), lr=1e-4)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    history = []
    for epoch in range(epochs):
        t0, totals = time.perf_counter(), np.zeros(4)
        ae.train()
        for order in torch.randperm(len(ids)).split(bs):
            x = prep(raw_patch_batch(X, ids[order.numpy()]).to(device))
            fake = ae(x)
            discriminator.train().requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            real_logits, fake_logits = discriminator(x), discriminator(fake.detach())
            d_loss = .5 * (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) +
                            F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))
            d_loss.backward()
            optimizer_d.step()
            # Freeze weights and running statistics for the generator step.
            discriminator.eval().requires_grad_(False)
            optimizer_ae.zero_grad(set_to_none=True)
            recon = F.mse_loss(fake, x)
            logits = discriminator(fake)
            adversarial = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
            ae_loss = alpha * recon + (1 - alpha) * adversarial
            ae_loss.backward()
            optimizer_ae.step()
            totals += np.array([v.detach().item() for v in (ae_loss, recon, adversarial, d_loss)]) * len(order)
        row = dict(epoch=epoch + 1, **dict(zip(("ae_loss", "mse", "adversarial_bce", "discriminator_bce"),
                                               (totals / len(ids)).tolist())), seconds=time.perf_counter() - t0)
        history.append(row)
        save_json(f"{name}_training_progress", history)
        print(row, flush=True)
    return ae.eval(), history


@torch.inference_mode()
def build_bank(ae, prep, X, ids, device, name, bs=128):
    z = np.empty((len(ids), 8), dtype=np.float32)
    reconstructed = np.lib.format.open_memmap(ARTIFACTS / f"{name}_bank_reconstructions.npy", mode="w+",
                                             dtype=np.float32, shape=(len(ids), 1, 32, 32))
    ae.eval()
    for start in range(0, len(ids), bs):
        latent = ae.encoder(prep(raw_patch_batch(X, ids[start:start + bs]).to(device)))
        z[start:start + bs] = latent.cpu().numpy()
        reconstructed[start:start + bs] = ae.decoder(latent).cpu().numpy()
    reconstructed.flush()
    np.savez(ARTIFACTS / f"{name}_bank_latents.npz", latents=z, train_patch_ids=ids)
    from sklearn.neighbors import NearestNeighbors
    # Exact L2 search in eight dimensions; FAISS is not required for this CPU port.
    index = NearestNeighbors(n_neighbors=20, algorithm="kd_tree", n_jobs=1).fit(z)
    return index, reconstructed


@torch.inference_mode()
def score_split(ae, prep, index, reconstructed, X, device, name):
    errors = np.lib.format.open_memmap(ARTIFACTS / f"{name}_neighbour_errors.npy", mode="w+", dtype=np.float32, shape=X.shape)
    distances = np.empty((len(X), 256), dtype=np.float32)
    for i in range(len(X)):
        patches = patchify(np.array(X[i:i + 1], dtype=np.float32), 32)
        normalized = prep(torch.from_numpy(patches).to(device))
        latent = ae.encoder(normalized).cpu().numpy()
        dist, neighbours = index.kneighbors(latent)
        distances[i] = np.square(dist).mean(axis=1)  # FAISS-style mean squared L2.
        error = np.empty(patches.shape, dtype=np.float32)
        query = normalized.cpu().numpy()
        for start in range(0, 256, 32):
            references = reconstructed[neighbours[start:start + 32]]
            error[start:start + 32] = np.abs(query[start:start + 32, None] - references).mean(axis=1)
        errors[i:i + 1] = unpatchify(error, (1, 1, 512, 512))
    errors.flush()
    np.save(ARTIFACTS / f"{name}_latent_distances.npy", distances)
    return errors, distances


def gated_scores(errors, distances, gate_threshold, name):
    scores = np.lib.format.open_memmap(ARTIFACTS / f"{name}_scores.npy", mode="w+", dtype=np.float32, shape=errors.shape)
    for i in range(len(errors)):
        gate = (distances[i] >= gate_threshold).astype(np.float32)[:, None, None, None]
        scores[i:i + 1] = errors[i:i + 1] * unpatchify(np.broadcast_to(gate, (256, 1, 32, 32)), (1, 1, 512, 512))
    scores.flush()
    return scores


def nln_experiment(epochs=10, mask_mode="robust_weak"):
    device, info = environment()
    name = "nln_" + mask_mode
    t0 = time.perf_counter()
    X, y = cached_split("train")
    ids, prep, selection = training_selection(X, y, mask_mode, name)
    save_json(name + "_training_selection", selection)
    print("Training selection:", selection, flush=True)
    torch.manual_seed(0)
    ae, discriminator = DiscriminativeAE(), Discriminator()
    print("AE parameters:", sum(p.numel() for p in ae.parameters()), flush=True)
    ae, history = train_dae(ae, discriminator, prep, X, ids, device, name, epochs=epochs)
    del discriminator, y
    gc.collect()
    index, reconstructions = build_bank(ae, prep, X, ids, device, name)
    torch.save(dict(ae_state_dict=ae.cpu().state_dict(), preprocessing=prep.cpu().state_dict(),
                    selection=selection, history=history, environment=info), ARTIFACTS / f"{name}.pt")
    ae.to(device)
    prep.to(device)
    del X
    Xva, yva = cached_split("val")
    err_va, dist_va = score_split(ae, prep, index, reconstructions, Xva, device, name + "_val")
    gate_threshold = float(np.percentile(dist_va, 10))
    va = gated_scores(err_va, dist_va, gate_threshold, name + "_val")
    threshold, _ = choose_threshold(yva, va)
    validation = metrics(yva, va, threshold)
    settings = dict(patch_size=32, latent_dimensions=8, neighbours=20, alpha=.6, learning_rate=.0001,
                    epochs=epochs, batch_size=128, seed=0, gate_percentile=10,
                    gate_threshold=gate_threshold, decision_threshold=threshold)
    save_json(name + "_frozen_validation", dict(settings=settings, validation=validation))
    del Xva, yva, err_va, dist_va, va
    gc.collect()
    Xte, yte = cached_split("test")
    err_te, dist_te = score_split(ae, prep, index, reconstructions, Xte, device, name + "_test")
    te = gated_scores(err_te, dist_te, gate_threshold, name + "_test")
    test = metrics(yte, te, threshold)
    # End-to-end CPU batch-1 timing includes preprocessing, encoding, exact KNN,
    # neighbour reconstruction lookup, residuals, gating and recomposition.
    def infer_one():
        with torch.inference_mode():
            patches = patchify(np.array(Xte[:1], dtype=np.float32), 32)
            x = prep(torch.from_numpy(patches).to(device))
            latent = ae.encoder(x).cpu().numpy()
            d, neighbours = index.kneighbors(latent)
            error = np.empty_like(patches)
            query = x.cpu().numpy()
            for start in range(0, 256, 32):
                error[start:start + 32] = np.abs(query[start:start + 32, None] - reconstructions[neighbours[start:start + 32]]).mean(axis=1)
            gate = (np.square(d).mean(axis=1) >= gate_threshold)[:, None, None, None]
            return unpatchify(error * gate, (1, 1, 512, 512))
    from common.timing import measure
    torch.set_num_threads(1)
    latency = measure(infer_one, n=20, warmup=3, repeats=3)
    limitations = ["Adapted PyTorch architecture; follows paper width description rather than exact TensorFlow source.",
                  "Single seed and reduced epochs (paper: 100 epochs and three seeds).",
                  "Preprocessing fitted on training; gate and F1 threshold fitted on validation; no test-based fitting.",
                  "Exact sklearn squared-L2 neighbour search replaces FAISS; bank uses only training patches.",
                  "No claim of T4 budget compliance from CPU measurements."]
    limitations.append("Course robust-z weak masks at fixed threshold 5 replace AOFlagger." if mask_mode == "robust_weak" else
                       "Oracle control: simulator masks select clean training patches; not a weak-label experiment.")
    result = dict(paper=PAPER, experiment=name, environment=info, settings=settings, selection=selection,
                  history=history, validation=validation, test=test,
                  ae_parameters=sum(p.numel() for p in ae.parameters()),
                  bank_bytes=int(len(ids) * (8 + 1024) * 4),
                  latency={**latency, "device": device, "torch_threads": 1, "target_verified": False},
                  limitations=limitations, seconds=time.perf_counter() - t0)
    save_json(name + "_results", result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2), flush=True)
    return result

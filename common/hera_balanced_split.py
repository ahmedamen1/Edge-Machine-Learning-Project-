"""Pixel-prevalence balanced, duplicate-free whole-mask HERA holdouts.

Embedded verbatim into the standalone flat_d3 notebook. This module has no
repository imports. The partition uses labels for stratification only, before
training; prediction quality never participates in choosing a split.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

# Label-only partition audited before any full model fit. All other groups train.
# Embedding the default partition prevents solver timing/version differences from
# changing the standalone notebook's holdout on a fresh Colab runtime.
REFERENCE_GROUP_SET_SHA = "b216dce98e76115af96929e443d99477a07a10db3c03b4920bf26d2c85e0d75c"
REFERENCE_VAL_GROUPS = {
    "0bd80705234abfe580fd9f5ebe01cdabd4ff42ab989c870c8d91760e149bdc19",
    "5de973d480c017a6e1a872c595be8ca8fa1b05daf55efa914f2dcac5b1fa3998",
    "682a2c34626259742d56cfda8abb67c9e1b2b30ff649e22afdb04035575ea441",
    "b598e993bfb722297688a8be0759354412eb9181c882e21382d511a1af749332",
}
REFERENCE_TEST_GROUPS = {
    "1807607ab3d5ae255ed6042bc8cbdfdbe459d022d0a443cea57ee56f9629a081",
    "364d639053534be02f846c18f097c2157ae8c87a240ee04cb298fc1df71cce5b",
    "38cdd607f41c4de2afb4f47e00dbb9b4dc861f2a77208bbcbbcf940f0d0b4909",
    "3e69c88a0a2a926c8cd8ebec66cc2ed4ba488137a7baa42856778281b5c2109f",
    "6ea675e5c600ccf76198172f0b7bf79d4c36a5f66bfee51caaa7aac99f3cfa0a",
    "7db29b214ebae278c67fc8906ff21d97d049049fd0c5809618add5088374d1df",
    "94e3a2b8d09b00b141475c440570d8b30566332b047d4d7432e5fdb47133ba07",
    "f901e9dcc21ddc32046fcd198a0f3726fe588ed4254a3964fce9ac3481d6ea29",
}


def balanced_group_assignment(group_sizes, group_rfi, fractions=(.7, .1, .2),
                              rfi_tolerance=.0005, map_relative_tolerance=.05,
                              time_limit=30, fixed_assignment=None):
    """Assign intact groups, with each split within 0.05 percentage points of pooled RFI.

    A small mixed integer program enforces the tolerance and near-70/10/20 map
    counts. It minimizes normalized absolute map-count and RFI-count errors.
    A feasible solution at the time limit is accepted only after checking every
    constraint. Infeasibility raises; it never falls back to splitting a group.
    """
    sizes = np.asarray(group_sizes, dtype=float)
    rates = np.asarray(group_rfi, dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    if (len(sizes) < 3 or sizes.shape != rates.shape or np.any(sizes <= 0)
            or not np.isfinite(sizes).all() or not np.isfinite(rates).all()
            or np.any((rates < 0) | (rates > 1))):
        raise ValueError("Need at least three groups with positive sizes and finite RFI fractions")
    if (fractions.shape != (3,) or np.any(fractions <= 0)
            or not np.isclose(fractions.sum(), 1) or rfi_tolerance <= 0
            or map_relative_tolerance <= 0):
        raise ValueError("Invalid split fractions or tolerances")
    ng, ns = len(sizes), 3
    target_n = fractions * sizes.sum()
    pooled = float(np.dot(sizes, rates) / sizes.sum())
    residual = sizes * (rates - pooled)
    if fixed_assignment is not None:
        assignment = np.asarray(fixed_assignment)
        if assignment.shape != sizes.shape or not np.isin(assignment, [0, 1, 2]).all():
            raise ValueError("Invalid fixed group assignment")
        counts = np.array([sizes[assignment == s].sum() for s in range(ns)])
        if np.any(counts == 0):
            raise ValueError("Fixed assignment contains an empty split")
        achieved = np.array([np.dot(sizes[assignment == s], rates[assignment == s])/counts[s]
                             for s in range(ns)])
        if (np.any(np.abs(achieved-pooled) > rfi_tolerance+1e-10)
                or np.any(np.abs(counts-target_n) > np.maximum(2, map_relative_tolerance*target_n)+1e-8)):
            raise ValueError("Fixed assignment does not satisfy the configured balance")
        return assignment.astype(int), dict(pooled_rfi_fraction=pooled,
                achieved_rfi_fractions=achieved.tolist(), map_counts=counts.astype(int).tolist(),
                solver_status=0, solver_message="Predeclared audited whole-group partition", objective=None)
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Binary x[split, group], then map-count and RFI residual auxiliaries.
    nv = ns*ng + 2*ns
    objective = np.zeros(nv)
    objective[ns*ng:ns*ng+ns] = 1 / target_n
    objective[ns*ng+ns:] = 1 / (rfi_tolerance * target_n)
    rows, lows, highs = [], [], []

    def add(coefficients, low=-np.inf, high=np.inf):
        rows.append(coefficients)
        lows.append(low)
        highs.append(high)

    for g in range(ng):
        row = np.zeros(nv)
        row[g:ns*ng:ng] = 1
        add(row, 1, 1)
    for s in range(ns):
        sl = slice(s*ng, (s+1)*ng)
        # Fractions concern maps, rather than the number of groups.
        slack = max(2, map_relative_tolerance * target_n[s])
        row = np.zeros(nv)
        row[sl] = sizes
        add(row, max(1, np.ceil(target_n[s]-slack)), np.floor(target_n[s]+slack))
        for sign in (-1, 1):
            row = np.zeros(nv)
            row[sl] = sign*residual - rfi_tolerance*sizes
            add(row, high=0)
            row = np.zeros(nv)
            row[sl] = sign*sizes
            row[ns*ng+s] = -1
            add(row, high=sign*target_n[s])
            row = np.zeros(nv)
            row[sl] = sign*residual
            row[ns*ng+ns+s] = -1
            add(row, high=0)
    matrix = np.array(rows)
    lower = np.zeros(nv)
    upper = np.r_[np.ones(ns*ng), np.full(2*ns, np.inf)]
    result = milp(objective, integrality=np.r_[np.ones(ns*ng), np.zeros(2*ns)],
                  bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, lows, highs),
                  options=dict(time_limit=float(time_limit), mip_rel_gap=.01))
    if result.x is None:
        raise RuntimeError("No feasible balanced whole-group split: " + result.message)
    x = np.rint(result.x[:ns*ng]).reshape(ns, ng)
    if np.max(np.abs(x-result.x[:ns*ng].reshape(ns, ng))) > 1e-5 or not np.all(x.sum(0) == 1):
        raise RuntimeError("Solver did not return an integral whole-group assignment")
    counts = x @ sizes
    achieved = (x @ (sizes*rates)) / counts
    if (np.any(np.abs(achieved-pooled) > rfi_tolerance+1e-10)
            or np.any(np.abs(counts-target_n) > np.maximum(2, map_relative_tolerance*target_n)+1e-8)):
        raise RuntimeError("Balanced split failed its independent tolerance checks")
    return x.argmax(0), dict(pooled_rfi_fraction=pooled, achieved_rfi_fractions=achieved.tolist(),
                             map_counts=counts.astype(int).tolist(), solver_status=int(result.status),
                             solver_message=result.message, objective=float(result.fun))


def prepare_balanced_data(source, folder, fractions=(.7, .1, .2), rfi_tolerance=.0005,
                          map_relative_tolerance=.05, time_limit=30):
    """Deduplicate the real archive, partition groups, audit, and cache fp32 raw maps."""
    source, folder = Path(source), Path(folder) / "rfi_balanced_grouped_v1"
    folder.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            source_hash.update(chunk)
    expected = "d59dcc73c3f635bf3ab4b858a24c599b962dc8c2791d8d8c741c63dfc4bb89b0"
    if source_hash.hexdigest() != expected:
        raise ValueError("Unexpected source SHA256; refusing to define a split")
    # Freeze an assignment on first construction; restarting never re-searches it.
    settings = dict(source_sha256=expected, fractions=list(fractions), rfi_tolerance=rfi_tolerance,
                    map_relative_tolerance=map_relative_tolerance, time_limit=time_limit,
                    version=2, input_cache_dtype="float32", default_partition="audited_reference_v1")
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    manifest_path = folder / "split_manifest.json"
    names = ("train", "val", "test")

    def load_arrays():
        return {s: tuple(np.load(folder / f"{k}_{s}.npy", mmap_mode="r") for k in ("X", "y"))
                for s in names}

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("settings_signature") == signature and all(
                (folder / f"{k}_{s}.npy").exists() for s in names for k in ("X", "y")):
            return load_arrays(), manifest
    manifest_path.unlink(missing_ok=True)
    seen, rows, raw_counts, groups = {}, [], {}, {}
    print("Auditing source and grouping identical masks...", flush=True)
    with np.load(source, allow_pickle=False) as archive:
        for original in names:
            X, y = archive[f"X_{original}"], archive[f"y_{original}"]
            if X.shape != y.shape or X.shape[1:] != (1, 512, 512):
                raise ValueError("Unexpected source shape")
            raw_counts[original] = len(X)
            for i, (raw, mask) in enumerate(zip(X, y)):
                if not np.isfinite(raw).all() or np.any(raw < 0) or not np.isin(mask, [0, 1]).all():
                    raise ValueError("Invalid amplitudes or binary masks")
                h = hashlib.sha256(np.ascontiguousarray(raw, dtype="<f4").tobytes()).hexdigest()
                mh = hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()
                if h in seen and seen[h] != mh:
                    raise ValueError("Identical input has conflicting masks")
                retained = h not in seen
                seen[h] = mh
                row = dict(original_split=original, original_index=i, input_hash=h, mask_group=mh,
                           retained=retained, rfi_fraction=float(mask.mean(dtype=np.float64)))
                rows.append(row)
                if retained:
                    groups.setdefault(mh, []).append(row)
            del X, y
    keys = sorted(groups)
    fixed_assignment = None
    if tuple(fractions) == (.7, .1, .2) and rfi_tolerance == .0005 and map_relative_tolerance == .05:
        group_set_hash = hashlib.sha256("\n".join(keys).encode()).hexdigest()
        if group_set_hash != REFERENCE_GROUP_SET_SHA:
            raise ValueError("Canonical mask-group set changed; investigate before using the reference partition")
        fixed_assignment = [1 if k in REFERENCE_VAL_GROUPS else 2 if k in REFERENCE_TEST_GROUPS else 0 for k in keys]
    assignments, optimization = balanced_group_assignment(
        [len(groups[k]) for k in keys], [groups[k][0]["rfi_fraction"] for k in keys],
        fractions, rfi_tolerance, map_relative_tolerance, time_limit, fixed_assignment)
    destinations = {k: names[int(s)] for k, s in zip(keys, assignments)}
    for row in rows:
        row["split"] = destinations[row["mask_group"]] if row["retained"] else "removed"
    selected = {s: [r for r in rows if r["split"] == s] for s in names}
    cache = {(k, s): np.lib.format.open_memmap(
        folder / f"{k}_{s}.npy", mode="w+", dtype=dtype, shape=(len(selected[s]), 1, 512, 512))
        for s in names for k, dtype in (("X", np.float32), ("y", np.uint8))}
    with np.load(source, allow_pickle=False) as archive:
        for original in names:
            for kind in ("X", "y"):
                array = archive[f"{kind}_{original}"]
                for s, records in selected.items():
                    for j, row in enumerate(records):
                        if row["original_split"] == original:
                            cache[kind, s][j] = array[row["original_index"]]
                del array
    for array in cache.values():
        array.flush()
    overlap = {f"{a}_{b}_{key}": len({r[key] for r in selected[a]} & {r[key] for r in selected[b]})
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
               for key in ("input_hash", "mask_group")}
    if any(overlap.values()):
        raise RuntimeError("Holdout overlap detected")
    stats = {s: dict(n=len(records), mask_groups=len({r["mask_group"] for r in records}),
                     rfi_pixels=int(cache["y", s].sum(dtype=np.int64)),
                     total_pixels=int(cache["y", s].size),
                     rfi_fraction=float(cache["y", s].mean(dtype=np.float64)))
             for s, records in selected.items()}
    if any(abs(v["rfi_fraction"]-optimization["pooled_rfi_fraction"]) > rfi_tolerance+1e-10
           for v in stats.values()):
        raise RuntimeError("Cached masks failed the RFI balance audit")
    with (folder / "original_row_mapping.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assignment_hash = hashlib.sha256(json.dumps(destinations, sort_keys=True).encode()).hexdigest()
    # Include the actual solution in checkpoint identities, even across solver versions.
    manifest = dict(settings_signature=signature,
                    signature=hashlib.sha256((signature+assignment_hash).encode()).hexdigest()[:16],
                    protocol="rfi_balanced_grouped_v1", settings=settings, optimization=optimization,
                    source_sha256=expected, original_counts=raw_counts, unique_inputs=len(seen),
                    removed=sum(raw_counts.values())-len(seen), splits=stats, overlaps=overlap,
                    independent_patterns=True, cache_folder=str(folder), group_assignment=destinations,
                    max_rfi_spread_percentage_points=100*(max(v["rfi_fraction"] for v in stats.values())
                                                          - min(v["rfi_fraction"] for v in stats.values())),
                    limit="Mask patterns are proxies; simulation-run independence is unverified. "
                          "This new stratified split is not directly comparable to the old holdout.")
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(manifest_path)
    del cache
    return load_arrays(), manifest

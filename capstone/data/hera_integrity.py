"""Content-based HERA split audit. Never moves a sample to a different split."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
POLICY = "unique amplitudes; first original row wins; train > val > test"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_hash(array):
    # Canonical float32 makes float16 storage and loader float32 agree.
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def audit_arrays(arrays):
    """Return indices, summary and row provenance; conflicting masks fail closed.

    `arrays` may be an np.load archive, so only one split is resident at a time.
    Deduplication is based on X alone: differing labels cannot hide input leakage.
    """
    seen, indices, rows, inventory, original_hashes = {}, {}, [], {}, {}
    conflicts = []
    for split in SPLITS:
        X, y = arrays[f"X_{split}"], arrays[f"y_{split}"]
        if len(X) != len(y) or X.shape != y.shape or X.ndim != 4:
            raise ValueError(f"Invalid shapes for {split}: {X.shape}, {y.shape}")
        keep, hashes, positives = [], [], 0
        for i, (x, mask) in enumerate(zip(X, y)):
            if not np.isfinite(x).all() or np.any(x < 0) or not np.isin(mask, [0, 1]).all():
                raise ValueError(f"Invalid amplitude or mask in {split}[{i}]")
            h = sample_hash(x)
            mh = hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()
            hashes.append(h)
            if h in seen:
                owner_split, owner_i, owner_mask = seen[h]
                if mh != owner_mask:
                    conflicts.append([split, i, owner_split, owner_i])
                reason = "within_split_duplicate" if owner_split == split else "cross_split_duplicate"
            else:
                seen[h] = (split, i, mh)
                owner_split, owner_i, reason = split, i, "kept"
                keep.append(i)
                positives += int(mask.sum())
            rows.append(dict(split=split, original_index=i, sha256=h, status=reason,
                             retained_split=owner_split, retained_index=owner_i))
        indices[split] = np.asarray(keep, dtype=np.int64)
        original_hashes[split] = hashes
        inventory[split] = dict(original=len(X), original_unique=len(set(hashes)), kept=len(keep),
                                removed=len(X) - len(keep),
                                rfi_fraction=positives / max(1, len(keep) * np.prod(y.shape[1:])))
        del X, y
    if conflicts:
        raise ValueError(f"Identical inputs have conflicting masks: {conflicts}")
    retained = {s: {original_hashes[s][i] for i in indices[s]} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        assert len(retained[a]) == len(indices[a])
        for b in SPLITS[i + 1:]:
            assert retained[a].isdisjoint(retained[b])
    overlaps = {f"{a}_in_{b}": sum(h in set(original_hashes[b]) for h in original_hashes[a])
                for a, b in [("val", "train"), ("test", "train"), ("test", "val")]}
    summary = dict(policy=POLICY, splits=inventory, original_cross_split_rows=overlaps,
                   retained_cross_split_overlap=0, conflicting_masks=0, total_unique=len(seen))
    return indices, summary, rows


def build_indices(source, destination=None):
    source = Path(source)
    destination = Path(destination) if destination else source.with_name("deduplicated_indices.npz")
    with np.load(source, allow_pickle=False) as arrays:
        indices, summary, rows = audit_arrays(arrays)
    summary["source_sha256"] = file_sha256(source)
    summary["source_file"] = source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **indices, source_sha256=np.array(summary["source_sha256"]))
    destination.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with destination.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def clean_indices(source):
    """Validate source identity on every load; stale indices are never accepted."""
    source = Path(source)
    path = source.with_name("deduplicated_indices.npz")
    if not path.exists():
        build_indices(source, path)
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["source_sha256"]) != file_sha256(source):
            raise ValueError("HERA source changed: rebuild the deduplicated indices before loading.")
        return {s: archive[s].copy() for s in SPLITS}


def assign_mask_groups(records, seed=0):
    groups = np.array(sorted({r["mask_group"] for r in records}))
    if len(groups) < 3:
        raise ValueError("At least three mask groups are required for a group holdout")
    order = np.random.default_rng(seed).permutation(len(groups))
    nval = max(1, round(.1 * len(groups)))
    ntest = max(1, round(.2 * len(groups)))
    assignments = {}
    for name, selected in [("test", order[:ntest]), ("val", order[ntest:ntest + nval]),
                           ("train", order[ntest + nval:])]:
        assignments.update({str(groups[j]): name for j in selected})
    return assignments


def build_grouped_dataset(source):
    """Deduplicate X, then hold out whole mask patterns as simulation-group proxies.

    Original masks are used only to design a conservative split, never to fit
    the weak-label model. True simulation provenance is absent from this archive.
    """
    source = Path(source)
    with np.load(source, allow_pickle=False) as archive:
        exact_ids, exact_summary, _ = audit_arrays(archive)
        records = []
        for split in SPLITS:
            masks = archive["y_" + split]
            for i in exact_ids[split]:
                group = hashlib.sha256(np.ascontiguousarray(masks[i], dtype=np.uint8).tobytes()).hexdigest()
                records.append(dict(original_split=split, original_index=int(i), mask_group=group))
            del masks
    groups = np.array(sorted({r["mask_group"] for r in records}))
    assignments = assign_mask_groups(records)
    for row in records:
        row["split"] = assignments[row["mask_group"]]
    folder = source.parent
    cache = folder / "grouped_cache"
    cache.mkdir(exist_ok=True)
    selected = {s: [r for r in records if r["split"] == s] for s in SPLITS}
    outputs = {}
    # Allocate caches first, then read each original split only once.
    with np.load(source) as archive:
        for split in SPLITS:
            for kind, dtype in [("X", np.float16), ("y", np.uint8)]:
                outputs[kind, split] = np.lib.format.open_memmap(cache / f"{kind}_{split}.npy", mode="w+",
                                                               dtype=dtype, shape=(len(selected[split]), 1, 512, 512))
        destinations = {(r["original_split"], r["original_index"]): (s, j)
                        for s in SPLITS for j, r in enumerate(selected[s])}
        for original in SPLITS:
            for kind in ("X", "y"):
                array = archive[kind + "_" + original]
                for i in exact_ids[original]:
                    split, j = destinations[original, int(i)]
                    outputs[kind, split][j] = array[i]
                del array
    for array in outputs.values():
        array.flush()
    source_hash = file_sha256(source)
    summary = dict(protocol="mask_grouped", source_sha256=source_hash, seed=0,
                   policy="Globally unique X; SHA256(mask) groups; seed-0 group assignment: 70% train, 10% val, 20% test",
                   group_proxy="exact simulator-mask pattern; true simulation identifiers unavailable",
                   exact_only_summary=exact_summary, total_unique=len(records), total_mask_groups=len(groups),
                   splits={s: dict(kept=len(selected[s]), mask_groups=len({r['mask_group'] for r in selected[s]}),
                                   rfi_fraction=float(outputs['y', s].mean())) for s in SPLITS},
                   input_overlap=0, mask_group_overlap=0)
    (folder / "grouped_split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (folder / "grouped_split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "original_split", "original_index", "mask_group"])
        writer.writeheader()
        writer.writerows(records)
    # Export concrete arrays and traceable original row references.
    kwargs = {f"{k}_{s}": a for (k, s), a in outputs.items()}
    for split in SPLITS:
        kwargs[f"original_{split}_split"] = np.array([r["original_split"] for r in selected[split]])
        kwargs[f"original_{split}_index"] = np.array([r["original_index"] for r in selected[split]], dtype=np.int64)
    kwargs["source_sha256"] = np.array(source_hash)
    target = folder / "hera_grouped.npz"
    np.savez_compressed(target, **kwargs)
    summary["clean_sha256"] = file_sha256(target)
    (folder / "grouped_split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

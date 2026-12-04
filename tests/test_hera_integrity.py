"""Regression checks for split isolation, conflicting labels and evaluation semantics."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capstone.data.hera_integrity import audit_arrays, build_indices, clean_indices, assign_mask_groups


def fixture():
    data = {}
    for split, values in [("train", [1, 1, 2]), ("val", [2, 3, 3]), ("test", [1, 3, 4, 4, 5])]:
        data["X_" + split] = np.array(values, dtype=np.float16)[:, None, None, None]
        data["y_" + split] = np.zeros((len(values), 1, 1, 1), dtype=np.uint8)
    return data


class IntegrityTests(unittest.TestCase):
    def test_repeated_target_patterns_cannot_cross_group_splits(self):
        records = [dict(mask_group=f"pattern-{g:02}", original_split=s)
                   for g in range(40) for s in ("train", "val", "test")]
        assignments = assign_mask_groups(records)
        self.assertEqual(len(assignments), 40)
        self.assertEqual(sum(s == "train" for s in assignments.values()), 28)
        self.assertEqual(sum(s == "val" for s in assignments.values()), 4)
        self.assertEqual(sum(s == "test" for s in assignments.values()), 8)
        for group in {r["mask_group"] for r in records}:
            self.assertEqual(len({assignments[r["mask_group"]] for r in records if r["mask_group"] == group}), 1)
    def test_all_splits_deduplicated_without_reassignment(self):
        ids, summary, rows = audit_arrays(fixture())
        self.assertEqual({k: v.tolist() for k, v in ids.items()}, dict(train=[0, 2], val=[1], test=[2, 4]))
        self.assertEqual(summary["total_unique"], 5)
        self.assertEqual(summary["retained_cross_split_overlap"], 0)
        self.assertEqual(len(rows), 11)

    def test_conflicting_masks_fail_closed(self):
        arrays = fixture()
        arrays["y_test"][0] = 1
        with self.assertRaisesRegex(ValueError, "conflicting masks"):
            audit_arrays(arrays)

    def test_source_change_invalidates_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "hera.npz"
            np.savez(source, **fixture())
            build_indices(source)
            self.assertEqual(clean_indices(source)["test"].tolist(), [2, 4])
            arrays = fixture()
            arrays["X_test"][-1] = 9
            np.savez(source, **arrays)
            with self.assertRaisesRegex(ValueError, "source changed"):
                clean_indices(source)


class EvaluationTests(unittest.TestCase):
    def test_confusion_grid_handles_ties_and_strict_threshold(self):
        from common.hera_experiments import confusion_grid
        y = np.array([0, 1, 1, 0, 1, 0], dtype=np.uint8).reshape(2, 1, 1, 3)
        s = np.array([0, .2, .2, .5, .8, 1], dtype=np.float32).reshape(y.shape)
        ts = np.array([-.1, .2, .5, 1])
        tp, fp, fn = confusion_grid(y, s, ts)
        for i, t in enumerate(ts):
            p = s > t
            self.assertEqual(tp[i], np.sum(p & y.astype(bool)))
            self.assertEqual(fp[i], np.sum(p & ~y.astype(bool)))
            self.assertEqual(fn[i], np.sum(~p & y.astype(bool)))

    def test_tiles_keep_parent_alignment(self):
        from common.hera_experiments import patchify, unpatchify
        data = np.arange(2 * 16 * 16).reshape(2, 1, 16, 16)
        np.testing.assert_array_equal(unpatchify(patchify(data, 4), data.shape), data)

    def test_baseline_matches_original_topology(self):
        from common.hera_experiments import TinyUNet
        model = TinyUNet(0, 1)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 7065)

    def test_nln_gating_and_recomposition(self):
        from common.hera_experiments import ARTIFACTS
        from common.hera_nln import gated_scores
        errors = np.ones((1, 1, 512, 512), np.float32)
        distance = np.arange(256, dtype=np.float32)[None]
        output = gated_scores(errors, distance, 128, "test_gating")
        self.assertEqual(float(output[0, 0, :256].sum()), 0.)
        self.assertEqual(float(output[0, 0, 256:].sum()), 512 * 256)
        del output
        (ARTIFACTS / "test_gating_scores.npy").unlink()


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Fold-1 runner tests: judgment boundaries, frozen-config refusal,
nested control subset.  No GPU/MACE/data: pure logic only, heavy
imports are deferred in the runner.  The fold-1 test set is never
touched here.

Run: python3 -m unittest tests.test_mace_fold1  (from runner root)
 or: python3 tests/test_mace_fold1.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_mace_fold1 import (  # noqa: E402
    CONFIG_FILES,
    CONTROL_N,
    FROZEN_PARAMS,
    RATIO_THRESHOLD,
    TEST_MAE_THRESHOLD,
    control_train_indices,
    load_frozen_configs,
    replication_judgment,
)


def _write_configs(root: Path, mutate=None) -> Path:
    for seed, filename in CONFIG_FILES.items():
        cfg = {
            "seed": seed,
            "task": {"name": "matbench_mp_e_form", "folds": ["fold_0"]},
            "params": dict(FROZEN_PARAMS),
        }
        if mutate is not None:
            mutate(seed, cfg)
        (root / filename).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root


class TestFrozenConfigs(unittest.TestCase):
    def test_frozen_configs_load(self):
        with tempfile.TemporaryDirectory() as td:
            configs = load_frozen_configs(_write_configs(Path(td)))
        self.assertEqual(sorted(configs), [42, 43, 44])
        for cfg in configs.values():
            self.assertIs(cfg["params"]["skip_test_eval"], True)
            self.assertEqual(cfg["params"]["train_pool_size"], 101201)
            # Frozen label stays fold_0; runner substitutes fold 1.
            self.assertEqual(cfg["task"]["folds"], ["fold_0"])

    def test_param_deviation_refused(self):
        def mutate(seed, cfg):
            if seed == 43:
                cfg["params"]["head_lr"] = 2.0e-3  # retune attempt

        with tempfile.TemporaryDirectory() as td:
            root = _write_configs(Path(td), mutate)
            with self.assertRaises(ValueError):
                load_frozen_configs(root)

    def test_alignment_deviation_refused(self):
        def mutate(seed, cfg):
            cfg["params"]["alignment_mode"] = "none"

        with tempfile.TemporaryDirectory() as td:
            root = _write_configs(Path(td), mutate)
            with self.assertRaises(ValueError):
                load_frozen_configs(root)

    def test_config_fold_label_edit_refused(self):
        # Editing the frozen config to say fold_1 is not the route:
        # the runner applies fold 1, the config must stay frozen.
        def mutate(seed, cfg):
            cfg["task"]["folds"] = ["fold_1"]

        with tempfile.TemporaryDirectory() as td:
            root = _write_configs(Path(td), mutate)
            with self.assertRaises(ValueError):
                load_frozen_configs(root)

    def test_seed_mismatch_refused(self):
        def mutate(seed, cfg):
            if seed == 44:
                cfg["seed"] = 45

        with tempfile.TemporaryDirectory() as td:
            root = _write_configs(Path(td), mutate)
            with self.assertRaises(ValueError):
                load_frozen_configs(root)


class TestJudgment(unittest.TestCase):
    def test_both_legs_pass_at_boundaries(self):
        # ratio exactly 2.77 and test MAE exactly 0.016306: inclusive.
        j = replication_judgment([2.77, 2.77, 2.77], [1.0, 1.0, 1.0], 0.016306)
        self.assertAlmostEqual(j["ratio_none_over_atomref"], RATIO_THRESHOLD)
        self.assertTrue(j["ratio_passed"])
        self.assertTrue(j["test_passed"])
        self.assertTrue(j["replication_supported"])
        self.assertFalse(j["claim_downgrade"])
        self.assertEqual(j["claim_downgrade_reasons"], [])

    def test_ratio_just_below_boundary_downgrades(self):
        j = replication_judgment([2.769, 2.769, 2.769], [1.0, 1.0, 1.0], 0.014)
        self.assertFalse(j["ratio_passed"])
        self.assertTrue(j["test_passed"])
        self.assertFalse(j["replication_supported"])
        self.assertTrue(j["claim_downgrade"])
        self.assertEqual(len(j["claim_downgrade_reasons"]), 1)
        self.assertIn("alignment_ratio_below_threshold",
                      j["claim_downgrade_reasons"][0])

    def test_test_mae_just_above_boundary_downgrades(self):
        j = replication_judgment([0.12, 0.12, 0.12], [0.02, 0.02, 0.02], 0.016307)
        self.assertTrue(j["ratio_passed"])
        self.assertFalse(j["test_passed"])
        self.assertFalse(j["replication_supported"])
        self.assertTrue(j["claim_downgrade"])
        self.assertEqual(len(j["claim_downgrade_reasons"]), 1)
        self.assertIn("fold1_test_mae_above_threshold",
                      j["claim_downgrade_reasons"][0])
        self.assertIn("fold-0-specific", j["claim_downgrade_reasons"][0])

    def test_both_legs_fail_two_reasons(self):
        j = replication_judgment([0.03, 0.03, 0.03], [0.02, 0.02, 0.02], 0.02)
        self.assertFalse(j["replication_supported"])
        self.assertEqual(len(j["claim_downgrade_reasons"]), 2)

    def test_ratio_uses_three_seed_means(self):
        # Means: none 0.110, atomref 0.020 -> ratio 5.5 (fold-0-like).
        j = replication_judgment([0.10, 0.11, 0.12], [0.019, 0.020, 0.021], 0.0136)
        self.assertAlmostEqual(j["none_mean_mae"], 0.11)
        self.assertAlmostEqual(j["atomref_mean_mae"], 0.020)
        self.assertAlmostEqual(j["ratio_none_over_atomref"], 5.5)
        self.assertTrue(j["replication_supported"])
        self.assertIn("no re-selection", j["no_reselection_note"])
        self.assertEqual(j["test_mae_threshold"], TEST_MAE_THRESHOLD)

    def test_invalid_inputs_refused(self):
        with self.assertRaises(ValueError):
            replication_judgment([0.1, 0.1], [0.02, 0.02, 0.02], 0.014)
        with self.assertRaises(ValueError):
            replication_judgment([0.1] * 3, [0.0] * 3, 0.014)
        with self.assertRaises(ValueError):
            replication_judgment([0.1] * 3, [0.02] * 3, float("nan"))


def _nested_stub(full_len, train_size, val_size, split_seed=42, fold=0):
    """Replica of energy_alignment.nested_fixed_val_indices semantics
    (one permutation, val first, then train; fold enters RNG seed),
    used to verify nestedness without importing the repo module."""
    rng = np.random.RandomState(int(split_seed) + int(fold) * 100003)
    perm = rng.permutation(full_len)
    val_idx = [int(i) for i in perm[:val_size]]
    train_idx = [int(i) for i in perm[val_size:val_size + train_size]]
    return train_idx, val_idx


class TestNestedControl(unittest.TestCase):
    def test_control_is_nested_subset_same_val(self):
        pool_len = 101201 + 5000
        inner_idx, val_idx = _nested_stub(pool_len, 101201, 5000,
                                          split_seed=42, fold=1)
        ctrl = control_train_indices(inner_idx, CONTROL_N)
        # Identical to a direct N=5,000 nested call, same val.
        ctrl_direct, val_direct = _nested_stub(pool_len, CONTROL_N, 5000,
                                               split_seed=42, fold=1)
        self.assertEqual(ctrl, ctrl_direct)
        self.assertEqual(val_idx, val_direct)
        # Nested: control subset of inner train, disjoint from val.
        self.assertTrue(set(ctrl) <= set(inner_idx))
        self.assertFalse(set(ctrl) & set(val_idx))
        self.assertEqual(len(ctrl), CONTROL_N)
        self.assertEqual(len(set(ctrl)), CONTROL_N)

    def test_fold1_split_differs_from_fold0(self):
        pool_len = 101201 + 5000
        inner1, val1 = _nested_stub(pool_len, 101201, 5000, split_seed=42, fold=1)
        inner0, val0 = _nested_stub(pool_len, 101201, 5000, split_seed=42, fold=0)
        self.assertNotEqual(val1, val0)
        self.assertNotEqual(inner1[:CONTROL_N], inner0[:CONTROL_N])

    def test_control_size_guards(self):
        with self.assertRaises(ValueError):
            control_train_indices([1, 2, 3], 0)
        with self.assertRaises(ValueError):
            control_train_indices([1, 2, 3], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

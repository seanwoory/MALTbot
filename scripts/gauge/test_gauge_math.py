#!/usr/bin/env python3
"""Unit tests for gauge_math (NumPy only; no torch locally).

Run: python3 -m unittest test_gauge_math -v   (from this directory)

Covers the prereg A implementation requirements: projection orthogonality,
no composition leakage into the backbone gradient, random/scalar subspace
dimensions, AtomRef update direction, surrogate-loss equivalence
(finite differences), val/test separation guards, and the offset-scan
perturbation interface.  The torch training loop itself is NOT covered
(torch is unavailable in the staging environment); the runner mirrors
surrogate_loss_and_grads line by line and must be smoke-tested on Kaggle
with --limit-runs 1 before the grid (see README).
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np

import gauge_math as gm

HERE = Path(__file__).resolve().parent


def make_C(n=200, n_el=30, seed=7):
    rng = np.random.RandomState(seed)
    C = np.zeros((n, n_el))
    for i in range(n):
        k = rng.choice([2, 3, 4])
        els = rng.choice(n_el, size=k, replace=False)
        C[i, els] = rng.dirichlet(np.ones(k))
    return C


class TestProjectionBases(unittest.TestCase):
    def setUp(self):
        self.C = make_C()

    def test_gauge_orthonormal_and_spans_col_C(self):
        Q = gm.projection_basis(self.C, "gauge")
        k = gm.composition_rank(self.C)
        self.assertEqual(Q.shape, (200, k))
        np.testing.assert_allclose(Q.T @ Q, np.eye(k), atol=1e-10)
        # (I - P) C = 0: every composition direction is inside the subspace
        np.testing.assert_allclose(self.C - Q @ (Q.T @ self.C), 0, atol=1e-10)

    def test_projection_idempotent_symmetric(self):
        Q = gm.projection_basis(self.C, "gauge")
        rng = np.random.RandomState(1)
        v = rng.standard_normal(200)
        Pv = gm.project(Q, v)
        np.testing.assert_allclose(gm.project(Q, Pv), Pv, atol=1e-12)
        w = rng.standard_normal(200)
        self.assertAlmostEqual(float(w @ Pv), float(gm.project(Q, w) @ v), places=10)

    def test_random_same_dimension_orthonormal_seeded(self):
        Qg = gm.projection_basis(self.C, "gauge")
        Qr = gm.projection_basis(self.C, "random", seed=42)
        self.assertEqual(Qr.shape, Qg.shape)  # same dimension as gauge
        np.testing.assert_allclose(Qr.T @ Qr, np.eye(Qr.shape[1]), atol=1e-10)
        Qr2 = gm.projection_basis(self.C, "random", seed=42)
        np.testing.assert_array_equal(Qr, Qr2)  # deterministic per seed
        Qr3 = gm.projection_basis(self.C, "random", seed=43)
        self.assertFalse(np.allclose(Qr, Qr3))
        # random subspace does not contain col(C)
        resid = self.C - Qr @ (Qr.T @ self.C)
        self.assertGreater(float(np.linalg.norm(resid)), 0.1 * float(np.linalg.norm(self.C)))

    def test_scalar_dimension_one_constant(self):
        Q = gm.projection_basis(self.C, "scalar")
        self.assertEqual(Q.shape, (200, 1))
        rng = np.random.RandomState(2)
        v = rng.standard_normal(200)
        np.testing.assert_allclose(gm.project(Q, v), np.full(200, v.mean()), atol=1e-12)

    def test_none_empty(self):
        Q = gm.projection_basis(self.C, "none")
        self.assertEqual(Q.shape, (200, 0))
        np.testing.assert_array_equal(gm.project(Q, np.ones(200)), np.zeros(200))

    def test_batch_scope_degeneracy_at_b32(self):
        # The documented reason per-batch projection is not the default:
        # rank(C_batch) = B almost surely, so P = I and grad_E = 0.
        rng = np.random.RandomState(3)
        C84 = make_C(n=32, n_el=84, seed=11)
        self.assertEqual(gm.composition_rank(C84), 32)
        Q = gm.projection_basis(C84, "gauge")
        v = rng.standard_normal(32)
        np.testing.assert_allclose(gm.project(Q, v), v, atol=1e-10)


class TestSurrogateGradients(unittest.TestCase):
    def setUp(self):
        self.C = make_C()
        self.rng = np.random.RandomState(5)
        self.a = self.rng.standard_normal(30)
        self.y = self.rng.standard_normal(200)
        self.E = self.y - self.C @ self.a + 0.05 * self.rng.standard_normal(200)
        self.idx = np.arange(0, 200, 7)  # a "batch" of 29

    def _s_table_current(self):
        return gm.huber_s(self.E + self.C @ self.a - self.y)

    def test_finite_difference_equivalence(self):
        # Analytic grads of the surrogate == finite differences of its value
        # (g treated as constant), for every projection kind.
        s_table = self._s_table_current() + 0.01 * self.rng.standard_normal(200)
        for kind in ("none", "gauge", "random", "scalar"):
            Q = gm.projection_basis(self.C, kind, seed=42)
            Eb, yb, Cb = self.E[self.idx], self.y[self.idx], self.C[self.idx]
            loss, gE, ga, _ = gm.surrogate_loss_and_grads(
                Eb, yb, Cb, self.a, Q, s_table, self.idx
            )
            eps = 1e-6
            for j in range(len(Eb)):
                d = np.zeros_like(Eb); d[j] = eps
                lp, *_ = gm.surrogate_loss_and_grads(Eb + d, yb, Cb, self.a, Q, s_table, self.idx)
                lm, *_ = gm.surrogate_loss_and_grads(Eb - d, yb, Cb, self.a, Q, s_table, self.idx)
                self.assertAlmostEqual(gE[j], (lp - lm) / (2 * eps), places=5,
                                       msg=f"{kind} grad_E[{j}]")
            for j in range(len(self.a)):
                d = np.zeros_like(self.a); d[j] = eps
                lp, *_ = gm.surrogate_loss_and_grads(Eb, yb, Cb, self.a + d, Q, s_table, self.idx)
                lm, *_ = gm.surrogate_loss_and_grads(Eb, yb, Cb, self.a - d, Q, s_table, self.idx)
                self.assertAlmostEqual(ga[j], (lp - lm) / (2 * eps), places=5,
                                       msg=f"{kind} grad_a[{j}]")

    def test_no_composition_leakage_gauge(self):
        # Pure composition residual: r = C delta (unsaturated), s = C delta.
        # Gauge backbone gradient must be exactly 0; none/scalar/random leak.
        delta = 0.01 * self.rng.standard_normal(30)
        E = self.y - self.C @ self.a + self.C @ delta
        s_table = gm.huber_s(E + self.C @ self.a - self.y)
        np.testing.assert_allclose(s_table, self.C @ delta, atol=1e-12)
        for kind, expect_zero in (("gauge", True), ("none", False),
                                  ("scalar", False), ("random", False)):
            Q = gm.projection_basis(self.C, kind, seed=42)
            _, gE, _, _ = gm.surrogate_loss_and_grads(
                E[self.idx], self.y[self.idx], self.C[self.idx],
                self.a, Q, s_table, self.idx,
            )
            if expect_zero:
                np.testing.assert_allclose(gE, 0, atol=1e-12)
            else:
                self.assertGreater(float(np.linalg.norm(gE)), 1e-6, kind)

    def test_projected_gradient_orthogonal_full_vector(self):
        # With a fresh table, the full-train backbone gradient (I-P)s is
        # orthogonal to the composition subspace: Q^T (I-P) s = 0.
        s = self._s_table_current()
        Q = gm.projection_basis(self.C, "gauge")
        np.testing.assert_allclose(Q.T @ (s - gm.project(Q, s)), 0, atol=1e-12)
        # and the batch slice equals the surrogate grad_E * B
        _, gE, _, _ = gm.surrogate_loss_and_grads(
            self.E[self.idx], self.y[self.idx], self.C[self.idx],
            self.a, Q, s, self.idx,
        )
        np.testing.assert_allclose(
            gE * len(self.idx), (s - gm.project(Q, s))[self.idx], atol=1e-12
        )

    def test_atomref_gradient_and_update_direction(self):
        # grad_a = C^T s / B regardless of projection kind (a receives the
        # full composition gradient); a gradient-descent step on a moves
        # toward a + delta when the residual is C delta.
        delta = 0.01 * self.rng.standard_normal(30)
        E = self.y - self.C @ self.a + self.C @ delta
        s_table = gm.huber_s(E + self.C @ self.a - self.y)
        grads = []
        for kind in ("none", "gauge", "random", "scalar"):
            Q = gm.projection_basis(self.C, kind, seed=42)
            _, _, ga, s_b = gm.surrogate_loss_and_grads(
                E[self.idx], self.y[self.idx], self.C[self.idx],
                self.a, Q, s_table, self.idx,
            )
            grads.append(ga)
            np.testing.assert_allclose(
                ga, self.C[self.idx].T @ s_b / len(self.idx), atol=1e-12
            )
        for ga in grads[1:]:
            np.testing.assert_allclose(ga, grads[0], atol=1e-12)
        # Prediction is too high by C delta, so a must move by -delta:
        # descent direction -grad_a has positive inner product with -delta
        # (full batch version, C full column rank here).
        _, _, ga_full, _ = gm.surrogate_loss_and_grads(
            E, self.y, self.C, self.a,
            gm.projection_basis(self.C, "gauge"), s_table, np.arange(200),
        )
        self.assertGreater(float(-ga_full @ (-delta)), 0.0)
        # a small descent step reduces the residual norm
        a_step = self.a - 0.5 * ga_full / np.linalg.norm(ga_full) * np.linalg.norm(delta)
        self.assertLess(np.linalg.norm(self.C @ (a_step - (self.a - delta))),
                        np.linalg.norm(self.C @ delta))

    def test_contamination_ratio_bounds(self):
        Q = gm.projection_basis(self.C, "gauge")
        delta = self.rng.standard_normal(30)
        self.assertAlmostEqual(
            gm.contamination_ratio(self.C @ delta, Q), 1.0, places=10
        )
        s = self.rng.standard_normal(200)
        s_perp = s - gm.project(Q, s)
        self.assertAlmostEqual(gm.contamination_ratio(s_perp, Q), 0.0, places=10)
        self.assertEqual(gm.contamination_ratio(np.zeros(200), Q), 0.0)


class TestGuardsAndGrid(unittest.TestCase):
    def test_frozen_config_valid(self):
        gm.validate_config(gm.FROZEN_CONFIG)

    def test_config_rejects_test_contact(self):
        for bad in ({"test_evaluated": True}, {"skip_test_eval": False},
                    {"fold": 1}, {"ns": [20000]}, {"seeds": [1]}):
            cfg = dict(gm.FROZEN_CONFIG); cfg.update(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                gm.validate_config(cfg)

    def test_grid_is_30_preregistered_runs(self):
        runs = gm.grid_runs()
        self.assertEqual(len(runs), 30)
        self.assertEqual(
            {(r["arm"], r["n_train"], r["seed"]) for r in runs},
            {(a, n, s) for a in gm.ARM_ORDER for n in (1000, 5000)
             for s in (42, 43, 44)},
        )
        # N=5000 blocks first (kill-switch N), complete arm sets per block
        self.assertTrue(all(r["n_train"] == 5000 for r in runs[:15]))
        self.assertEqual({r["arm"] for r in runs[:5]}, set(gm.ARM_ORDER))

    def test_arm_specs_match_prereg(self):
        self.assertEqual(gm.ARMS["none_ft"].atomref_init, "zero")
        self.assertFalse(gm.ARMS["none_ft"].atomref_trainable)
        self.assertFalse(gm.ARMS["atomref_frozen_ft"].atomref_trainable)
        for arm in ("gauge_ft", "random_ft", "scalar_ft"):
            self.assertTrue(gm.ARMS[arm].atomref_trainable)
            self.assertEqual(gm.ARMS[arm].atomref_init, "fitted")
        self.assertEqual(
            [gm.ARMS[a].projection for a in gm.ARM_ORDER],
            ["none", "none", "gauge", "random", "scalar"],
        )

    def test_runner_never_touches_test_split(self):
        # Static guard: the torch runner must not reference the test-split
        # accessors or Matbench recording at all.
        src = (HERE / "run_gauge_ft.py").read_text(encoding="utf-8")
        for token in ("get_test_data", "task.record", ".record(",
                      "test_targets", "test_refs", "test_x", "test_y"):
            self.assertNotIn(token, src, f"forbidden token in runner: {token}")
        # and it must assert the frozen guards before loading data
        self.assertIn("validate_config", src)
        self.assertIn('"test_evaluated": False', src)


class TestPerturbationInterface(unittest.TestCase):
    def test_exact_rms_scale(self):
        C = make_C()
        a0 = np.random.RandomState(0).standard_normal(30)
        for scale in (0.0, 0.1, 0.3, 1.0, 3.0):
            a_init, delta = gm.apply_perturbation(a0, C, scale, seed=42)
            rms = float(np.sqrt(np.mean((C @ delta) ** 2)))
            self.assertAlmostEqual(rms, scale, places=10)
            np.testing.assert_allclose(a_init, a0 + delta)
        a_init, delta = gm.apply_perturbation(a0, C, 1.0, seed=42)
        a_init2, _ = gm.apply_perturbation(a0, C, 1.0, seed=42)
        np.testing.assert_array_equal(a_init, a_init2)  # seeded


class TestValMetrics(unittest.TestCase):
    def test_metrics(self):
        m = gm.val_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.1, 0.9, 2.2]))
        self.assertAlmostEqual(m["mae"], 0.4 / 3, places=12)
        self.assertAlmostEqual(m["bias"], 0.2 / 3, places=12)
        self.assertGreater(m["pearson"], 0.99)
        self.assertEqual(m["nan_count"], 0)


if __name__ == "__main__":
    unittest.main()

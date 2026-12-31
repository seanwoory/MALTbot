#!/usr/bin/env python3
"""Gauge-projection fine-tuning: math core (NumPy only, unit-testable).

Preregistration: ../prereg_A_gauge_projection.md (2026-12-30).  This module
holds every frozen design choice and the exact gradient algebra so the torch
runner (run_gauge_ft.py) is a thin execution shell.  See MATH.md for the
full derivation.  Summary:

Notation for one training set of N structures (energies in eV/atom):
  E_i   backbone (CHGNet) energy output for structure i
  C     N x n_el atomic-fraction matrix (rows sum to 1 on the train split)
  a     AtomRef vector (per-element reference energies)
  y     formation-energy targets
  r_i   = E_i + (C a)_i - y_i          (prediction minus target)
  s_i   = clamp(r_i, -delta, delta)    (Huber gradient wrt E_i, times B)
  Q     orthonormal basis of the projection subspace in R^N, P = Q Q^T

Arms differ only in (a_init, a_trainable, Q):
  none_ft            a = 0 frozen,        Q = none   (H3 unaligned twin)
  atomref_frozen_ft  a = a0 frozen,       Q = none   (Huang procedure, H3)
  gauge_ft           a = a0 trainable,    Q = basis of col(C)
  random_ft          a = a0 trainable,    Q = random orthonormal, same rank
  scalar_ft          a = a0 trainable,    Q = 1/sqrt(N) * ones

Surrogate loss per minibatch S (size B), with g = (P s_table)_S detached:
  L = mean_i huber(r_i) - (1/B) * sum_{i in S} sg[g_i] * E_i
so that
  dL/dE_S = (s_S - g) / B        (backbone: projected gradient)
  dL/da   = C_S^T s_S / B        (AtomRef: full composition gradient)
When s_table equals the current full-train s, dL/dE_S is exactly the
gauge-projected full-batch gradient restricted to the batch.  s_table is a
rolling table of per-sample Huber gradients, refreshed whenever a sample is
in the current batch (age <= 1 epoch); see MATH.md for the staleness bound
discussion.  Per-batch projection (Q from C_S alone) is NOT used by
default: at B=32, rank(C_S) = 32 almost surely, so P = I and the backbone
gradient vanishes identically (degenerate).  It remains available as
projection_scope="batch" for ablation only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# Frozen configuration (fixed before execution; do not tune post hoc).
# Hyperparameters match the H3 runs' EFFECTIVE_CONFIG (Kaggle 2026-12-28):
# epochs=5, batch=32, lr=1e-5, wd=1e-4, patience=2, split_seed=42,
# fixed val 5000, alignment ridge 1e-6, Huber delta=1 (nn.HuberLoss default),
# AdamW default betas/eps.  AtomRef rules are new (prereg A) and fixed here.
# --------------------------------------------------------------------------
FROZEN_CONFIG: dict = {
    "task": "matbench_mp_e_form",
    "fold": 0,
    "epochs": 5,
    "batch_size": 32,
    "lr_backbone": 1e-5,
    "weight_decay_backbone": 1e-4,
    "adam_betas": [0.9, 0.999],
    "adam_eps": 1e-8,
    "huber_delta": 1.0,
    "early_stopping_patience": 2,
    "split_seed": 42,
    "fixed_val_size": 5000,
    "alignment_ridge": 1e-6,
    # AtomRef: init = ridge fit a0 on inner-train residuals (same fit as H3
    # arm 2) for every aligned arm; trainable arms use a separate AdamW
    # group.  lr 1e-3 lets a track backbone drift within 5 epochs
    # (max travel ~0.16 eV/atom at N=1000, ~0.79 at N=5000 if the gradient
    # sign is consistent); weight decay 0 because shrinking reference
    # energies toward 0 has no physical meaning.
    "atomref_lr": 1e-3,
    "atomref_weight_decay": 0.0,
    "atomref_init": "fitted",  # fitted | zero | perturbed (offset scan)
    "projection_scope": "train_table",  # train_table | batch (degenerate)
    "ns": [1000, 5000],
    "seeds": [42, 43, 44],
    "skip_test_eval": True,
    "test_evaluated": False,
    "strict_failures": True,
}


@dataclass(frozen=True)
class ArmSpec:
    name: str
    projection: str  # none | gauge | random | scalar
    atomref_init: str  # zero | fitted
    atomref_trainable: bool


ARMS: dict[str, ArmSpec] = {
    "none_ft": ArmSpec("none_ft", "none", "zero", False),
    "atomref_frozen_ft": ArmSpec("atomref_frozen_ft", "none", "fitted", False),
    "gauge_ft": ArmSpec("gauge_ft", "gauge", "fitted", True),
    "random_ft": ArmSpec("random_ft", "random", "fitted", True),
    "scalar_ft": ArmSpec("scalar_ft", "scalar", "fitted", True),
}
ARM_ORDER = list(ARMS.keys())


def validate_config(cfg: dict) -> None:
    """Hard guards.  Any violation aborts before data is touched."""
    if cfg.get("test_evaluated") is not False:
        raise ValueError("test_evaluated must be False for prereg A runs")
    if cfg.get("skip_test_eval") is not True:
        raise ValueError("skip_test_eval must be True (test set never loaded)")
    if int(cfg.get("fold", -1)) != 0:
        raise ValueError("prereg A is fold 0 only")
    for n in cfg.get("ns", []):
        if int(n) not in (1000, 5000):
            raise ValueError(f"N={n} outside preregistered {{1000, 5000}}")
    for s in cfg.get("seeds", []):
        if int(s) not in (42, 43, 44):
            raise ValueError(f"seed={s} outside preregistered {{42, 43, 44}}")
    if cfg.get("projection_scope") not in ("train_table", "batch"):
        raise ValueError("projection_scope must be train_table or batch")
    if cfg.get("atomref_init") not in ("fitted", "zero", "perturbed"):
        raise ValueError("atomref_init must be fitted, zero, or perturbed")


def grid_runs(cfg: dict | None = None) -> list[dict]:
    """The 30 preregistered runs, ordered so any prefix is interpretable:
    complete (arm x seed) blocks at N=5000 first (kill-switch N), then
    N=1000."""
    cfg = cfg or FROZEN_CONFIG
    runs = []
    for n in sorted(cfg["ns"], reverse=True):
        for seed in cfg["seeds"]:
            for arm in ARM_ORDER:
                runs.append({"arm": arm, "n_train": int(n), "seed": int(seed)})
    return runs


# --------------------------------------------------------------------------
# Huber gradient and projection bases
# --------------------------------------------------------------------------
def huber_s(pred_minus_true: np.ndarray, delta: float = 1.0) -> np.ndarray:
    """s_i = d/dE_i [B * mean huber] = clamp(r_i, -delta, delta)."""
    return np.clip(np.asarray(pred_minus_true, dtype=float), -delta, delta)


def huber_value(r: np.ndarray, delta: float = 1.0) -> np.ndarray:
    a = np.abs(np.asarray(r, dtype=float))
    return np.where(a <= delta, 0.5 * r**2, delta * (a - 0.5 * delta))


def composition_rank(C: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(np.asarray(C, dtype=float)))


def projection_basis(
    C: np.ndarray, kind: str, seed: int | None = None
) -> np.ndarray:
    """Orthonormal basis Q (N x k) of the projection subspace.

    gauge:  col(C) via SVD, k = rank(C).
    random: uniform random k-dim subspace, k = rank(C) (same dimension as
            gauge; negative control).  Seeded by the run seed.
    scalar: constant direction only, k = 1.
    none:   empty basis, k = 0.
    """
    C = np.asarray(C, dtype=float)
    n = C.shape[0]
    if kind == "none":
        return np.zeros((n, 0))
    if kind == "scalar":
        return np.ones((n, 1)) / np.sqrt(n)
    if kind == "gauge":
        U, sv, _ = np.linalg.svd(C, full_matrices=False)
        tol = max(C.shape) * np.finfo(float).eps * (sv[0] if len(sv) else 0.0)
        k = int((sv > tol).sum())
        return U[:, :k]
    if kind == "random":
        k = composition_rank(C)
        rng = np.random.RandomState(0 if seed is None else int(seed))
        G = rng.standard_normal((n, k))
        Q, _ = np.linalg.qr(G)
        return Q[:, :k]
    raise ValueError(f"unknown projection kind {kind!r}")


def project(Q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """P v with P = Q Q^T (zero vector for the empty basis)."""
    v = np.asarray(v, dtype=float)
    if Q.shape[1] == 0:
        return np.zeros_like(v)
    return Q @ (Q.T @ v)


def contamination_ratio(s: np.ndarray, Q_gauge: np.ndarray) -> float:
    """||P_C s|| / ||s||: fraction of the Huber-gradient norm lying in the
    composition subspace.  This is the preregistered diagnostic, computed
    with the gauge basis in every arm (including none/frozen)."""
    s = np.asarray(s, dtype=float)
    denom = float(np.linalg.norm(s))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(project(Q_gauge, s)) / denom)


# --------------------------------------------------------------------------
# Surrogate loss: reference implementation (NumPy) mirroring the torch loss.
# g = (P s_table)_S is treated as a constant (stop-gradient).
# --------------------------------------------------------------------------
def surrogate_loss_and_grads(
    E: np.ndarray,
    y: np.ndarray,
    C_batch: np.ndarray,
    a: np.ndarray,
    Q: np.ndarray,
    s_table: np.ndarray,
    batch_idx: np.ndarray,
    delta: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (loss, grad_E_batch, grad_a, s_batch).

    grad_E_batch = (s_batch - (P s_table)_batch) / B
    grad_a       = C_batch^T s_batch / B
    """
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=float)
    C_batch = np.asarray(C_batch, dtype=float)
    a = np.asarray(a, dtype=float)
    B = len(E)
    r = E + C_batch @ a - y
    s_batch = huber_s(r, delta)
    g = project(Q, np.asarray(s_table, dtype=float))[np.asarray(batch_idx)]
    loss = float(np.mean(huber_value(r, delta)) - np.mean(g * E))
    grad_E = (s_batch - g) / B
    grad_a = C_batch.T @ s_batch / B
    return loss, grad_E, grad_a, s_batch


# --------------------------------------------------------------------------
# Offset-scan interface (prereg A kill switch 3; design in
# OFFSET_SCAN_MEMO.md, not part of the 30-run grid).
# --------------------------------------------------------------------------
def apply_perturbation(
    a0: np.ndarray, C: np.ndarray, scale_rms: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (a_init, delta_a) with RMS(C @ delta_a) == scale_rms exactly
    (eV/atom on the train split), delta_a a seeded random direction in
    element space.  scale_rms=0 returns a0 unchanged."""
    a0 = np.asarray(a0, dtype=float)
    C = np.asarray(C, dtype=float)
    if scale_rms < 0:
        raise ValueError("scale_rms must be >= 0")
    if scale_rms == 0.0:
        return a0.copy(), np.zeros_like(a0)
    rng = np.random.RandomState(int(seed))
    direction = rng.standard_normal(len(a0))
    rms = float(np.sqrt(np.mean((C @ direction) ** 2)))
    if rms == 0.0:
        raise ValueError("perturbation direction lies in null(C)")
    delta_a = direction * (scale_rms / rms)
    return a0 + delta_a, delta_a


# --------------------------------------------------------------------------
# Validation metrics (artifact recomputation; mirrors energy_alignment
# conventions: bias = mean(y_pred - y_true)).
# --------------------------------------------------------------------------
def val_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(yt) != len(yp):
        raise ValueError("y_true/y_pred length mismatch")
    mask = np.isfinite(yt) & np.isfinite(yp)
    out = {
        "n": int(mask.sum()),
        "nan_count": int((~np.isfinite(yp)).sum()),
        "mae": None,
        "bias": None,
        "pearson": None,
    }
    if not np.any(mask):
        return out
    resid = yp[mask] - yt[mask]
    out["mae"] = float(np.mean(np.abs(resid)))
    out["bias"] = float(np.mean(resid))
    if np.std(yt[mask]) > 0 and np.std(yp[mask]) > 0:
        out["pearson"] = float(np.corrcoef(yt[mask], yp[mask])[0, 1])
    return out

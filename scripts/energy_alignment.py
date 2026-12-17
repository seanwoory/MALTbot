#!/usr/bin/env python3
"""Energy-reference alignment for transferring CHGNet to formation energy.

The pretrained model predicts an energy on its own reference scale.  We fit a
correction ``c(composition)`` to the residuals ``y - e_pretrained`` on the
inner training split only, train against ``y - c``, and add ``c`` back at
prediction time.  Modes:

- ``none``: no correction (legacy behaviour / ablation baseline).
- ``scalar``: one constant offset.
- ``atomref``: per-element reference energies, ``c = sum_i x_i * a_i`` with
  ``x_i`` the atomic fraction, fit by ridge-regularised least squares.
- ``composition_head``: no explicit correction; the trainable composition /
  readout head is expected to absorb the offset (legacy head-freeze setup).
- ``shuffled_atomref``: negative control.  AtomRef is fit as usual, then the
  per-element coefficients are permuted across elements before use, so any
  improvement cannot be attributed to a generic linear correction.

This module depends only on NumPy so it can be unit-tested without torch,
matbench, or chgnet installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

ALIGNMENT_MODES = ("none", "scalar", "atomref", "composition_head", "shuffled_atomref")


@dataclass
class AlignmentModel:
    mode: str = "none"
    scalar_offset: float = 0.0
    elements: list[str] = field(default_factory=list)
    coefficients: list[float] = field(default_factory=list)
    ridge: float = 1e-6
    fit_n: int = 0
    fit_residual_mae_before: float | None = None
    fit_residual_mae_after: float | None = None
    shuffle_seed: int | None = None

    def correction(self, compositions: Sequence[Mapping[str, float]]) -> np.ndarray:
        if self.mode == "scalar":
            return np.full(len(compositions), self.scalar_offset, dtype=float)
        if self.mode in ("atomref", "shuffled_atomref"):
            if not self.elements:
                return np.zeros(len(compositions), dtype=float)
            index = {el: i for i, el in enumerate(self.elements)}
            matrix = np.zeros((len(compositions), len(self.elements)), dtype=float)
            for row, comp in enumerate(compositions):
                for el, frac in comp.items():
                    if el in index:
                        matrix[row, index[el]] = float(frac)
            return matrix @ np.asarray(self.coefficients, dtype=float)
        # none / composition_head: no explicit correction.
        return np.zeros(len(compositions), dtype=float)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "scalar_offset": self.scalar_offset,
            "elements": list(self.elements),
            "coefficients": list(self.coefficients),
            "ridge": self.ridge,
            "fit_n": self.fit_n,
            "fit_residual_mae_before": self.fit_residual_mae_before,
            "fit_residual_mae_after": self.fit_residual_mae_after,
            "fit_split": "inner_train_only",
            "shuffle_seed": self.shuffle_seed,
        }


def composition_fractions(structure) -> dict[str, float]:
    """Atomic fractions from a pymatgen Structure (or a plain mapping)."""
    if isinstance(structure, Mapping):
        total = float(sum(structure.values()))
        if total <= 0:
            raise ValueError("composition fractions must sum to a positive value")
        return {str(k): float(v) / total for k, v in structure.items()}
    comp = structure.composition
    out: dict[str, float] = {}
    for el in comp.elements:
        out[str(el.symbol)] = float(comp.get_atomic_fraction(el))
    return out


def composition_matrix(compositions, elements=None):
    """Atomic-fraction feature matrix for a composition-aware readout head.

    ``elements`` fixes the column order (pass the inner-train element set at
    prediction time); when omitted it is the sorted union over ``compositions``.
    Elements outside the fixed set are ignored, so validation compositions
    never extend the feature space.
    """
    if elements is None:
        elements = sorted({el for comp in compositions for el in comp})
    index = {el: i for i, el in enumerate(elements)}
    matrix = np.zeros((len(compositions), len(elements)), dtype=float)
    for row, comp in enumerate(compositions):
        for el, frac in comp.items():
            if el in index:
                matrix[row, index[el]] = float(frac)
    return matrix, list(elements)

def fit_alignment(
    mode: str,
    compositions: Sequence[Mapping[str, float]],
    residuals: Sequence[float],
    ridge: float = 1e-6,
    shuffle_seed: int = 1234,
) -> AlignmentModel:
    """Fit the correction on inner-train residuals ``y - e_pretrained``."""
    if mode not in ALIGNMENT_MODES:
        raise ValueError(f"alignment_mode must be one of {ALIGNMENT_MODES}, got {mode!r}")
    r = np.asarray(residuals, dtype=float).reshape(-1)
    if len(compositions) != len(r):
        raise ValueError("compositions and residuals must have the same length")
    finite = np.isfinite(r)
    if not np.all(finite):
        raise ValueError(
            f"cannot fit alignment: {int((~finite).sum())}/{len(r)} pretrained "
            "predictions are non-finite on the inner training split"
        )
    model = AlignmentModel(mode=mode, ridge=float(ridge), fit_n=int(len(r)))
    if len(r):
        model.fit_residual_mae_before = float(np.mean(np.abs(r)))
    if mode == "scalar":
        model.scalar_offset = float(np.mean(r)) if len(r) else 0.0
    elif mode in ("atomref", "shuffled_atomref"):
        elements = sorted({el for comp in compositions for el in comp})
        model.elements = elements
        if elements and len(r):
            index = {el: i for i, el in enumerate(elements)}
            matrix = np.zeros((len(compositions), len(elements)), dtype=float)
            for row, comp in enumerate(compositions):
                for el, frac in comp.items():
                    matrix[row, index[el]] = float(frac)
            # Ridge solve: (X^T X + ridge * I) a = X^T r
            gram = matrix.T @ matrix + float(ridge) * np.eye(len(elements))
            model.coefficients = [float(v) for v in np.linalg.solve(gram, matrix.T @ r)]
        else:
            model.coefficients = [0.0] * len(elements)
        if mode == "shuffled_atomref" and len(model.coefficients) > 1:
            # Negative control: same coefficient multiset, wrong elements.
            perm = np.random.RandomState(int(shuffle_seed)).permutation(
                len(model.coefficients)
            )
            if np.all(perm == np.arange(len(perm))):
                perm = np.roll(perm, 1)
            model.coefficients = [model.coefficients[int(i)] for i in perm]
            model.shuffle_seed = int(shuffle_seed)
    if len(r):
        model.fit_residual_mae_after = float(
            np.mean(np.abs(r - model.correction(compositions)))
        )
    return model


def resolve_fractions(params: Mapping) -> dict:
    """Resolve data-selection fractions with a single, explicit semantics.

    - ``data_fraction``: fraction of the fold *train pool* selected once,
      before the inner train/val split.  This is the only subsampling of
      training data.
    - ``test_fraction``: fraction of the fold test set evaluated.  Defaults
      to 1.0; anything below 1.0 is a smoke run and must never be recorded
      with Matbench.
    - ``val_ratio``: fraction of the selected train pool held out as inner
      validation (default 0.1).
    - Legacy ``train_fraction`` is accepted as an alias for
      ``data_fraction`` only when ``data_fraction`` itself is absent.
      Legacy ``val_fraction`` is ignored (it caused the historical double
      subsampling) and reported in ``ignored_legacy_keys``.
    """
    ignored: list[str] = []
    if "data_fraction" in params:
        data_fraction = float(params["data_fraction"])
        if "train_fraction" in params:
            ignored.append("train_fraction")
    elif "train_fraction" in params:
        data_fraction = float(params["train_fraction"])
    else:
        data_fraction = 1.0
    if "val_fraction" in params:
        ignored.append("val_fraction")
    test_fraction = float(params.get("test_fraction", 1.0))
    val_ratio = float(params.get("val_ratio", 0.1))
    for name, value in (
        ("data_fraction", data_fraction),
        ("test_fraction", test_fraction),
        ("val_ratio", val_ratio),
    ):
        if not (0.0 < value <= 1.0):
            raise ValueError(f"{name} must be in (0, 1], got {value}")
    if val_ratio >= 1.0:
        raise ValueError("val_ratio must be < 1 so an inner train split remains")
    return {
        "data_fraction": data_fraction,
        "test_fraction": test_fraction,
        "val_ratio": val_ratio,
        "ignored_legacy_keys": ignored,
    }


def record_eligibility(
    *,
    record_mode: str,
    test_fraction: float,
    skipped_test: int,
    nan_count: int,
    n_preds: int,
    full_test_len: int,
) -> tuple[bool, str | None]:
    """Decide whether ``task.record`` may be called for one fold."""
    if record_mode not in ("auto", "never", "require"):
        raise ValueError("record_mode must be one of auto/never/require")
    reasons: list[str] = []
    if record_mode == "never":
        reasons.append("record_mode=never")
    if test_fraction < 1.0:
        reasons.append(f"test_fraction={test_fraction}<1 (smoke evaluation)")
    if skipped_test > 0:
        reasons.append(f"skipped_test={skipped_test}")
    if nan_count > 0:
        reasons.append(f"nan_predictions={nan_count}")
    if n_preds != full_test_len:
        reasons.append(f"len(preds)={n_preds} != full_test_len={full_test_len}")
    if reasons:
        return False, "; ".join(reasons)
    return True, None


def strict_skip_violation(
    *,
    skipped_train: int,
    skipped_test: int,
    skip_test_eval: bool,
) -> str | None:
    """Strict-mode verdict for cache-missing (skipped) structures.

    Train skips (which include the fixed validation block, carved from
    the train pool) are always a violation.  Test skips are a violation
    only when the test set is actually evaluated: with
    ``skip_test_eval=True`` the test structures are deliberately never
    cached, so every test row counts as "skipped" and must not abort a
    validation-only run.  NaN predictions are handled separately by the
    runner and remain strict failures in all modes.
    """
    reasons: list[str] = []
    if skipped_train > 0:
        reasons.append(f"skipped_train={skipped_train}")
    if skipped_test > 0 and not skip_test_eval:
        reasons.append(f"skipped_test={skipped_test}")
    if reasons:
        return "; ".join(reasons)
    return None


def nested_fixed_val_indices(
    full_len: int,
    train_size: int,
    val_size: int,
    split_seed: int = 42,
    fold: int = 0,
) -> tuple[list[int], list[int]]:
    """Nested train subsets against one fixed validation set.

    A single permutation of the fold train pool (seeded by ``split_seed``)
    defines the validation indices first; the train subset is the next
    ``train_size`` entries.  Larger ``train_size`` therefore strictly
    contains smaller ones and every scaling point is scored on the exact
    same validation structures, which is what makes the data-scaling curve
    (and the data-multiplier estimate) comparable across N.
    """
    if train_size <= 0 or val_size <= 0:
        raise ValueError("train_size and val_size must be positive")
    if train_size + val_size > full_len:
        raise ValueError(
            f"train_size+val_size={train_size + val_size} exceeds pool {full_len}"
        )
    rng = np.random.RandomState(int(split_seed) + int(fold) * 100003)
    perm = rng.permutation(full_len)
    val_idx = [int(i) for i in perm[:val_size]]
    train_idx = [int(i) for i in perm[val_size : val_size + train_size]]
    return train_idx, val_idx


def compute_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    compositions: Sequence[Mapping[str, float]] | None = None,
) -> dict:
    """MAE plus reference-error diagnostics (bias, Pearson, composition R2).

    ``bias`` is mean(y_pred - y_true).  ``per_element_bias`` averages the
    signed error over structures containing each element.
    ``residual_composition_r2`` is the R2 of regressing the signed residual
    on composition fractions: near 1 means the error is still explained by
    composition (reference error not removed), near 0 means it is not.
    """
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have the same length")
    mask = np.isfinite(yt) & np.isfinite(yp)
    out: dict = {
        "n": int(mask.sum()),
        "nan_count": int((~np.isfinite(yp)).sum()),
        "mae": None,
        "rmse": None,
        "bias": None,
        "pearson": None,
        "per_element_bias": {},
        "residual_composition_r2": None,
    }
    if not np.any(mask):
        return out
    resid = yp[mask] - yt[mask]
    out["mae"] = float(np.mean(np.abs(resid)))
    out["rmse"] = float(np.sqrt(np.mean(resid**2)))
    out["bias"] = float(np.mean(resid))
    if np.std(yt[mask]) > 0 and np.std(yp[mask]) > 0:
        out["pearson"] = float(np.corrcoef(yt[mask], yp[mask])[0, 1])
    if compositions is not None:
        comps = [c for c, keep in zip(compositions, mask) if keep]
        elements = sorted({el for c in comps for el in c})
        per_element: dict[str, dict] = {}
        for el in elements:
            rows = [i for i, c in enumerate(comps) if el in c]
            per_element[el] = {
                "bias": float(np.mean(resid[rows])),
                "count": int(len(rows)),
            }
        out["per_element_bias"] = per_element
        if elements and len(resid) > len(elements):
            index = {el: i for i, el in enumerate(elements)}
            matrix = np.zeros((len(comps), len(elements)), dtype=float)
            for row, comp in enumerate(comps):
                for el, frac in comp.items():
                    matrix[row, index[el]] = float(frac)
            coef, *_ = np.linalg.lstsq(matrix, resid, rcond=None)
            fitted = matrix @ coef
            ss_res = float(np.sum((resid - fitted) ** 2))
            ss_tot = float(np.sum((resid - np.mean(resid)) ** 2))
            if ss_tot > 0:
                out["residual_composition_r2"] = float(1.0 - ss_res / ss_tot)
    return out

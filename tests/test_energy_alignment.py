#!/usr/bin/env python3
"""Unit tests for energy alignment + fraction/record protocol.

Run with either:
    python -m pytest tests/test_energy_alignment.py
    python tests/test_energy_alignment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from energy_alignment import (  # noqa: E402
    composition_matrix,
    compute_metrics,
    fit_alignment,
    nested_fixed_val_indices,
    record_eligibility,
    resolve_fractions,
    strict_skip_violation,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_scaling import data_multiplier  # noqa: E402


def test_scalar_offset_recovers_constant():
    comps = [{"Fe": 1.0}, {"Fe": 0.5, "O": 0.5}, {"O": 1.0}]
    residuals = [4.8, 4.8, 4.8]
    model = fit_alignment("scalar", comps, residuals)
    assert abs(model.scalar_offset - 4.8) < 1e-12
    assert np.allclose(model.correction(comps), 4.8)
    assert model.fit_residual_mae_after < 1e-12


def test_atomref_recovers_element_references():
    # True correction: Fe -> 3.0, O -> 5.0 (per atom, fraction-weighted).
    comps = [
        {"Fe": 1.0},
        {"O": 1.0},
        {"Fe": 0.5, "O": 0.5},
        {"Fe": 0.25, "O": 0.75},
        {"Fe": 0.75, "O": 0.25},
    ]
    residuals = [3.0, 5.0, 4.0, 4.5, 3.5]
    model = fit_alignment("atomref", comps, residuals, ridge=1e-9)
    coef = dict(zip(model.elements, model.coefficients))
    assert abs(coef["Fe"] - 3.0) < 1e-6
    assert abs(coef["O"] - 5.0) < 1e-6
    assert model.fit_residual_mae_after < 1e-6
    # Unseen element contributes nothing rather than crashing.
    assert model.correction([{"Li": 1.0}])[0] == 0.0


def test_none_and_composition_head_have_no_correction():
    comps = [{"Fe": 1.0}]
    for mode in ("none", "composition_head"):
        model = fit_alignment(mode, comps, [4.8])
        assert model.correction(comps)[0] == 0.0


def test_fit_rejects_nan_residuals():
    try:
        fit_alignment("scalar", [{"Fe": 1.0}], [float("nan")])
    except ValueError:
        return
    raise AssertionError("expected ValueError for NaN residuals")


def test_resolve_fractions_single_application():
    out = resolve_fractions({"data_fraction": 0.05})
    assert out["data_fraction"] == 0.05
    assert out["test_fraction"] == 1.0  # test is never subsampled by default
    assert out["val_ratio"] == 0.1


def test_resolve_fractions_legacy_keys():
    # Legacy train_fraction alone still works as the single selection.
    out = resolve_fractions({"train_fraction": 0.1, "val_fraction": 0.1})
    assert out["data_fraction"] == 0.1
    assert out["ignored_legacy_keys"] == ["val_fraction"]
    # data_fraction wins; legacy keys are reported as ignored, not applied.
    out = resolve_fractions(
        {"data_fraction": 0.05, "train_fraction": 0.05, "val_fraction": 0.05}
    )
    assert out["data_fraction"] == 0.05
    assert set(out["ignored_legacy_keys"]) == {"train_fraction", "val_fraction"}


def test_record_eligibility():
    ok, reason = record_eligibility(
        record_mode="auto", test_fraction=1.0, skipped_test=0,
        nan_count=0, n_preds=26550, full_test_len=26550,
    )
    assert ok and reason is None
    # Smoke test subsampling must never be recorded.
    ok, reason = record_eligibility(
        record_mode="auto", test_fraction=0.1, skipped_test=0,
        nan_count=0, n_preds=2655, full_test_len=26550,
    )
    assert not ok and "test_fraction" in reason
    # NaN predictions block recording.
    ok, reason = record_eligibility(
        record_mode="auto", test_fraction=1.0, skipped_test=0,
        nan_count=3, n_preds=26550, full_test_len=26550,
    )
    assert not ok and "nan" in reason
    # Explicit never (fold-0 ablation runs).
    ok, _ = record_eligibility(
        record_mode="never", test_fraction=1.0, skipped_test=0,
        nan_count=0, n_preds=26550, full_test_len=26550,
    )
    assert not ok


def test_strict_skip_violation_skip_test_eval():
    # Validation-only run: test set never cached, so the whole fold test
    # (26551 rows) counts as skipped and must not be a strict failure.
    assert strict_skip_violation(
        skipped_train=0, skipped_test=26551, skip_test_eval=True
    ) is None
    # Train/val skips stay strict even when test eval is skipped.
    v = strict_skip_violation(
        skipped_train=3, skipped_test=26551, skip_test_eval=True
    )
    assert v is not None and "skipped_train=3" in v and "skipped_test" not in v
    # When test is evaluated, test skips stay strict.
    v = strict_skip_violation(
        skipped_train=0, skipped_test=1, skip_test_eval=False
    )
    assert v is not None and "skipped_test=1" in v
    assert strict_skip_violation(
        skipped_train=0, skipped_test=0, skip_test_eval=False
    ) is None


def test_shuffled_atomref_is_negative_control():
    comps = [{"Fe": 1.0}, {"O": 1.0}, {"Fe": 0.5, "O": 0.5},
             {"Fe": 0.25, "O": 0.75}, {"Fe": 0.75, "O": 0.25}]
    residuals = [3.0, 5.0, 4.0, 4.5, 3.5]
    plain = fit_alignment("atomref", comps, residuals, ridge=1e-9)
    shuffled = fit_alignment("shuffled_atomref", comps, residuals, ridge=1e-9)
    # Same coefficient multiset, assigned to the wrong elements.
    assert sorted(shuffled.coefficients) == sorted(plain.coefficients)
    assert shuffled.coefficients != plain.coefficients
    assert shuffled.fit_residual_mae_after > plain.fit_residual_mae_after
    assert shuffled.shuffle_seed is not None


def test_nested_fixed_val_indices():
    tr_small, val_small = nested_fixed_val_indices(10000, 100, 500, split_seed=42)
    tr_big, val_big = nested_fixed_val_indices(10000, 1000, 500, split_seed=42)
    assert val_small == val_big  # same validation set at every N
    assert set(tr_small) < set(tr_big)  # nested train subsets
    assert not set(tr_big) & set(val_big)
    try:
        nested_fixed_val_indices(1000, 900, 200)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when train+val exceeds pool")

    # Boundary: exact fit (train+val == pool) must pass; one over must fail.
    # Regression: fold-0 pool is 106201, so full train is 101201 + val 5000.
    tr_full, val_full = nested_fixed_val_indices(106201, 101201, 5000, split_seed=42)
    assert len(tr_full) == 101201 and len(val_full) == 5000
    assert not set(tr_full) & set(val_full)
    try:
        nested_fixed_val_indices(106201, 101202, 5000, split_seed=42)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when train+val is pool+1")


def test_compute_metrics_reference_diagnostics():
    comps = [{"Fe": 1.0}, {"O": 1.0}] * 10
    y_true = [0.0, 0.0] * 10
    # Pure reference error: prediction offset depends only on composition.
    y_pred = [3.0, 5.0] * 10
    m = compute_metrics(y_true, y_pred, comps)
    assert abs(m["mae"] - 4.0) < 1e-12
    assert abs(m["bias"] - 4.0) < 1e-12
    assert m["per_element_bias"]["Fe"]["bias"] == 3.0
    assert m["per_element_bias"]["O"]["count"] == 10
    assert m["residual_composition_r2"] > 0.999
    perfect = compute_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0],
                              [{"Fe": 1.0}] * 3)
    assert perfect["mae"] == 0.0 and abs(perfect["pearson"] - 1.0) < 1e-12


def test_data_multiplier_measured_range_only():
    curve = [(100, 1.0), (1000, 0.5), (5000, 0.25), (20000, 0.2)]
    mult, lower = data_multiplier(curve, 100, 0.5)
    assert not lower and abs(mult - 10.0) < 1e-9
    # Better than every measured unaligned point: lower bound, no extrapolation.
    mult, lower = data_multiplier(curve, 1000, 0.1)
    assert lower and abs(mult - 20.0) < 1e-9
    mult, lower = data_multiplier(curve, 100, 2.0)
    assert mult is None


def test_composition_matrix_fixed_elements():
    train = [{"Fe": 0.5, "O": 0.5}, {"Fe": 1.0}]
    matrix, elements = composition_matrix(train)
    assert elements == ["Fe", "O"]
    assert matrix.tolist() == [[0.5, 0.5], [1.0, 0.0]]
    # Validation compositions reuse the train element set; unseen elements
    # are ignored instead of extending the feature space.
    val, val_elements = composition_matrix([{"O": 0.5, "Xe": 0.5}], elements)
    assert val_elements == elements
    assert val.tolist() == [[0.0, 0.5]]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")

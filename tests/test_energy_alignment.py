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
    fit_alignment,
    record_eligibility,
    resolve_fractions,
)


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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")

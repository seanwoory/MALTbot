#!/usr/bin/env python3
"""MACE adapter tests: cache, pooling, failure accounting, heads, configs.

Runs without mace-torch/torch: the extractor is faked.  The real extractor
is exercised only by the Colab smoke gate.
"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from mace_descriptors import (  # noqa: E402
    DEFAULT_HEAD,
    DescriptorCache,
    extract_with_cache,
    make_mace_extractor,
    mean_pool,
)
from run_mace_descriptor import MLPHead, RidgeHead, train_head  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def test_mean_pool_and_rejects_bad():
    assert np.allclose(mean_pool(np.array([[1.0, 3.0], [3.0, 5.0]])), [2.0, 4.0])
    for bad in (np.zeros((0, 2)), np.array([[np.nan, 1.0]]), np.zeros(3)):
        try:
            mean_pool(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("mean_pool accepted bad input")


def test_cache_roundtrip_and_reuse(tmp_path=None):
    import tempfile
    root = Path(tmp_path or tempfile.mkdtemp())
    cache = DescriptorCache(root / "c.npz")
    calls = []

    def fake(structure):
        calls.append(structure)
        return np.array([float(structure), 1.0]), -float(structure)

    desc, energy, failed = extract_with_cache([1, 2], ["a", "b"], cache, fake)
    assert failed == [] and desc.shape == (2, 2) and energy.tolist() == [-1.0, -2.0]
    # Second run hits the cache: extractor must not be called again.
    cache2 = DescriptorCache(root / "c.npz")
    desc2, _, failed2 = extract_with_cache([1, 2], ["a", "b"], cache2, fake)
    assert failed2 == [] and np.allclose(desc, desc2) and len(calls) == 2


def test_extraction_failures_counted_not_dropped():
    import tempfile
    cache = DescriptorCache(Path(tempfile.mkdtemp()) / "c.npz")

    def flaky(structure):
        if structure == "bad":
            raise RuntimeError("boom")
        return np.array([1.0, 2.0]), -1.0

    desc, energy, failed = extract_with_cache(
        ["ok", "bad"], ["id-ok", "id-bad"], cache, flaky)
    assert failed == ["id-bad"]
    assert np.isfinite(desc[0]).all() and np.isnan(desc[1]).all()
    assert np.isnan(energy[1])


def test_unknown_head_fails_loudly():
    assert DEFAULT_HEAD == "mp_pbe_refit_add"  # no plain 'mp_pbe' head exists
    try:
        make_mace_extractor(head="mp_pbe")
    except ValueError as e:
        assert "mp_pbe_refit_add" in str(e)
    else:
        raise AssertionError("unknown head accepted")


def test_ridge_head_recovers_linear():
    rng = np.random.RandomState(0)
    x = rng.randn(200, 5)
    y = x @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 0.7
    head = RidgeHead(alpha=1e-6).fit(x, y)
    assert np.mean(np.abs(head.predict(x) - y)) < 1e-3


def test_mlp_head_learns_and_early_stops():
    rng = np.random.RandomState(1)
    x = rng.randn(400, 4)
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1]
    head, info = train_head("mlp", x[:300], y[:300], x[300:], y[300:],
                            {"head_hidden": 32, "head_epochs": 60,
                             "early_stopping_patience": 10}, seed=42)
    mae = np.mean(np.abs(head.predict(x[300:]) - y[300:]))
    assert mae < 0.35, mae
    assert info["head_type"] == "mlp" and info["best_epoch"] >= 1


def test_configs_match_chgnet_protocol():
    for n in (1000, 5000):
        cfg = yaml.safe_load(
            (REPO / f"configs/experiments/mace_atomref_fold0_n{n}.yaml").read_text())
        assert cfg["runner"] == "mace_descriptor" and cfg["enabled"] is True
        p = cfg["params"]
        assert p["train_pool_size"] == n and p["fixed_val_size"] == 5000
        assert p["split_seed"] == 42 and p["skip_test_eval"] is True
        assert p["alignment_mode"] == "atomref" and p["strict_failures"] is True
        assert p["mace_head"] == "mp_pbe_refit_add"
    perf = yaml.safe_load(
        (REPO / "configs/experiments/perf_mace_mh1_descriptor_full.yaml").read_text())
    assert perf["runner"] == "mace_descriptor" and perf["enabled"] is False
    assert perf["params"]["train_pool_size"] + perf["params"]["fixed_val_size"] == 106201


def test_runner_registered_and_backbone_gate():
    src = (REPO / "scripts/run_experiment.py").read_text()
    assert '"mace_descriptor"' in src and "run_mace_descriptor.py" in src
    bb = (REPO / "scripts/backbones.py").read_text()
    # implemented stays False until the Colab smoke gate passes.
    assert '"implemented": False' in bb and "mp_pbe_refit_add" in bb


if __name__ == "__main__":
    test_mean_pool_and_rejects_bad()
    test_cache_roundtrip_and_reuse()
    test_extraction_failures_counted_not_dropped()
    test_unknown_head_fails_loudly()
    test_ridge_head_recovers_linear()
    test_mlp_head_learns_and_early_stops()
    test_configs_match_chgnet_protocol()
    test_runner_registered_and_backbone_gate()
    print("PASS test_mace_adapter")


def test_mlp_head_initial_output_is_zero():
    """Zero-init output layer: head predicts exactly 0 residual at init,
    for any input, so training starts from the aligned backbone energy."""
    head = MLPHead(hidden=32, seed=42)
    params = head._init(dim=16)
    w1, b1, w2, b2 = params
    assert np.all(w2 == 0.0) and np.all(b2 == 0.0)
    rng = np.random.RandomState(0)
    for scale in (0.01, 1.0, 100.0):
        x = rng.randn(64, 16) * scale
        pred, _ = MLPHead._forward(params, x)
        assert np.all(pred == 0.0), f"nonzero initial output at scale {scale}"
    # Hidden layer must still be randomly initialized (not degenerate).
    assert np.any(w1 != 0.0)

#!/usr/bin/env python3
"""Final-test runner tests: frozen-config refusal and the val gate.

No GPU/MACE needed: only the pure gate/config logic is exercised.
The test set itself is never touched here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_mace_final_test import (  # noqa: E402
    DOWNGRADE_TEST_MAE,
    downgrade_required,
    load_frozen_configs,
    val_gate,
)

REPO = Path(__file__).resolve().parent.parent


def test_frozen_configs_load():
    configs = load_frozen_configs(REPO / "configs" / "experiments")
    assert sorted(configs) == [42, 43, 44]
    for cfg in configs.values():
        assert cfg["params"]["skip_test_eval"] is True
        assert cfg["params"]["train_pool_size"] == 101201


def test_frozen_config_deviation_refused(tmp_path=None):
    import shutil
    import tempfile

    import yaml

    root = Path(tmp_path or tempfile.mkdtemp())
    src = REPO / "configs" / "experiments"
    for name in (
        "perf_mace_atomref_fold0_full.yaml",
        "perf_mace_atomref_fold0_full_seed43.yaml",
        "perf_mace_atomref_fold0_full_seed44.yaml",
    ):
        shutil.copy(src / name, root / name)
    cfg = yaml.safe_load((root / "perf_mace_atomref_fold0_full.yaml").read_text())
    cfg["params"]["head_lr"] = 2.0e-3  # retune attempt must be refused
    (root / "perf_mace_atomref_fold0_full.yaml").write_text(yaml.safe_dump(cfg))
    try:
        load_frozen_configs(root)
    except ValueError:
        pass
    else:
        raise AssertionError("deviating config was accepted")


def test_val_gate_pass_and_fail():
    # Frozen values themselves pass.
    gate = val_gate([0.014972, 0.014802, 0.015213], 0.014230)
    assert gate["passed"], gate
    # Mean outside +2% fails even if ensemble is exact.
    gate = val_gate([0.016, 0.016, 0.016], 0.014230)
    assert not gate["passed"] and not gate["mean_within_tol"]
    # Ensemble outside -2% fails even if mean is exact.
    gate = val_gate([0.014996] * 3, 0.0139)
    assert not gate["passed"] and not gate["ensemble_within_tol"]
    # Boundary: exactly +2% on both passes.
    gate = val_gate([0.014996 * 1.02] * 3, 0.014230 * 1.02)
    assert gate["passed"], gate


def test_downgrade_rule():
    assert DOWNGRADE_TEST_MAE == 0.017076
    assert not downgrade_required(0.017076)
    assert downgrade_required(0.017077)
    assert not downgrade_required(0.014230)


if __name__ == "__main__":
    test_frozen_configs_load()
    test_frozen_config_deviation_refused()
    test_val_gate_pass_and_fail()
    test_downgrade_rule()
    print("test_mace_final_test: all passed")

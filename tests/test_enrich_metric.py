"""Regression tests for run_experiment.enrich_metric.

Bug (2026-12-15): the MACE descriptor runner writes headline fields at
top level (metric_value/metric_name) with task as a plain string.
enrich_metric only read raw["metrics"]["metric_value"] and then crashed
on (raw["task"] or {}).get(...) for a string task; the caller's broad
except swallowed it, leaving metric/metric_value null in results.json
even though validation MAE was computed (MACE N=5000 run).
"""
import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location(
        "run_experiment", SCRIPTS / "run_experiment.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_experiment"] = mod
    spec.loader.exec_module(mod)
    return mod


def _payload():
    return {
        "status": "success",
        "metric": None,
        "metric_name": "MAE",
        "metric_value": None,
        "metric_unit": "eV/atom",
        "fold_scores": None,
        "mean": None,
        "std": None,
        "task": {"name": "matbench_mp_e_form"},
    }


def test_mace_style_top_level_metric():
    mod = _load()
    payload = _payload()
    raw = {
        "status": "success",
        "task": "matbench_mp_e_form",  # plain string, not dict
        "metric_name": "validation_MAE",
        "metric_split": "validation",
        "metric_value": 0.020552,
        "best_val_mae": 0.020552,
        "val_metrics": {"mae": 0.020552},
    }
    mod.enrich_metric(payload, raw, "Fold 0 validation MAE: 0.020552 (test skipped)")
    assert payload["metric_value"] == 0.020552
    assert payload["metric"] == 0.020552
    assert payload["metric_name"] == "validation_MAE"
    assert payload["metric_split"] == "validation"


def test_nested_metrics_still_work():
    mod = _load()
    payload = _payload()
    raw = {"metrics": {"metric_name": "MAE", "metric_value": 0.0262,
                       "fold_scores": [0.0262], "mean": 0.0262, "std": 0.0},
           "task": {"name": "matbench_mp_e_form", "scores": {"fold_mae": [0.0262]}}}
    mod.enrich_metric(payload, raw, "")
    assert payload["metric"] == 0.0262


def test_marker_fallback_still_works():
    mod = _load()
    payload = _payload()
    mod.enrich_metric(payload, {"task": "matbench_mp_e_form"},
                      "FINAL_METRIC_MAE=0.0319")
    assert payload["metric"] == 0.0319


if __name__ == "__main__":
    test_mace_style_top_level_metric()
    test_nested_metrics_still_work()
    test_marker_fallback_still_works()
    print("all enrich_metric tests passed")

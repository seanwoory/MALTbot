#!/usr/bin/env python3
"""Single final test evaluation under the 2026-12-28 config freeze.

Implements docs/config_freeze_final_test_2026-12-28.md exactly:
  1. Retrain the three frozen perf_mace_atomref_fold0_full heads
     (seeds 42/43/44, identical configs; head weights were not persisted).
  2. Validation reproduction gate: three-seed mean val MAE and ensemble
     val MAE must each be within +/-2% of the frozen values
     (0.014996 / 0.014230).  If the gate fails, the test set is never
     loaded and the run ends with status="val_gate_failed".
  3. Only after the gate passes: extract fold-0 test descriptors
     (26,551 structures, strict failures) and evaluate the three-seed
     ensemble once.  No config/seed/ensemble reselection afterwards.
  4. Pre-registered downgrade rule: test ensemble MAE > 0.017076
     (val ensemble +20%) sets claim_downgrade=true.

This is the only runner allowed to touch test, and only through this
gate.  run_mace_descriptor.py stays validation-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from energy_alignment import (
    composition_fractions,
    compute_metrics,
    fit_alignment,
    nested_fixed_val_indices,
)
from mace_descriptors import DescriptorCache, extract_with_cache, make_mace_extractor
from matbench_data import MatbenchBenchmark
from run_mace_descriptor import train_head

FROZEN_VAL_MEAN_MAE = 0.014996
FROZEN_VAL_ENSEMBLE_MAE = 0.014230
VAL_GATE_REL_TOL = 0.02
DOWNGRADE_TEST_MAE = 0.017076  # frozen val ensemble + 20%
EXPECTED_SEEDS = (42, 43, 44)
EXPECTED_TEST_N = 26551

# Every parameter that defines the frozen predictor.  A config that
# differs in any of these is not the frozen model and must not run.
FROZEN_PARAMS = {
    "backbone": "mace_mh1",
    "mace_model": "mh-1",
    "mace_head": "mp_pbe_refit_add",
    "head_type": "mlp",
    "head_hidden": 256,
    "head_epochs": 200,
    "head_lr": 1.0e-3,
    "head_weight_decay": 1.0e-4,
    "head_batch_size": 256,
    "freeze_backbone": True,
    "train_pool_size": 101201,
    "fixed_val_size": 5000,
    "split_seed": 42,
    "alignment_mode": "atomref",
    "alignment_ridge": 1.0e-6,
    "strict_failures": True,
    "max_nan_ratio": 0.0,
    "skip_test_eval": True,  # frozen configs stay validation-only on disk
    "early_stopping_patience": 20,
}
CONFIG_FILES = {
    42: "perf_mace_atomref_fold0_full.yaml",
    43: "perf_mace_atomref_fold0_full_seed43.yaml",
    44: "perf_mace_atomref_fold0_full_seed44.yaml",
}


def load_frozen_configs(config_dir: Path) -> dict[int, dict]:
    """Load the three frozen configs, refusing any deviation."""
    configs: dict[int, dict] = {}
    for seed, filename in CONFIG_FILES.items():
        cfg = yaml.safe_load((config_dir / filename).read_text(encoding="utf-8"))
        if int(cfg.get("seed", -1)) != seed:
            raise ValueError(f"{filename}: seed {cfg.get('seed')} != {seed}")
        if cfg.get("task", {}).get("name") != "matbench_mp_e_form":
            raise ValueError(f"{filename}: unexpected task {cfg.get('task')}")
        folds = cfg.get("task", {}).get("folds")
        if folds != ["fold_0"]:
            raise ValueError(f"{filename}: folds {folds} != ['fold_0']")
        params = cfg.get("params", {})
        for key, expected in FROZEN_PARAMS.items():
            if params.get(key) != expected:
                raise ValueError(
                    f"{filename}: frozen param {key}={params.get(key)!r} "
                    f"!= {expected!r}; refusing to run a non-frozen config"
                )
        configs[seed] = cfg
    return configs


def val_gate(val_maes: list[float], ensemble_val_mae: float) -> dict:
    """Pre-registered +/-2% reproduction gate (freeze doc step 2)."""
    mean_mae = float(np.mean(val_maes))
    mean_ok = abs(mean_mae - FROZEN_VAL_MEAN_MAE) <= VAL_GATE_REL_TOL * FROZEN_VAL_MEAN_MAE
    ens_ok = (
        abs(ensemble_val_mae - FROZEN_VAL_ENSEMBLE_MAE)
        <= VAL_GATE_REL_TOL * FROZEN_VAL_ENSEMBLE_MAE
    )
    return {
        "val_maes": [float(v) for v in val_maes],
        "val_mean_mae": mean_mae,
        "val_ensemble_mae": float(ensemble_val_mae),
        "frozen_val_mean_mae": FROZEN_VAL_MEAN_MAE,
        "frozen_val_ensemble_mae": FROZEN_VAL_ENSEMBLE_MAE,
        "rel_tol": VAL_GATE_REL_TOL,
        "mean_within_tol": bool(mean_ok),
        "ensemble_within_tol": bool(ens_ok),
        "passed": bool(mean_ok and ens_ok),
    }


def downgrade_required(test_ensemble_mae: float) -> bool:
    return float(test_ensemble_mae) > DOWNGRADE_TEST_MAE


def _write_preds(path: Path, y_true, preds_by_seed: dict[int, np.ndarray]) -> None:
    seeds = sorted(preds_by_seed)
    ensemble = np.mean([preds_by_seed[s] for s in seeds], axis=0)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "y_true"] + [f"y_pred_seed{s}" for s in seeds]
                   + ["y_pred_ensemble"])
        for pos, yt in enumerate(np.asarray(y_true, dtype=float).tolist()):
            w.writerow([pos, yt]
                       + [float(preds_by_seed[s][pos]) for s in seeds]
                       + [float(ensemble[pos])])


def _extract_strict(structures, sample_ids, cache, extractor, label):
    descriptors, energies, failed = extract_with_cache(
        structures, sample_ids, cache, extractor
    )
    print(f"[{label}] n={len(structures)} dim={descriptors.shape[1]} "
          f"failed={len(failed)}", flush=True)
    if failed:
        raise RuntimeError(
            f"strict_failures: {label} descriptor extraction failed for "
            f"{len(failed)} structures, e.g. {failed[:5]}; partial "
            f"evaluation is forbidden"
        )
    if not (np.isfinite(descriptors).all() and np.isfinite(energies).all()):
        raise RuntimeError(f"strict_failures: non-finite {label} descriptors/energies")
    return descriptors, energies


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/experiments")
    ap.add_argument("--output-dir", default="results/final_test/fold0")
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()

    configs = load_frozen_configs(Path(args.config_dir))
    params = configs[42]["params"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("FROZEN_CONFIG_OK seeds=42,43,44", flush=True)

    task = MatbenchBenchmark(subset=["matbench_mp_e_form"], autoload=False).tasks[0]
    task.load()
    tr_x, tr_y_raw = task.get_train_and_val_data(0)
    tr_x, tr_y = list(tr_x), [float(v) for v in tr_y_raw]
    ids = [str(i) for i in getattr(tr_y_raw, "index", range(len(tr_y)))]

    inner_idx, val_idx = nested_fixed_val_indices(
        len(tr_y), params["train_pool_size"], params["fixed_val_size"],
        split_seed=params["split_seed"], fold=0,
    )
    selected = inner_idx + val_idx
    n_inner = len(inner_idx)
    structures = [tr_x[i] for i in selected]
    targets = np.array([tr_y[i] for i in selected], dtype=float)
    sample_ids = [ids[i] for i in selected]
    compositions = [composition_fractions(s) for s in structures]

    cache_root = Path(
        args.cache_root
        or os.getenv("MALTBOT_MACE_CACHE_ROOT")
        or "data/mace_descriptor_cache"
    )
    cache = DescriptorCache(
        cache_root / "matbench_mp_e_form_mh-1_mp_pbe_refit_add.npz"
    )
    print(f"[cache] {cache.path} entries={len(cache)}", flush=True)
    extractor = make_mace_extractor(
        model=params["mace_model"], head=params["mace_head"], device=args.device
    )

    descriptors, energies = _extract_strict(
        structures, sample_ids, cache, extractor, "train+val"
    )
    desc_tr, desc_val = descriptors[:n_inner], descriptors[n_inner:]
    e_tr, e_val = energies[:n_inner], energies[n_inner:]
    y_tr, y_val = targets[:n_inner], targets[n_inner:]
    comp_tr, comp_val = compositions[:n_inner], compositions[n_inner:]

    # AtomRef on inner-train residuals only (identical for all seeds).
    alignment = fit_alignment(
        "atomref", comp_tr, y_tr - e_tr, ridge=params["alignment_ridge"]
    )
    resid_tr = y_tr - e_tr - alignment.correction(comp_tr)
    mean, std = desc_tr.mean(axis=0), desc_tr.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    x_tr = (desc_tr - mean) / std
    x_val = (desc_val - mean) / std
    resid_val = y_val - e_val - alignment.correction(comp_val)

    heads, val_preds, val_metrics = {}, {}, {}
    for seed in EXPECTED_SEEDS:
        head, head_info = train_head(
            "mlp", x_tr, resid_tr, x_val, resid_val, configs[seed]["params"], seed
        )
        heads[seed] = head
        val_preds[seed] = e_val + alignment.correction(comp_val) + head.predict(x_val)
        val_metrics[seed] = compute_metrics(y_val, val_preds[seed], comp_val)
        print(f"seed{seed} val MAE {val_metrics[seed]['mae']:.6f} "
              f"best_epoch={head_info.get('best_epoch')}", flush=True)

    ensemble_val = np.mean([val_preds[s] for s in EXPECTED_SEEDS], axis=0)
    ensemble_val_metrics = compute_metrics(y_val, ensemble_val, comp_val)
    gate = val_gate(
        [val_metrics[s]["mae"] for s in EXPECTED_SEEDS],
        ensemble_val_metrics["mae"],
    )
    print(f"VAL_GATE {json.dumps(gate)}", flush=True)
    _write_preds(out_dir / "preds_val_fold_0.csv", y_val, val_preds)
    (out_dir / "split_fold_0.json").write_text(json.dumps({
        "fold": 0, "split_seed": params["split_seed"],
        "full_train_len": len(tr_y),
        "train_pool_size": params["train_pool_size"],
        "fixed_val_size": params["fixed_val_size"],
        "selected_train_indices": selected, "fixed_val_indices": val_idx,
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")

    payload = {
        "status": "val_gate_failed" if not gate["passed"] else "gate_passed",
        "task": "matbench_mp_e_form",
        "fold": 0,
        "freeze_doc": "docs/config_freeze_final_test_2026-12-28.md",
        "seeds": list(EXPECTED_SEEDS),
        "val_gate": gate,
        "val_metrics_by_seed": {str(s): val_metrics[s] for s in EXPECTED_SEEDS},
        "val_ensemble_metrics": ensemble_val_metrics,
        "alignment": alignment.to_dict(),
        "test_evaluated": False,
        "wall_time_sec": round(time.perf_counter() - t0, 3),
    }
    if not gate["passed"]:
        # Test is never loaded on this path.
        (out_dir / "results.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print("VAL_GATE_FAILED test untouched; diagnose before any test contact",
              flush=True)
        return 2

    # --- single final test evaluation (gate passed) ---
    te_x, te_y_raw = task.get_test_data(0, include_target=True)
    te_x = list(te_x)
    y_test = np.array([float(v) for v in te_y_raw], dtype=float)
    test_ids = [str(i) for i in getattr(te_y_raw, "index", range(len(y_test)))]
    if len(y_test) != EXPECTED_TEST_N:
        raise RuntimeError(
            f"fold0 test n={len(y_test)} != expected {EXPECTED_TEST_N}; aborting"
        )
    if set(test_ids) & set(sample_ids):
        raise RuntimeError("test ids overlap train+val ids; aborting")
    comp_test = [composition_fractions(s) for s in te_x]
    desc_test, e_test = _extract_strict(
        te_x, test_ids, cache, extractor, "test"
    )
    x_test = (desc_test - mean) / std
    correction_test = alignment.correction(comp_test)
    test_preds = {
        s: e_test + correction_test + heads[s].predict(x_test)
        for s in EXPECTED_SEEDS
    }
    ensemble_test = np.mean([test_preds[s] for s in EXPECTED_SEEDS], axis=0)
    test_metrics = {s: compute_metrics(y_test, test_preds[s], comp_test)
                    for s in EXPECTED_SEEDS}
    ensemble_test_metrics = compute_metrics(y_test, ensemble_test, comp_test)
    _write_preds(out_dir / "preds_test_fold_0.csv", y_test, test_preds)
    for seed in EXPECTED_SEEDS:
        np.savez(
            out_dir / f"head_seed{seed}.npz",
            **{f"param_{i}": p for i, p in enumerate(heads[seed]._params)},
            descriptor_mean=mean, descriptor_std=std,
        )

    payload.update({
        "status": "success",
        "test_evaluated": True,
        "n_test": int(len(y_test)),
        "test_metrics_by_seed": {str(s): test_metrics[s] for s in EXPECTED_SEEDS},
        "test_ensemble_metrics": ensemble_test_metrics,
        "metric_name": "test_MAE_ensemble",
        "metric_split": "test",
        "metric_value": ensemble_test_metrics["mae"],
        "downgrade_threshold_test_mae": DOWNGRADE_TEST_MAE,
        "claim_downgrade": downgrade_required(ensemble_test_metrics["mae"]),
        "headline_note": (
            "overlap-conditional (99.24% of val compositions in MPtrj); "
            "no leaderboard-rank claim"
        ),
        "wall_time_sec": round(time.perf_counter() - t0, 3),
    })
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"FINAL_TEST ensemble MAE {ensemble_test_metrics['mae']:.6f} "
          f"bias {ensemble_test_metrics['bias']:.6f} "
          f"pearson {ensemble_test_metrics['pearson']:.6f} "
          f"claim_downgrade={payload['claim_downgrade']}", flush=True)
    print(f"Wrote: {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Official Matbench fold-1 replication under the frozen fold-0 config.

Implements the 2026-12-29 fold-1 pre-registration draft
(hidden_files/fold1_preregistration_draft_2026-12-29.md) exactly:

  1. Frozen config: the three perf_mace_atomref_fold0_full{,_seed43,
     _seed44}.yaml configs are verified against the same FROZEN_PARAMS
     as run_mace_final_test.py.  The config files themselves still say
     task.folds == ["fold_0"] (that is what was frozen and is verified
     as-is); this runner is the one place that explicitly substitutes
     the official fold-1 split.  No hyperparameter, seed, alignment, or
     head change is permitted -- a deviating config is refused.
  2. Fold-1 pool split: nested_fixed_val_indices(len(pool), 101201,
     5000, split_seed=42, fold=1) -> inner train / fixed val.  The
     fold argument enters the RNG seed (split_seed + fold*100003), so
     the fold-1 inner split is drawn by the same nested procedure as
     fold 0 but is not the fold-0 split.
  3. Controls first, at N=5,000: the first 5,000 entries of the inner
     train index list (nested subset -- identical to calling
     nested_fixed_val_indices with train_size=5000, same val) train
     atomref vs none heads, seeds 42/43/44 each, scored on the same
     fixed val 5,000.  Alignment coefficients are fit on the N=5,000
     control subset residuals only ("none" = no correction), and
     descriptor standardisation uses that subset's statistics.
  4. Main line: full inner train (101,201), atomref fit on inner-train
     residuals only, seeds 42/43/44, val scoring, seed ensemble.
  5. Validation results (controls + main) are written to results.json
     BEFORE the fold-1 test set is loaded.  Only then is the test set
     evaluated exactly once (ensemble + per-seed).  Expected test
     n=26,551; any other count, any test/pool id overlap, or any
     strict descriptor-extraction failure aborts with no partial
     evaluation.  A rerun that finds test_evaluated=true in an
     existing results.json is refused.
  6. Pre-registered judgment (no re-selection, no second test
     evaluation, whatever the outcome):
       ratio = none_mean_mae / atomref_mean_mae   (N=5,000, 3 seeds)
       replication_supported iff ratio >= 2.77 AND fold-1 test
       ensemble MAE <= 0.016306 (fold-0 test 0.013588 + 20%).
     Each leg's pass/fail and any claim-downgrade reason are recorded
     in results.json.  Overlap-conditional framing applies to fold 1
     exactly as to fold 0; no leaderboard-rank claim.

Heavy dependencies (energy_alignment, mace_descriptors, matbench_data,
run_mace_descriptor) are imported inside main() so the pure
config/judgment logic below is unit-testable without MACE/GPU.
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

FOLD = 1
EXPECTED_SEEDS = (42, 43, 44)
EXPECTED_TEST_N = 26551
CONTROL_N = 5000
CONTROL_MODES = ("atomref", "none")

# Pre-registered judgment thresholds (2026-12-29 draft).  2.77 is the
# draft's stated bar (half the fold-0 N=5,000 ratio 5.55x, as written);
# 0.016306 is fold-0 test ensemble MAE 0.013588 + 20%, as written.
RATIO_THRESHOLD = 2.77
TEST_MAE_THRESHOLD = 0.016306
FOLD0_TEST_ENSEMBLE_MAE = 0.013588

NO_RESELECTION_NOTE = (
    "pre-registered: no re-selection, no hyperparameter change, and no "
    "second fold-1 test evaluation regardless of outcome; "
    "overlap-conditional framing (MPtrj composition overlap) applies "
    "to fold 1 exactly as to fold 0; no leaderboard-rank claim"
)

# Identical to run_mace_final_test.py: every parameter that defines the
# frozen predictor.  The fold is NOT a config parameter here -- the
# config files keep their frozen fold_0 label (verified below) and this
# runner explicitly applies the fold-1 split instead.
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
    """Load the three frozen configs, refusing any deviation.

    The on-disk task.folds must still read ["fold_0"]: that label is
    part of the frozen artifact.  Substituting the fold-1 split is this
    runner's explicit, documented job (see module docstring), not a
    config edit.
    """
    configs: dict[int, dict] = {}
    for seed, filename in CONFIG_FILES.items():
        cfg = yaml.safe_load((config_dir / filename).read_text(encoding="utf-8"))
        if int(cfg.get("seed", -1)) != seed:
            raise ValueError(f"{filename}: seed {cfg.get('seed')} != {seed}")
        if cfg.get("task", {}).get("name") != "matbench_mp_e_form":
            raise ValueError(f"{filename}: unexpected task {cfg.get('task')}")
        folds = cfg.get("task", {}).get("folds")
        if folds != ["fold_0"]:
            raise ValueError(
                f"{filename}: folds {folds} != ['fold_0']; the frozen "
                "config label must not be edited -- fold 1 is applied "
                "by this runner, not by the config"
            )
        params = cfg.get("params", {})
        for key, expected in FROZEN_PARAMS.items():
            if params.get(key) != expected:
                raise ValueError(
                    f"{filename}: frozen param {key}={params.get(key)!r} "
                    f"!= {expected!r}; refusing to run a non-frozen config"
                )
        configs[seed] = cfg
    return configs


def control_train_indices(inner_idx: list[int], control_n: int = CONTROL_N) -> list[int]:
    """N=5,000 control subset: the head of the inner-train index list.

    nested_fixed_val_indices draws one permutation, takes val first,
    then train; so inner_idx[:5000] is exactly the train set of
    nested_fixed_val_indices(full_len, 5000, val_size, split_seed,
    fold) with the identical val set.  The control is therefore a
    nested subset of the main inner train, scored on the same val.
    """
    if control_n <= 0 or control_n > len(inner_idx):
        raise ValueError(
            f"control_n={control_n} outside inner train size {len(inner_idx)}"
        )
    return list(inner_idx[:control_n])


def replication_judgment(
    none_val_maes: list[float],
    atomref_val_maes: list[float],
    test_ensemble_mae: float,
) -> dict:
    """Pre-registered fold-1 judgment (pure; boundary-inclusive).

    ratio leg:    mean(none) / mean(atomref) at N=5,000 >= 2.77
    test leg:     fold-1 test ensemble MAE <= 0.016306
    Both must pass for replication_supported; each failing leg adds
    its own claim-downgrade reason.
    """
    for name, maes in (("none", none_val_maes), ("atomref", atomref_val_maes)):
        if len(maes) != len(EXPECTED_SEEDS):
            raise ValueError(
                f"{name} val MAEs: expected {len(EXPECTED_SEEDS)} seeds, "
                f"got {len(maes)}"
            )
        if not all(np.isfinite(maes)) or any(m <= 0 for m in maes):
            raise ValueError(f"{name} val MAEs must be finite and positive: {maes}")
    if not np.isfinite(test_ensemble_mae) or test_ensemble_mae <= 0:
        raise ValueError(f"test ensemble MAE must be finite and positive: {test_ensemble_mae}")

    none_mean = float(np.mean(none_val_maes))
    atomref_mean = float(np.mean(atomref_val_maes))
    ratio = none_mean / atomref_mean
    ratio_passed = ratio >= RATIO_THRESHOLD
    test_passed = float(test_ensemble_mae) <= TEST_MAE_THRESHOLD

    reasons: list[str] = []
    if not ratio_passed:
        reasons.append(
            f"alignment_ratio_below_threshold: N={CONTROL_N} "
            f"none/atomref ratio {ratio:.6f} < {RATIO_THRESHOLD}; "
            "alignment-effect generalisation claim is downgraded and "
            "the rubric generalisation dimension is cut, not raised"
        )
    if not test_passed:
        reasons.append(
            f"fold1_test_mae_above_threshold: test ensemble MAE "
            f"{float(test_ensemble_mae):.6f} > {TEST_MAE_THRESHOLD} "
            f"(fold-0 test {FOLD0_TEST_ENSEMBLE_MAE} + 20%); headline "
            "becomes fold-0-specific, both folds reported, no "
            "averaging away the worse fold"
        )

    return {
        "control_n": CONTROL_N,
        "none_val_maes": [float(v) for v in none_val_maes],
        "atomref_val_maes": [float(v) for v in atomref_val_maes],
        "none_mean_mae": none_mean,
        "atomref_mean_mae": atomref_mean,
        "ratio_none_over_atomref": ratio,
        "ratio_threshold": RATIO_THRESHOLD,
        "ratio_passed": bool(ratio_passed),
        "test_ensemble_mae": float(test_ensemble_mae),
        "test_mae_threshold": TEST_MAE_THRESHOLD,
        "fold0_test_ensemble_mae": FOLD0_TEST_ENSEMBLE_MAE,
        "test_passed": bool(test_passed),
        "replication_supported": bool(ratio_passed and test_passed),
        "claim_downgrade": bool(reasons),
        "claim_downgrade_reasons": reasons,
        "no_reselection_note": NO_RESELECTION_NOTE,
    }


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


def _write_control_preds(
    path: Path, y_true, preds_by_mode: dict[str, dict[int, np.ndarray]]
) -> None:
    modes = [m for m in CONTROL_MODES if m in preds_by_mode]
    ensembles = {
        m: np.mean([preds_by_mode[m][s] for s in EXPECTED_SEEDS], axis=0)
        for m in modes
    }
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["position", "y_true"]
            + [f"y_pred_{m}_seed{s}" for m in modes for s in EXPECTED_SEEDS]
            + [f"y_pred_{m}_ensemble" for m in modes]
        )
        for pos, yt in enumerate(np.asarray(y_true, dtype=float).tolist()):
            w.writerow(
                [pos, yt]
                + [float(preds_by_mode[m][s][pos]) for m in modes for s in EXPECTED_SEEDS]
                + [float(ensembles[m][pos]) for m in modes]
            )


def _extract_strict(structures, sample_ids, cache, extractor, label, extract_fn):
    descriptors, energies, failed = extract_fn(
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


def _train_condition(
    mode: str,
    desc_tr: np.ndarray,
    e_tr: np.ndarray,
    y_tr: np.ndarray,
    comp_tr: list,
    desc_val: np.ndarray,
    e_val: np.ndarray,
    y_val: np.ndarray,
    comp_val: list,
    configs: dict[int, dict],
    *,
    fit_alignment,
    train_head,
    compute_metrics,
    label: str,
) -> dict:
    """One alignment condition: fit on this train subset only, 3 seeds.

    Alignment coefficients and descriptor standardisation come from
    exactly the training subset passed in (N=5,000 control subset or
    the full inner train) -- never from val or test.
    """
    params = configs[EXPECTED_SEEDS[0]]["params"]
    alignment = fit_alignment(
        mode, comp_tr, y_tr - e_tr, ridge=params["alignment_ridge"]
    )
    if int(alignment.fit_n) != len(y_tr):
        raise RuntimeError(
            f"{label}: alignment fit_n={alignment.fit_n} != train n={len(y_tr)}"
        )
    correction_tr = alignment.correction(comp_tr)
    correction_val = alignment.correction(comp_val)
    resid_tr = y_tr - e_tr - correction_tr
    resid_val = y_val - e_val - correction_val
    mean, std = desc_tr.mean(axis=0), desc_tr.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    x_tr = (desc_tr - mean) / std
    x_val = (desc_val - mean) / std

    heads, val_preds, val_metrics, head_info = {}, {}, {}, {}
    for seed in EXPECTED_SEEDS:
        head_params = dict(configs[seed]["params"])
        # Truthful bookkeeping for the condition actually trained; all
        # head hyperparameters stay at their frozen values.
        head_params["alignment_mode"] = mode
        head_params["train_pool_size"] = int(len(y_tr))
        head, info = train_head(
            "mlp", x_tr, resid_tr, x_val, resid_val, head_params, seed
        )
        heads[seed] = head
        head_info[seed] = info
        val_preds[seed] = e_val + correction_val + head.predict(x_val)
        val_metrics[seed] = compute_metrics(y_val, val_preds[seed], comp_val)
        print(f"[{label}] seed{seed} val MAE {val_metrics[seed]['mae']:.6f} "
              f"best_epoch={info.get('best_epoch')}", flush=True)

    ensemble_val = np.mean([val_preds[s] for s in EXPECTED_SEEDS], axis=0)
    return {
        "mode": mode,
        "n_train": int(len(y_tr)),
        "alignment": alignment,
        "mean": mean,
        "std": std,
        "heads": heads,
        "head_info": head_info,
        "val_preds": val_preds,
        "val_metrics": val_metrics,
        "val_mean_mae": float(np.mean([val_metrics[s]["mae"] for s in EXPECTED_SEEDS])),
        "ensemble_val_metrics": compute_metrics(y_val, ensemble_val, comp_val),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/experiments")
    ap.add_argument("--output-dir", default="results/fold1")
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()

    out_dir = Path(args.output_dir)
    results_path = out_dir / "results.json"
    if results_path.exists():
        prior = json.loads(results_path.read_text(encoding="utf-8"))
        if prior.get("test_evaluated"):
            raise RuntimeError(
                f"{results_path} already records a fold-1 test "
                "evaluation; the pre-registration forbids a second one"
            )

    # Heavy imports deferred: pure logic above stays testable bare.
    from energy_alignment import (
        composition_fractions,
        compute_metrics,
        fit_alignment,
        nested_fixed_val_indices,
    )
    from mace_descriptors import DescriptorCache, extract_with_cache, make_mace_extractor
    from matbench_data import MatbenchBenchmark
    from run_mace_descriptor import train_head

    configs = load_frozen_configs(Path(args.config_dir))
    params = configs[EXPECTED_SEEDS[0]]["params"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print("FROZEN_CONFIG_OK seeds=42,43,44 fold=1 (config label fold_0, "
          "split substituted by runner)", flush=True)

    task = MatbenchBenchmark(subset=["matbench_mp_e_form"], autoload=False).tasks[0]
    task.load()
    pool_x, pool_y_raw = task.get_train_and_val_data(FOLD)
    pool_x, pool_y = list(pool_x), [float(v) for v in pool_y_raw]
    pool_ids = [str(i) for i in getattr(pool_y_raw, "index", range(len(pool_y)))]

    inner_idx, val_idx = nested_fixed_val_indices(
        len(pool_y), params["train_pool_size"], params["fixed_val_size"],
        split_seed=params["split_seed"], fold=FOLD,
    )
    if len(inner_idx) != params["train_pool_size"] or len(val_idx) != params["fixed_val_size"]:
        raise RuntimeError(
            f"fold1 split sizes inner={len(inner_idx)} val={len(val_idx)} "
            f"!= frozen {params['train_pool_size']}/{params['fixed_val_size']}"
        )
    if set(inner_idx) & set(val_idx):
        raise RuntimeError("fold1 inner train and val indices overlap; aborting")
    ctrl_idx = control_train_indices(inner_idx, CONTROL_N)
    selected = inner_idx + val_idx
    n_inner = len(inner_idx)
    structures = [pool_x[i] for i in selected]
    targets = np.array([pool_y[i] for i in selected], dtype=float)
    sample_ids = [pool_ids[i] for i in selected]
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
        structures, sample_ids, cache, extractor, "fold1 inner+val",
        extract_with_cache,
    )
    desc_inner, desc_val = descriptors[:n_inner], descriptors[n_inner:]
    e_inner, e_val = energies[:n_inner], energies[n_inner:]
    y_inner, y_val = targets[:n_inner], targets[n_inner:]
    comp_inner, comp_val = compositions[:n_inner], compositions[n_inner:]

    # --- controls first: N=5,000 nested subset, atomref vs none ---
    controls: dict[str, dict] = {}
    for mode in CONTROL_MODES:
        controls[mode] = _train_condition(
            mode,
            desc_inner[:CONTROL_N], e_inner[:CONTROL_N], y_inner[:CONTROL_N],
            comp_inner[:CONTROL_N],
            desc_val, e_val, y_val, comp_val,
            configs,
            fit_alignment=fit_alignment, train_head=train_head,
            compute_metrics=compute_metrics,
            label=f"control n={CONTROL_N} {mode}",
        )
    _write_control_preds(
        out_dir / "preds_control_n5000_val.csv", y_val,
        {m: controls[m]["val_preds"] for m in CONTROL_MODES},
    )

    # --- main line: full inner train, atomref, seed ensemble ---
    main_run = _train_condition(
        "atomref",
        desc_inner, e_inner, y_inner, comp_inner,
        desc_val, e_val, y_val, comp_val,
        configs,
        fit_alignment=fit_alignment, train_head=train_head,
        compute_metrics=compute_metrics,
        label="main atomref full",
    )
    _write_preds(out_dir / "preds_val_fold_1.csv", y_val, main_run["val_preds"])
    for seed in EXPECTED_SEEDS:
        np.savez(
            out_dir / f"head_seed{seed}.npz",
            **{f"param_{i}": p for i, p in enumerate(main_run["heads"][seed]._params)},
            descriptor_mean=main_run["mean"], descriptor_std=main_run["std"],
        )
    (out_dir / "split_fold_1.json").write_text(json.dumps({
        "fold": FOLD,
        "split_seed": params["split_seed"],
        "pool_len": len(pool_y),
        "train_pool_size": params["train_pool_size"],
        "fixed_val_size": params["fixed_val_size"],
        "control_n": CONTROL_N,
        "inner_train_indices": inner_idx,
        "control_train_indices": ctrl_idx,
        "fixed_val_indices": val_idx,
        "config_fold_label": "fold_0 (frozen config, verified as-is; "
                             "fold-1 split substituted by runner)",
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")

    # Validation record first: results.json exists with
    # test_evaluated=false before the test set is even loaded.
    payload = {
        "status": "val_recorded_test_pending",
        "task": "matbench_mp_e_form",
        "fold": FOLD,
        "preregistration": "fold1_preregistration_draft_2026-12-29.md",
        "config_note": (
            "frozen fold-0 configs verified as-is (task.folds=['fold_0']); "
            "official fold-1 split substituted explicitly by this runner; "
            "no hyperparameter/seed/alignment change"
        ),
        "seeds": list(EXPECTED_SEEDS),
        "control": {
            "n_train": CONTROL_N,
            "subset": "first 5000 of inner train (nested, same fixed val)",
            "modes": {
                m: {
                    "val_metrics_by_seed": {
                        str(s): controls[m]["val_metrics"][s] for s in EXPECTED_SEEDS
                    },
                    "val_mean_mae": controls[m]["val_mean_mae"],
                    "val_ensemble_metrics": controls[m]["ensemble_val_metrics"],
                    "alignment": controls[m]["alignment"].to_dict(),
                }
                for m in CONTROL_MODES
            },
        },
        "main": {
            "n_train": n_inner,
            "val_metrics_by_seed": {
                str(s): main_run["val_metrics"][s] for s in EXPECTED_SEEDS
            },
            "val_mean_mae": main_run["val_mean_mae"],
            "val_ensemble_metrics": main_run["ensemble_val_metrics"],
            "alignment": main_run["alignment"].to_dict(),
        },
        "test_evaluated": False,
        "no_reselection_note": NO_RESELECTION_NOTE,
        "wall_time_sec": round(time.perf_counter() - t0, 3),
    }
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"VAL_RECORDED control atomref mean MAE "
          f"{controls['atomref']['val_mean_mae']:.6f} none "
          f"{controls['none']['val_mean_mae']:.6f}; main ensemble val MAE "
          f"{main_run['ensemble_val_metrics']['mae']:.6f}", flush=True)

    # --- single fold-1 test evaluation (val already recorded) ---
    try:
        te_x, te_y_raw = task.get_test_data(FOLD, include_target=True)
        te_x = list(te_x)
        y_test = np.array([float(v) for v in te_y_raw], dtype=float)
        test_ids = [str(i) for i in getattr(te_y_raw, "index", range(len(y_test)))]
        if len(y_test) != EXPECTED_TEST_N:
            raise RuntimeError(
                f"fold1 test n={len(y_test)} != expected {EXPECTED_TEST_N}; aborting"
            )
        overlap = set(test_ids) & set(pool_ids)
        if overlap:
            raise RuntimeError(
                f"fold1 test ids overlap pool ids ({len(overlap)}); aborting"
            )
        comp_test = [composition_fractions(s) for s in te_x]
        desc_test, e_test = _extract_strict(
            te_x, test_ids, cache, extractor, "fold1 test", extract_with_cache
        )
        x_test = (desc_test - main_run["mean"]) / main_run["std"]
        correction_test = main_run["alignment"].correction(comp_test)
        test_preds = {
            s: e_test + correction_test + main_run["heads"][s].predict(x_test)
            for s in EXPECTED_SEEDS
        }
        ensemble_test = np.mean([test_preds[s] for s in EXPECTED_SEEDS], axis=0)
        test_metrics = {s: compute_metrics(y_test, test_preds[s], comp_test)
                        for s in EXPECTED_SEEDS}
        ensemble_test_metrics = compute_metrics(y_test, ensemble_test, comp_test)
    except Exception as exc:
        # No partial evaluation: val record stands, failure is recorded,
        # and the error propagates.  test_evaluated stays false only if
        # scoring never completed.
        payload.update({
            "status": "test_phase_failed",
            "test_phase_error": f"{type(exc).__name__}: {exc}",
            "wall_time_sec": round(time.perf_counter() - t0, 3),
        })
        results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raise

    _write_preds(out_dir / "preds_test_fold_1.csv", y_test, test_preds)
    judgment = replication_judgment(
        [controls["none"]["val_metrics"][s]["mae"] for s in EXPECTED_SEEDS],
        [controls["atomref"]["val_metrics"][s]["mae"] for s in EXPECTED_SEEDS],
        ensemble_test_metrics["mae"],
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
        "judgment": judgment,
        "replication_supported": judgment["replication_supported"],
        "claim_downgrade": judgment["claim_downgrade"],
        "claim_downgrade_reasons": judgment["claim_downgrade_reasons"],
        "headline_note": (
            "overlap-conditional (MPtrj composition overlap, as fold 0); "
            "no leaderboard-rank claim"
        ),
        "wall_time_sec": round(time.perf_counter() - t0, 3),
    })
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"FOLD1_TEST ensemble MAE {ensemble_test_metrics['mae']:.6f} "
          f"bias {ensemble_test_metrics['bias']:.6f} "
          f"pearson {ensemble_test_metrics['pearson']:.6f} "
          f"ratio {judgment['ratio_none_over_atomref']:.4f} "
          f"replication_supported={judgment['replication_supported']} "
          f"claim_downgrade={judgment['claim_downgrade']}", flush=True)
    print(f"Wrote: {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

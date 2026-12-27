#!/usr/bin/env python3
"""Fold-replication stage A: held-out re-split within the union-excluded pool.

Official fold 1 cannot be run before the final fold-0 test opening: the
fold-1 train pool contains the fold-0 test set itself (26,551 rows), so
training on it would consume final-test labels early.  Stage A instead
restricts the pool to the intersection of the fold-0 and fold-1 train
pools -- equivalently, all rows except the fold-0 and fold-1 test sets
(132,752 - 26,551 - 26,551 = 79,650 rows for matbench_mp_e_form).  Every
row in that pool already has a cached MACE-MH-1 descriptor from the
fold-0 runs, so no new extraction is needed and neither test set is
touched in any role (train, alignment fit, selection, or evaluation);
the script asserts the selected rows are disjoint from both test sets.

Within the pool (ascending row order) the split is exactly the existing
protocol: ``nested_fixed_val_indices`` with the config's split_seed and
fold=1, fixed validation first, then the nested inner-train subset.
Head, alignment, and metrics are the same code paths as
``run_mace_descriptor.py``; only the pool definition differs.  This is a
weaker form of generalization evidence than official fold 1 and must be
reported as a held-out re-split, never as "fold 1".

``stagea_pool: fold0_train`` exists only as a pipeline-equivalence check
(reproduce a known fold-0 number through this script); it is not a
stage-A result.

Descriptors/energies come from the existing cache npz only -- a cache
miss is a hard error, never a silent extraction.  Compositions are read
from the dataset structure dicts (site species occupancies), so no
pymatgen/GPU stack is required; the head is the NumPy MLP.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from energy_alignment import (
    ALIGNMENT_MODES,
    compute_metrics,
    fit_alignment,
    nested_fixed_val_indices,
)
from matbench_data import TASKS, fold_indices, sample_ids
from run_mace_descriptor import resolve_out_dir, train_head


def load_dataset_rows(task_name: str, data_dir: Path):
    """Rows of the official Matbench file, SHA-256 verified (matminer hash)."""
    meta = TASKS[task_name]
    path = data_dir / f"{task_name}.json.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; download it via scripts/matbench_data.py first "
            "(this runner never fetches data implicitly)."
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != meta["sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: got {digest}, expected {meta['sha256']}"
        )
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    columns, rows = payload["columns"], payload["data"]
    if len(rows) != meta["num_entries"]:
        raise RuntimeError(f"{task_name}: expected {meta['num_entries']} rows, got {len(rows)}")
    return columns, rows, digest


def composition_from_structure_dict(structure: dict) -> dict[str, float]:
    """Atomic fractions from a pymatgen Structure dict (species occupancies)."""
    counts: dict[str, float] = {}
    for site in structure["sites"]:
        for species in site["species"]:
            el = str(species["element"])
            counts[el] = counts.get(el, 0.0) + float(species["occu"])
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("structure dict has no occupied sites")
    return {el: v / total for el, v in counts.items()}


def load_cache_rows(cache_path: Path, wanted_ids: list[str]):
    """Descriptors/energies for wanted ids from the cache npz (mmap-backed)."""
    with np.load(cache_path, allow_pickle=False) as z:
        cache_ids = [str(i) for i in z["ids"]]
        energies_all = np.asarray(z["energy_per_atom"], dtype=float)
    index = {sid: i for i, sid in enumerate(cache_ids)}
    missing = [sid for sid in wanted_ids if sid not in index]
    if missing:
        raise RuntimeError(
            f"descriptor cache {cache_path} is missing {len(missing)} selected "
            f"ids, e.g. {missing[:5]}; stage A never extracts new descriptors."
        )
    rows = np.array([index[sid] for sid in wanted_ids], dtype=int)
    # Extract the descriptor member once and mmap it: the full matrix is
    # ~870 MB float64 and only the selected rows are needed.
    tmp_npy = cache_path.with_suffix(".descriptors.tmp.npy")
    try:
        with zipfile.ZipFile(cache_path) as zf, zf.open("descriptors.npy") as src, \
                open(tmp_npy, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        descriptors_all = np.load(tmp_npy, mmap_mode="r")
        descriptors = np.asarray(descriptors_all[rows], dtype=float)
        del descriptors_all
    finally:
        tmp_npy.unlink(missing_ok=True)
    return descriptors, energies_all[rows], len(cache_ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg_raw.get("seed", 42))
    task_name = cfg_raw["task"]["name"]
    params = {**cfg_raw.get("training", {}), **cfg_raw.get("training_extras", {})}
    if not bool(params.get("skip_test_eval", True)):
        raise ValueError("stage-A runner is validation-only; skip_test_eval must stay true.")
    alignment_mode = str(params.get("alignment_mode", "atomref"))
    if alignment_mode not in ALIGNMENT_MODES:
        raise ValueError(f"alignment_mode must be one of {ALIGNMENT_MODES}")
    train_pool_size = int(params["train_pool_size"])
    fixed_val_size = int(params["fixed_val_size"])
    split_seed = int(params.get("split_seed", seed))
    pool_mode = str(params.get("stagea_pool", "intersection_fold0_fold1"))
    head_type = str(params.get("head_type", "mlp")).lower()

    data_dir = Path(
        os.getenv("MALTBOT_MATBENCH_DATA_DIR")
        or params.get("matbench_data_dir")
        or "data/matbench"
    )
    columns, rows, data_sha = load_dataset_rows(task_name, data_dir)
    n_rows = len(rows)
    splits = fold_indices(n_rows)
    fold0_train, fold0_test = splits[0]
    fold1_train, fold1_test = splits[1]
    if pool_mode == "intersection_fold0_fold1":
        pool = np.array(sorted(set(fold0_train.tolist()) & set(fold1_train.tolist())), dtype=int)
        split_fold = 1
    elif pool_mode == "fold0_train":
        pool = np.asarray(fold0_train, dtype=int)
        split_fold = 0
    else:
        raise ValueError(f"stagea_pool must be intersection_fold0_fold1 or fold0_train, got {pool_mode!r}")

    inner_pos, val_pos = nested_fixed_val_indices(
        len(pool), train_pool_size, fixed_val_size,
        split_seed=split_seed, fold=split_fold,
    )
    inner_rows = pool[inner_pos]
    val_rows = pool[val_pos]
    selected_rows = np.concatenate([inner_rows, val_rows])
    # Test-integrity gate: neither official test set may appear in any role.
    overlap0 = sorted(set(selected_rows.tolist()) & set(fold0_test.tolist()))
    overlap1 = sorted(set(selected_rows.tolist()) & set(fold1_test.tolist()))
    if pool_mode == "intersection_fold0_fold1" and (overlap0 or overlap1):
        raise RuntimeError(
            f"stage-A pool leaked test rows: fold0_test overlap {len(overlap0)}, "
            f"fold1_test overlap {len(overlap1)}"
        )
    if overlap0:
        raise RuntimeError(f"selected rows overlap fold0 test: {len(overlap0)} rows")

    ids_all = sample_ids(task_name, n_rows)
    selected_ids = [ids_all[int(r)] for r in selected_rows]
    cache_path = Path(
        os.getenv("MALTBOT_DESCRIPTOR_CACHE_PATH")
        or params.get("descriptor_cache_path")
        or "data/mace_descriptor_cache/matbench_mp_e_form_mh-1_mp_pbe_refit_add.npz"
    )
    descriptors, energies, cache_entries = load_cache_rows(cache_path, selected_ids)
    if not (np.isfinite(descriptors).all() and np.isfinite(energies).all()):
        raise RuntimeError("non-finite descriptor/energy in selected cache rows (strict)")

    struct_col = columns.index(TASKS[task_name]["input_column"])
    target_col = columns.index(TASKS[task_name]["target_column"])
    compositions = [composition_from_structure_dict(rows[int(r)][struct_col]) for r in selected_rows]
    targets = np.array([float(rows[int(r)][target_col]) for r in selected_rows], dtype=float)
    del rows

    n_inner = len(inner_rows)
    desc_tr, desc_val = descriptors[:n_inner], descriptors[n_inner:]
    e_tr, e_val = energies[:n_inner], energies[n_inner:]
    y_tr, y_val = targets[:n_inner], targets[n_inner:]
    comp_tr, comp_val = compositions[:n_inner], compositions[n_inner:]

    alignment = fit_alignment(
        alignment_mode, comp_tr, y_tr - e_tr,
        ridge=float(params.get("alignment_ridge", 1e-6)),
        shuffle_seed=int(params.get("alignment_shuffle_seed", 1234)),
    )
    resid_tr = y_tr - e_tr - alignment.correction(comp_tr)
    resid_val = y_val - e_val - alignment.correction(comp_val)
    mean, std = desc_tr.mean(axis=0), desc_tr.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    x_tr, x_val = (desc_tr - mean) / std, (desc_val - mean) / std
    head, head_info = train_head(head_type, x_tr, resid_tr, x_val, resid_val, params, seed)
    head_info["composition_feature_dim"] = 0
    val_pred = e_val + alignment.correction(comp_val) + head.predict(x_val)
    val_metrics = compute_metrics(y_val, val_pred, comp_val)
    dummy_mae = float(np.mean(np.abs(y_val - np.mean(y_tr))))
    print(
        f"stageA pool={pool_mode} pool_size={len(pool)} alignment={alignment_mode} "
        f"seed={seed} validation MAE: {val_metrics['mae']:.6f} (test untouched)"
    )

    out_dir = resolve_out_dir(cfg_raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "preds_val_stagea.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "y_true", "y_pred"])
        for pos, (yt, yp) in enumerate(zip(y_val.tolist(), val_pred.tolist())):
            w.writerow([pos, yt, yp])
    stagea_meta = {
        "pool_mode": pool_mode,
        "pool_definition": (
            "fold0 train pool intersect fold1 train pool "
            "(all rows except fold0 test and fold1 test)"
            if pool_mode == "intersection_fold0_fold1"
            else "fold0 train pool (pipeline-equivalence check only)"
        ),
        "n_rows_total": int(n_rows),
        "fold0_test_size": int(len(fold0_test)),
        "fold1_test_size": int(len(fold1_test)),
        "pool_size": int(len(pool)),
        "split_fold": split_fold,
        "split_seed": split_seed,
        "train_pool_size": train_pool_size,
        "fixed_val_size": fixed_val_size,
        "selected_overlap_fold0_test": len(overlap0),
        "selected_overlap_fold1_test": len(overlap1),
        "cache_entries": int(cache_entries),
        "cache_path": str(cache_path.relative_to(Path.cwd())) if cache_path.is_relative_to(Path.cwd()) else cache_path.name,
        "dataset_sha256": data_sha,
        "official_fold1": False,
        "test_used_for_selection": False,
        "test_evaluated": False,
    }
    (out_dir / "split_stagea.json").write_text(json.dumps({
        **stagea_meta,
        "seed": seed,
        "inner_train_row_indices": [int(r) for r in inner_rows],
        "fixed_val_row_indices": [int(r) for r in val_rows],
        "fixed_val_sample_ids": selected_ids[n_inner:],
        "selection_metric": "inner_validation_mae",
        "skip_test_eval": True,
    }, indent=2), encoding="utf-8")

    def pkg_version(name):
        try:
            from importlib.metadata import version
            return version(name)
        except Exception:
            return None

    payload = {
        "status": "success",
        "task": task_name,
        "backbone": "mace_mh1",
        "mace_model": str(params.get("mace_model", "mh-1")),
        "mace_head": str(params.get("mace_head", "mp_pbe_refit_add")),
        "descriptor_dim": int(descriptors.shape[1]),
        "descriptor_extraction_failed": 0,
        "descriptor_extraction_failed_ids": [],
        "head": head_info,
        "alignment": alignment.to_dict(),
        "val_metrics": val_metrics,
        "best_val_mae": val_metrics["mae"],
        "dummy_mae": dummy_mae,
        "n_inner_train": int(len(y_tr)),
        "n_inner_val": int(len(y_val)),
        "metric_name": "validation_MAE",
        "metric_split": "validation",
        "metric_value": val_metrics["mae"],
        "headline_metric_split": "validation",
        "test_evaluated": False,
        "skip_test_eval": True,
        "stagea": stagea_meta,
        "effective_config": {
            "seed": seed, "split_seed": split_seed, "split_fold": split_fold,
            "stagea_pool": pool_mode,
            "train_pool_size": train_pool_size, "fixed_val_size": fixed_val_size,
            "alignment_mode": alignment_mode, "head_type": head_type,
            "strict_failures": True,
        },
        "package_versions": {"numpy": pkg_version("numpy"), "pyyaml": pkg_version("pyyaml")},
        "train_wall_time_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()

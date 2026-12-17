#!/usr/bin/env python3
"""MACE-MH-1 frozen-descriptor + AtomRef-aligned head runner.

Protocol is identical to the CHGNet scaling runs so numbers are comparable
at the same N: fold 0, nested inner-train subset of exact size
``train_pool_size`` against one fixed validation set (``fixed_val_size``,
same ``split_seed``), AtomRef fit on inner-train residuals only, head trained
on the aligned residual, selection on validation only, test untouched
(``skip_test_eval`` is required; this runner never evaluates test).

Prediction: y_hat = e_mace_per_atom + atomref_correction + head(descriptor).
The head therefore only has to learn what the reference alignment missed.

Results land in ``results/daily/<date>/<run_name>/results.json`` with the
same headline fields as the CHGNet runner (``metric_value`` =
validation MAE, ``val_metrics``, ``best_val_mae``), plus descriptor
extraction failure counts.  Extraction failures are strict failures when
``strict_failures`` is set; they are never silently dropped.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from energy_alignment import (
    ALIGNMENT_MODES,
    AlignmentModel,
    composition_fractions,
    composition_matrix,
    compute_metrics,
    fit_alignment,
    nested_fixed_val_indices,
)
from mace_descriptors import (
    DEFAULT_HEAD,
    DEFAULT_MODEL,
    DescriptorCache,
    extract_with_cache,
    make_mace_extractor,
)
from matbench_data import MatbenchBenchmark


# --------------------------------------------------------------------------
# Heads (NumPy only: ridge closed form, small MLP with Adam + early stopping)
# --------------------------------------------------------------------------
class RidgeHead:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeHead":
        x_mean, y_mean = x.mean(axis=0), float(y.mean())
        xc, yc = x - x_mean, y - y_mean
        gram = xc.T @ xc + self.alpha * np.eye(x.shape[1])
        self.coef_ = np.linalg.solve(gram, xc.T @ yc)
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef_ + self.intercept_


class MLPHead:
    """One hidden layer, Adam, early stopping on validation MAE."""

    def __init__(self, hidden: int = 256, lr: float = 1e-3, weight_decay: float = 1e-4,
                 epochs: int = 200, batch_size: int = 256, patience: int = 20,
                 seed: int = 42):
        self.hidden, self.lr = int(hidden), float(lr)
        self.weight_decay, self.epochs = float(weight_decay), int(epochs)
        self.batch_size, self.patience, self.seed = int(batch_size), int(patience), int(seed)
        self.best_epoch = 0
        self.epochs_run = 0
        self._params: list[np.ndarray] = []

    def _init(self, dim: int) -> list[np.ndarray]:
        rng = np.random.RandomState(self.seed)
        # Output layer (w2, b2) is zero-initialized so the head starts as the
        # identity on the AtomRef-aligned backbone energy: initial residual
        # prediction is exactly 0.  He init on w2 gave initial output noise
        # (~1 eV/atom std) far larger than the meV-scale residuals to learn,
        # which destroyed training (val MAE 0.2047 vs 0.0350 at N=1000).
        return [
            rng.randn(dim, self.hidden) * np.sqrt(2.0 / dim),
            np.zeros(self.hidden),
            np.zeros(self.hidden),
            np.zeros(1),
        ]

    @staticmethod
    def _forward(params, x):
        w1, b1, w2, b2 = params
        h = np.maximum(x @ w1 + b1, 0.0)
        return h @ w2 + b2[0], h

    def fit(self, x, y, x_val, y_val) -> "MLPHead":
        rng = np.random.RandomState(self.seed + 1)
        params = self._init(x.shape[1])
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        best_mae, best_params, bad = np.inf, [p.copy() for p in params], 0
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(x))
            for start in range(0, len(x), self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = x[idx], y[idx]
                pred, h = self._forward(params, xb)
                err = pred - yb
                # Huber-ish: MAE gradient sign, scaled; stable for residuals.
                grad_out = np.sign(err) / len(idx)
                w1, b1, w2, b2 = params
                grads = [
                    xb.T @ ((grad_out[:, None] * w2[None, :]) * (h > 0))
                    + self.weight_decay * w1,
                    ((grad_out[:, None] * w2[None, :]) * (h > 0)).sum(axis=0),
                    h.T @ grad_out + self.weight_decay * w2,
                    np.array([grad_out.sum()]),
                ]
                step += 1
                for i in range(4):
                    m[i] = 0.9 * m[i] + 0.1 * grads[i]
                    v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                    m_hat = m[i] / (1 - 0.9 ** step)
                    v_hat = v[i] / (1 - 0.999 ** step)
                    params[i] = params[i] - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            self.epochs_run = epoch
            val_pred, _ = self._forward(params, x_val)
            val_mae = float(np.mean(np.abs(val_pred - y_val)))
            if val_mae < best_mae - 1e-7:
                best_mae, best_params, bad = val_mae, [p.copy() for p in params], 0
                self.best_epoch = epoch
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self._params = best_params
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        pred, _ = self._forward(self._params, x)
        return pred


def train_head(head_type: str, x_tr, y_tr, x_val, y_val, params: dict, seed: int):
    if head_type == "ridge":
        head = RidgeHead(alpha=float(params.get("head_ridge_alpha", 1.0))).fit(x_tr, y_tr)
        info = {"head_type": "ridge", "alpha": head.alpha, "best_epoch": None,
                "epochs_run": 1}
        return head, info
    if head_type == "mlp":
        head = MLPHead(
            hidden=int(params.get("head_hidden", 256)),
            lr=float(params.get("head_lr", params.get("lr", 1e-3))),
            weight_decay=float(params.get("head_weight_decay", 1e-4)),
            epochs=int(params.get("head_epochs", params.get("epochs", 200))),
            batch_size=int(params.get("head_batch_size", 256)),
            patience=int(params.get("early_stopping_patience", 20)),
            seed=seed,
        ).fit(x_tr, y_tr, x_val, y_val)
        info = {"head_type": "mlp", "hidden": head.hidden,
                "best_epoch": head.best_epoch, "epochs_run": head.epochs_run}
        return head, info
    raise ValueError(f"head_type must be 'ridge' or 'mlp', got {head_type!r}")


# --------------------------------------------------------------------------
def resolve_out_dir(cfg_raw: dict) -> Path:
    date_str = cfg_raw.get("date") or datetime.now().astimezone().strftime("%Y-%m-%d")
    run_name = cfg_raw.get("run_name", "mace_descriptor")
    out_root = Path(cfg_raw.get("output_root", "results/daily"))
    return out_root / date_str / run_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg_raw.get("seed", 42))
    task_name = cfg_raw["task"]["name"]
    train_dict = cfg_raw.get("training", cfg_raw.get("params", {}))
    extras = cfg_raw.get("training_extras", cfg_raw.get("params", {}))
    params = {**train_dict, **extras}

    if str(params.get("backbone", "mace_mh1")).lower() != "mace_mh1":
        raise ValueError("run_mace_descriptor only serves backbone=mace_mh1")
    if not bool(params.get("skip_test_eval", True)):
        raise ValueError(
            "MACE descriptor runner is validation-only until the backbone "
            "decision; skip_test_eval must stay true (test untouched)."
        )
    alignment_mode = str(params.get("alignment_mode", "atomref"))
    if alignment_mode not in ALIGNMENT_MODES:
        raise ValueError(f"alignment_mode must be one of {ALIGNMENT_MODES}")
    train_pool_size = int(params["train_pool_size"])
    fixed_val_size = int(params["fixed_val_size"])
    split_seed = int(params.get("split_seed", seed))
    strict = bool(params.get("strict_failures", True))
    head_name = str(params.get("mace_head", DEFAULT_HEAD))
    model_name = str(params.get("mace_model", DEFAULT_MODEL))
    head_type = str(params.get("head_type", "mlp")).lower()

    folds = cfg_raw.get("task", {}).get("folds", ["fold_0"])
    folds = folds if isinstance(folds, list) else [folds]
    if len(folds) != 1:
        raise ValueError("MACE descriptor runner runs one fold per config (fold_0 protocol)")
    fold = int(str(folds[0]).split("_")[-1])

    print(
        "EFFECTIVE_CONFIG "
        f"task={task_name} fold={fold} backbone=mace_mh1 model={model_name} "
        f"mace_head={head_name} head_type={head_type} "
        f"alignment_mode={alignment_mode} train_pool_size={train_pool_size} "
        f"fixed_val_size={fixed_val_size} split_seed={split_seed} seed={seed} "
        f"strict_failures={strict} skip_test_eval=True"
    )

    task = MatbenchBenchmark(subset=[task_name], autoload=False).tasks[0]
    task.load()
    tr_x, tr_y_raw = task.get_train_and_val_data(fold)
    tr_x, tr_y = list(tr_x), [float(v) for v in tr_y_raw]
    ids = [str(i) for i in getattr(tr_y_raw, "index", range(len(tr_y)))]

    inner_idx, val_idx = nested_fixed_val_indices(
        len(tr_y), train_pool_size, fixed_val_size, split_seed=split_seed, fold=fold
    )
    selected = inner_idx + val_idx
    structures = [tr_x[i] for i in selected]
    targets = np.array([tr_y[i] for i in selected], dtype=float)
    sample_ids = [ids[i] for i in selected]
    compositions = [composition_fractions(s) for s in structures]
    n_inner = len(inner_idx)

    cache_root = Path(
        params.get("descriptor_cache_root")
        or os.getenv("MALTBOT_MACE_CACHE_ROOT")
        or "data/mace_descriptor_cache"
    )
    cache = DescriptorCache(cache_root / f"{task_name}_{model_name}_{head_name}.npz")
    print(f"[cache] {cache.path} entries={len(cache)} selected={len(selected)}")

    device = str(params.get("device", "cuda"))
    extractor = make_mace_extractor(model=model_name, head=head_name, device=device)
    descriptors, energies, failed = extract_with_cache(
        structures, sample_ids, cache, extractor
    )
    print(f"[descriptors] dim={descriptors.shape[1]} failed={len(failed)}")
    if failed and strict:
        raise RuntimeError(
            f"strict_failures: descriptor extraction failed for {len(failed)} "
            f"structures, e.g. {failed[:5]}"
        )
    keep = np.isfinite(descriptors).all(axis=1) & np.isfinite(energies)
    if not keep.all():  # non-strict path: drop explicitly, counts recorded below
        print(f"[WARN] dropping {int((~keep).sum())} failed structures (non-strict)")

    def split(arr):
        return arr[:n_inner], arr[n_inner:]

    desc_tr, desc_val = split(descriptors)
    e_tr, e_val = split(energies)
    y_tr, y_val = split(targets)
    comp_tr, comp_val = compositions[:n_inner], compositions[n_inner:]
    keep_tr, keep_val = split(keep)
    desc_tr, e_tr, y_tr = desc_tr[keep_tr], e_tr[keep_tr], y_tr[keep_tr]
    desc_val, e_val, y_val = desc_val[keep_val], e_val[keep_val], y_val[keep_val]
    comp_tr = [c for c, k in zip(comp_tr, keep_tr) if k]
    comp_val = [c for c, k in zip(comp_val, keep_val) if k]

    # AtomRef on inner-train residuals only; head learns what remains.
    alignment: AlignmentModel = fit_alignment(
        alignment_mode, comp_tr, y_tr - e_tr,
        ridge=float(params.get("alignment_ridge", 1e-6)),
        shuffle_seed=int(params.get("alignment_shuffle_seed", 1234)),
    )
    resid_tr = y_tr - e_tr - alignment.correction(comp_tr)
    resid_val = y_val - e_val - alignment.correction(comp_val)

    mean, std = desc_tr.mean(axis=0), desc_tr.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    x_tr = (desc_tr - mean) / std
    x_val = (desc_val - mean) / std
    composition_elements: list[str] = []
    if alignment_mode == "composition_head":
        # No explicit correction: the head itself must absorb the reference
        # offset, so it needs the composition as input. Without this the
        # mode is identical to "none" for a descriptor-only head.
        comp_x_tr, composition_elements = composition_matrix(comp_tr)
        comp_x_val, _ = composition_matrix(comp_val, composition_elements)
        x_tr = np.hstack([x_tr, comp_x_tr])
        x_val = np.hstack([x_val, comp_x_val])
    head, head_info = train_head(
        head_type, x_tr, resid_tr, x_val, resid_val, params, seed,
    )
    head_info["composition_feature_dim"] = len(composition_elements)
    val_pred = e_val + alignment.correction(comp_val) + head.predict(x_val)
    val_metrics = compute_metrics(y_val, val_pred, comp_val)
    dummy_mae = float(np.mean(np.abs(y_val - np.mean(y_tr))))
    print(f"Fold {fold} validation MAE: {val_metrics['mae']:.6f} (test skipped)")

    out_dir = resolve_out_dir(cfg_raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"preds_val_fold_{fold}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "y_true", "y_pred"])
        for pos, (yt, yp) in enumerate(zip(y_val.tolist(), val_pred.tolist())):
            w.writerow([pos, yt, yp])
    (out_dir / f"split_fold_{fold}.json").write_text(json.dumps({
        "fold": fold, "seed": seed, "split_seed": split_seed,
        "full_train_len": len(tr_y), "train_pool_size": train_pool_size,
        "fixed_val_size": fixed_val_size, "skip_test_eval": True,
        "selected_train_indices": selected, "fixed_val_indices": val_idx,
        "selection_metric": "inner_validation_mae",
        "test_used_for_selection": False, "test_evaluated": False,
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
        "mace_model": model_name,
        "mace_head": head_name,
        "descriptor_dim": int(descriptors.shape[1]),
        "descriptor_extraction_failed": len(failed),
        "descriptor_extraction_failed_ids": failed[:50],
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
        "effective_config": {
            "seed": seed, "split_seed": split_seed, "fold": fold,
            "train_pool_size": train_pool_size, "fixed_val_size": fixed_val_size,
            "alignment_mode": alignment_mode, "head_type": head_type,
            "strict_failures": strict,
        },
        "package_versions": {
            "mace-torch": pkg_version("mace-torch"),
            "e3nn": pkg_version("e3nn"),
            "torch": pkg_version("torch"),
            "numpy": pkg_version("numpy"),
        },
        "train_wall_time_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"Wrote: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()

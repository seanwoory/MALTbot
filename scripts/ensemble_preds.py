#!/usr/bin/env python3
"""Average validation predictions from several runs (seed ensemble).

Usage:
    python scripts/ensemble_preds.py results/daily/<date>/reference_frame/*/preds_val_fold_0.csv

All files must share the fixed validation set (same positions and y_true),
which the nested-fixed-val protocol guarantees.  Prints each run's MAE and
the ensemble MAE; ensembling typically buys a few percent relative MAE and
is the cheapest performance lever after backbone choice and data size.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from energy_alignment import compute_metrics  # noqa: E402


def load_preds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rows.sort(key=lambda r: int(r["position"]))
    y_true = np.array([float(r["y_true"]) for r in rows])
    y_pred = np.array([float(r["y_pred"]) for r in rows])
    return y_true, y_pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+", help="preds_val_fold_0.csv files to average")
    args = ap.parse_args()

    y_true_ref = None
    all_preds = []
    for name in args.preds:
        y_true, y_pred = load_preds(Path(name))
        if y_true_ref is None:
            y_true_ref = y_true
        elif len(y_true) != len(y_true_ref) or not np.allclose(y_true, y_true_ref):
            raise SystemExit(
                f"{name}: validation set differs from the first file; "
                "ensembling requires the shared fixed validation set"
            )
        mae = compute_metrics(y_true, y_pred)["mae"]
        print(f"{name}: MAE={mae:.6f}")
        all_preds.append(y_pred)

    ensemble = np.mean(all_preds, axis=0)
    metrics = compute_metrics(y_true_ref, ensemble)
    print(
        f"ENSEMBLE of {len(all_preds)} runs: MAE={metrics['mae']:.6f} "
        f"bias={metrics['bias']:.6f} pearson={metrics['pearson']:.6f}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Artifact verification + prereg A kill-switch evaluation.

Reads per-run results.json + preds_val.csv under a results root, recomputes
val MAE/bias/Pearson from the preds artifact (log numbers are never cited),
aggregates mean +/- seed std (sample std, ddof=1) per arm x N, and evaluates
the pre-fixed criteria from ../prereg_A_gauge_projection.md:

  KS1 method:      gauge vs atomref_frozen at N=5000 must improve >=10%
                   relative AND paired per-seed difference > 2x std of the
                   paired differences.  (Prereg says "시드 std 2배"; the
                   paired-difference std is fixed here, before execution,
                   as the operative reading; per-arm stds are also printed.)
  KS2 mechanism:   random projection must not match gauge (flagged if
                   random is within 10% relative of gauge or the paired
                   difference is within 2x paired std).
  KS4 composition: scalar projection matching gauge (same flag rule)
                   shrinks the claim to a scalar-offset effect.
  KS3 law:         offset scan, separate stage (OFFSET_SCAN_MEMO.md).

Usage: python3 analyze_results.py <results_root> [--out analysis.json]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import gauge_math as gm


def load_runs(root: Path) -> list[dict]:
    runs = []
    for results_path in sorted(root.glob("*/results.json")):
        res = json.loads(results_path.read_text())
        entry = {"dir": results_path.parent.name, "result": res}
        if res.get("status") == "completed":
            preds_path = results_path.parent / "preds_val.csv"
            with preds_path.open() as f:
                rows = list(csv.DictReader(f))
            y_true = np.array([float(r["y_true"]) for r in rows])
            y_pred = np.array([float(r["y_pred"]) for r in rows])
            entry["recomputed"] = gm.val_metrics(y_true, y_pred)
            entry["n_preds"] = len(rows)
            logged = (res.get("val_metrics") or {}).get("mae")
            entry["mae_recompute_abs_diff"] = (
                abs(entry["recomputed"]["mae"] - logged)
                if logged is not None and entry["recomputed"]["mae"] is not None
                else None
            )
        runs.append(entry)
    return runs


def aggregate(runs: list[dict]) -> dict:
    agg: dict[tuple[str, int], dict] = {}
    for e in runs:
        res = e["result"]
        if res.get("status") != "completed":
            continue
        # Only the preregistered grid (fitted init, train_table scope).
        if res.get("arm_spec", {}).get("atomref_init") != "fitted":
            continue
        if res.get("config", {}).get("projection_scope") != "train_table":
            continue
        key = (res["arm"], int(res["n_train"]))
        agg.setdefault(key, {})[int(res["seed"])] = e["recomputed"]["mae"]
    out = {}
    for (arm, n), by_seed in sorted(agg.items()):
        vals = np.array([by_seed[s] for s in sorted(by_seed)])
        out[f"{arm}|n{n}"] = {
            "arm": arm, "n_train": n, "seeds": sorted(by_seed),
            "mae_by_seed": {str(s): by_seed[s] for s in sorted(by_seed)},
            "mae_mean": float(np.mean(vals)),
            "mae_std_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "complete_3seeds": len(vals) == 3,
        }
    return out


def paired(agg: dict, arm_a: str, arm_b: str, n: int) -> dict | None:
    """Paired per-seed comparison a vs b (positive diff = a worse)."""
    A, B = agg.get(f"{arm_a}|n{n}"), agg.get(f"{arm_b}|n{n}")
    if not A or not B:
        return None
    seeds = sorted(set(A["mae_by_seed"]) & set(B["mae_by_seed"]))
    if len(seeds) < 2:
        return None
    diffs = np.array([A["mae_by_seed"][s] - B["mae_by_seed"][s] for s in seeds])
    return {
        "arm_a": arm_a, "arm_b": arm_b, "n_train": n, "seeds": seeds,
        "mean_a": A["mae_mean"], "mean_b": B["mae_mean"],
        "rel_improvement_a_vs_b": float((B["mae_mean"] - A["mae_mean"]) / B["mae_mean"]),
        "paired_diff_mean": float(np.mean(diffs)),
        "paired_diff_std_ddof1": float(np.std(diffs, ddof=1)),
        "diff_over_2std": float(abs(np.mean(diffs)) /
                                max(2 * np.std(diffs, ddof=1), 1e-300)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_root")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.results_root)
    runs = load_runs(root)
    agg = aggregate(runs)

    print(f"{'arm':22s} {'N':>6s} {'seeds':>12s} {'val MAE mean':>13s} {'std':>10s}")
    for v in agg.values():
        std = f"{v['mae_std_ddof1']:.6f}" if v["mae_std_ddof1"] is not None else "-"
        print(f"{v['arm']:22s} {v['n_train']:6d} {str(v['seeds']):>12s} "
              f"{v['mae_mean']:13.6f} {std:>10s}")
    bad = [e for e in runs if e.get("mae_recompute_abs_diff") is not None
           and e["mae_recompute_abs_diff"] > 1e-9]
    incomplete = [e["dir"] for e in runs if e["result"].get("status") != "completed"]
    print(f"\nruns found={len(runs)} incomplete={incomplete} "
          f"artifact_mismatch={ [e['dir'] for e in bad] }")

    ks1 = paired(agg, "gauge_ft", "atomref_frozen_ft", 5000)
    ks2 = paired(agg, "random_ft", "gauge_ft", 5000)
    ks4 = paired(agg, "scalar_ft", "gauge_ft", 5000)
    verdicts = {}
    if ks1:
        verdicts["KS1_method"] = {
            **ks1,
            "pass": bool(ks1["rel_improvement_a_vs_b"] >= 0.10
                         and ks1["diff_over_2std"] > 1.0),
            "criterion": "gauge >=10% better than frozen at N=5000 and "
                         "paired diff > 2x paired std",
        }
    for name, ks in (("KS2_mechanism_random", ks2), ("KS4_scalar", ks4)):
        if ks:
            # Control matching gauge = mechanism/composition claim dies.
            control_matches = bool(
                ks["rel_improvement_a_vs_b"] > -0.10 or ks["diff_over_2std"] <= 1.0
            )
            verdicts[name] = {**ks, "control_matches_gauge": control_matches,
                              "pass": not control_matches}
    for name, v in verdicts.items():
        print(f"{name}: pass={v['pass']} rel={v['rel_improvement_a_vs_b']:+.2%} "
              f"diff/2std={v['diff_over_2std']:.2f}")
    if not verdicts:
        print("kill switches not evaluable yet (need gauge/frozen/random/scalar "
              "at N=5000, >=2 shared seeds)")

    analysis = {
        "aggregate": agg,
        "kill_switches": verdicts,
        "incomplete_runs": incomplete,
        "artifact_mismatch_dirs": [e["dir"] for e in bad],
        "note": "MAE recomputed from preds_val.csv artifacts only.",
    }
    out_path = Path(args.out) if args.out else root / "analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

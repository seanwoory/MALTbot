#!/usr/bin/env python3
"""Summarise reference-frame scaling runs and estimate the data multiplier.

Reads every ``results/**/results.json`` written by run_experiment.py, keeps
validation-only runs (``skip_test_eval``), and prints one row per run:
alignment mode, inner-train N, validation MAE/bias/Pearson/residual
composition R2.  For each aligned mode it then estimates, by log-log
interpolation of the unaligned (``none``) scaling curve, how much unaligned
data would be needed to match the aligned MAE at each N.

The multiplier is only reported inside the measured N range.  If the aligned
MAE is below every measured unaligned point, the result is a lower bound
(``>= max_N / N``), never an extrapolation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_runs(results_root: Path) -> list[dict]:
    runs = []
    for path in sorted(results_root.rglob("results.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = raw.get("effective_config") or {}
        if not cfg.get("skip_test_eval"):
            continue
        diag = (raw.get("fold_diagnostics") or {}).get("0") or {}
        val = diag.get("val_metrics") or {}
        if val.get("mae") is None:
            continue
        runs.append(
            {
                "path": str(path),
                "experiment": raw.get("experiment"),
                "mode": cfg.get("alignment_mode"),
                "n": cfg.get("train_pool_size"),
                "seed": cfg.get("seed"),
                "freeze_backbone": cfg.get("freeze_backbone"),
                "epochs": cfg.get("epochs"),
                "val_mae": val.get("mae"),
                "bias": val.get("bias"),
                "pearson": val.get("pearson"),
                "residual_composition_r2": val.get("residual_composition_r2"),
                "dummy_val_mae": diag.get("dummy_val_mae"),
            }
        )
    return runs


def data_multiplier(
    unaligned_curve: list[tuple[float, float]], n_aligned: float, mae_aligned: float
) -> tuple[float | None, bool]:
    """Return (multiplier, is_lower_bound) for one aligned point.

    ``unaligned_curve`` is [(N, MAE), ...] sorted by N.  Interpolation is
    linear in log-log space between measured points only.
    """
    pts = sorted((float(n), float(m)) for n, m in unaligned_curve if n and m)
    if not pts or not n_aligned or mae_aligned is None:
        return None, False
    if mae_aligned < pts[-1][1]:
        # Better than the largest measured unaligned run: lower bound only.
        return pts[-1][0] / float(n_aligned), True
    if mae_aligned >= pts[0][1]:
        return None, False
    for (n0, m0), (n1, m1) in zip(pts, pts[1:]):
        if m1 <= mae_aligned <= m0:
            if m0 == m1:
                return n0 / float(n_aligned), False
            t = (math.log(mae_aligned) - math.log(m0)) / (math.log(m1) - math.log(m0))
            n_needed = math.exp(math.log(n0) + t * (math.log(n1) - math.log(n0)))
            return n_needed / float(n_aligned), False
    return None, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    runs = load_runs(Path(args.results_root))
    if not runs:
        print("No validation-only scaling runs found under", args.results_root)
        return

    print(f"{'mode':<18}{'N':>7}{'seed':>6}{'val_MAE':>10}{'bias':>9}{'pearson':>9}{'resid_R2':>10}")
    for r in sorted(runs, key=lambda x: (str(x["mode"]), x["n"] or 0, x["seed"] or 0)):
        def fmt(v, spec=".4f"):
            return format(v, spec) if isinstance(v, (int, float)) else "-"

        print(
            f"{str(r['mode']):<18}{r['n'] or 0:>7}{r['seed'] or 0:>6}"
            f"{fmt(r['val_mae']):>10}{fmt(r['bias']):>9}{fmt(r['pearson']):>9}"
            f"{fmt(r['residual_composition_r2']):>10}"
        )

    # Unaligned frozen curve (seed 42 only, to keep one point per N).
    curve = [
        (r["n"], r["val_mae"])
        for r in runs
        if r["mode"] == "none" and r["freeze_backbone"] and r["seed"] == 42 and r["epochs"]
    ]
    multipliers = []
    if curve:
        print("\nData multiplier vs unaligned frozen curve (measured range only):")
        for r in sorted(runs, key=lambda x: (str(x["mode"]), x["n"] or 0)):
            if r["mode"] in (None, "none") or r["seed"] != 42:
                continue
            mult, lower = data_multiplier(curve, r["n"], r["val_mae"])
            if mult is None:
                continue
            label = f">={mult:.1f}x (lower bound)" if lower else f"{mult:.1f}x"
            print(f"  {r['mode']:<18} N={r['n']:<6} val_MAE={r['val_mae']:.4f}  multiplier {label}")
            multipliers.append(
                {"mode": r["mode"], "n": r["n"], "val_mae": r["val_mae"],
                 "multiplier": mult, "is_lower_bound": lower}
            )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"runs": runs, "multipliers": multipliers}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prereg A runner: gauge-projection fine-tuning, 5 arms x N x seeds.

Design and frozen choices: gauge_math.py + MATH.md.  This file is the torch
execution shell; it reuses the H3 pipeline pieces (graph cache, prediction,
alignment fit, nested fixed-val split) from the repo scripts directory so
the only new mechanics are the surrogate-loss correction term and the
trainable AtomRef parameter.

Protocol guarantees enforced here:
  - fold 0 train pool only; the held-out split is never loaded or scored
  - fixed validation 5,000 (split_seed 42), nested train subsets N=1000/5000
  - identical batch order across arms for the same (N, seed)
  - strict failures: any failed batch / skipped structure / NaN aborts the run
  - per-run results.json + val preds csv (artifact-recomputable metrics)
  - resume: completed runs are skipped unless --force

Usage (Kaggle, see README.md):
  python run_gauge_ft.py --scripts-dir /path/to/MALTbot/scripts \
      --out-dir /kaggle/working/gauge_A_results \
      --cache-root /kaggle/working/maltbot_cache
  python run_gauge_ft.py --dry-run          # grid/config only, no torch
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gauge_math as gm  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scripts-dir", default=None,
                    help="repo scripts/ dir (run_chgnet_structure.py etc.)")
    ap.add_argument("--out-dir", default="gauge_A_results")
    ap.add_argument("--cache-root", default="maltbot_cache")
    ap.add_argument("--arms", default=None, help="comma list, default all 5")
    ap.add_argument("--ns", default=None, help="comma list, default 1000,5000")
    ap.add_argument("--seeds", default=None, help="comma list, default 42,43,44")
    ap.add_argument("--limit-runs", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="rerun completed runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--projection-scope", default=None,
                    choices=["train_table", "batch"],
                    help="default train_table; batch is degenerate at B=32")
    # Offset-scan interface (separate stage, OFFSET_SCAN_MEMO.md).  Defaults
    # keep the preregistered grid untouched.
    ap.add_argument("--atomref-init", default=None,
                    choices=["fitted", "zero", "perturbed"])
    ap.add_argument("--perturb-scale", type=float, default=0.0,
                    help="RMS(C @ delta_a) in eV/atom for perturbed init")
    ap.add_argument("--perturb-seed", type=int, default=1234)
    return ap.parse_args()


def build_config(args: argparse.Namespace) -> dict:
    cfg = dict(gm.FROZEN_CONFIG)
    if args.ns:
        cfg["ns"] = [int(x) for x in args.ns.split(",")]
    if args.seeds:
        cfg["seeds"] = [int(x) for x in args.seeds.split(",")]
    if args.projection_scope:
        cfg["projection_scope"] = args.projection_scope
    if args.atomref_init:
        cfg["atomref_init"] = args.atomref_init
    cfg["perturb_scale"] = float(args.perturb_scale)
    cfg["perturb_seed"] = int(args.perturb_seed)
    gm.validate_config(cfg)
    if cfg["atomref_init"] == "perturbed" and cfg["perturb_scale"] <= 0:
        raise ValueError("perturbed init requires --perturb-scale > 0")
    return cfg


def selected_runs(args: argparse.Namespace, cfg: dict) -> list[dict]:
    runs = gm.grid_runs(cfg)
    if args.arms:
        wanted = [x.strip() for x in args.arms.split(",")]
        unknown = set(wanted) - set(gm.ARMS)
        if unknown:
            raise ValueError(f"unknown arms {sorted(unknown)}")
        runs = [r for r in runs if r["arm"] in wanted]
    if args.limit_runs:
        runs = runs[: args.limit_runs]
    return runs


def run_dir_name(run: dict, cfg: dict) -> str:
    name = f"{run['arm']}_n{run['n_train']}_seed{run['seed']}"
    if cfg["atomref_init"] != "fitted":
        name += f"_{cfg['atomref_init']}"
        if cfg["atomref_init"] == "perturbed":
            name += f"{cfg['perturb_scale']:g}"
    if cfg["projection_scope"] != "train_table":
        name += f"_{cfg['projection_scope']}"
    return name


def indices_hash(indices: list[int]) -> str:
    return hashlib.sha1(json.dumps([int(i) for i in indices]).encode()).hexdigest()


# --------------------------------------------------------------------------
# Torch execution (imported lazily so --dry-run works without torch)
# --------------------------------------------------------------------------
class Runner:
    def __init__(self, args: argparse.Namespace, cfg: dict):
        self.args = args
        self.cfg = cfg
        if not args.scripts_dir:
            raise ValueError("--scripts-dir is required for execution")
        sys.path.insert(0, str(Path(args.scripts_dir).resolve()))
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from chgnet.data.loader import collate_graphs

        import run_chgnet_structure as base
        from energy_alignment import (
            composition_fractions,
            composition_matrix,
            compute_metrics,
            fit_alignment,
            nested_fixed_val_indices,
        )
        from matbench_data import MatbenchBenchmark

        self.torch = torch
        self.nn = nn
        self.optim = optim
        self.collate_graphs = collate_graphs
        self.base = base
        self.composition_fractions = composition_fractions
        self.composition_matrix = composition_matrix
        self.compute_metrics = compute_metrics
        self.fit_alignment = fit_alignment
        self.nested_fixed_val_indices = nested_fixed_val_indices
        self.MatbenchBenchmark = MatbenchBenchmark
        if base.CHGNet is None:
            raise RuntimeError("chgnet is not installed in this environment")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device={self.device} torch={torch.__version__}", flush=True)
        self._n_cache: dict[int, dict] = {}
        self._order_cache: dict[tuple[int, int], dict] = {}

    # -- data -------------------------------------------------------------
    def load_pool(self) -> None:
        mb = self.MatbenchBenchmark(subset=[self.cfg["task"]], autoload=False)
        task = next(iter(mb.tasks))
        task.load()
        pool_x, pool_y = task.get_train_and_val_data(int(self.cfg["fold"]))
        self.pool_x = list(pool_x)
        self.pool_y = np.asarray([float(v) for v in pool_y], dtype=float)
        self.pool_comps = [self.composition_fractions(s) for s in self.pool_x]
        print(f"fold0 train pool: {len(self.pool_x)} structures", flush=True)

    def prepare_n(self, n_train: int) -> dict:
        if n_train in self._n_cache:
            return self._n_cache[n_train]
        cfg = self.cfg
        inner_idx, val_idx = self.nested_fixed_val_indices(
            len(self.pool_x), n_train, int(cfg["fixed_val_size"]),
            split_seed=int(cfg["split_seed"]), fold=int(cfg["fold"]),
        )
        assert len(inner_idx) == n_train and len(val_idx) == int(cfg["fixed_val_size"])
        assert not (set(inner_idx) & set(val_idx)), "train/val overlap"
        train_comps = [self.pool_comps[i] for i in inner_idx]
        val_comps = [self.pool_comps[i] for i in val_idx]
        elements = sorted({el for c in train_comps for el in c})
        C_train, _ = self.composition_matrix(train_comps, elements)
        C_val, _ = self.composition_matrix(val_comps, elements)
        data = {
            "inner_idx": inner_idx,
            "val_idx": val_idx,
            "elements": elements,
            "C_train": C_train,
            "C_val": C_val,
            "y_train": self.pool_y[inner_idx],
            "y_val": self.pool_y[val_idx],
            "train_comps": train_comps,
            "val_comps": val_comps,
            "Q_gauge": gm.projection_basis(C_train, "gauge"),
            "rank_C_train": gm.composition_rank(C_train),
        }
        self._n_cache[n_train] = data
        return data

    def build_cache(self, ns: list[int]) -> None:
        # Union over the largest N (nested subsets) + fixed val, once.
        data = self.prepare_n(max(ns))
        structs = [self.pool_x[i] for i in data["inner_idx"] + data["val_idx"]]
        cache_root = Path(self.args.cache_root) / self.cfg["task"]
        self.cache = self.base.ChunkedGraphCache(
            cache_root, chunk_size=1000, lru_chunks=30
        )
        new, adaptive, failed = self.cache.build_missing(
            structs, self.base.CHGNet.load().graph_converter
        )
        print(f"graph cache {cache_root}: new={new} adaptive={adaptive} "
              f"failed={failed}", flush=True)
        if failed > 0:
            raise RuntimeError(f"graph conversion failed for {failed} structures")
        for n in ns:
            d = self.prepare_n(n)
            for key, idxs in (("train_refs", d["inner_idx"]),
                              ("val_refs", d["val_idx"])):
                refs = []
                for i in idxs:
                    s = self.pool_x[i]
                    if not self.cache.has_structure(s):
                        raise RuntimeError(f"structure {i} missing from cache")
                    refs.append(self.cache.ref_for_structure(s))
                d[key] = refs

    def batch_order(self, n_train: int, seed: int) -> dict:
        key = (n_train, seed)
        if key in self._order_cache:
            return self._order_cache[key]
        # Plain seeded permutation: identical across arms for (N, seed) and
        # reproducible across sessions (cache holds all chunks in LRU, so
        # chunk-aware ordering is unnecessary; see MATH.md).
        order = np.random.RandomState(int(seed)).permutation(n_train)
        B = int(self.cfg["batch_size"])
        batches = [order[i:i + B] for i in range(0, n_train, B)]
        C = self.prepare_n(n_train)["C_train"]
        ranks = [gm.composition_rank(C[b]) for b in batches]
        out = {"order": order, "batches": batches, "batch_ranks": ranks}
        self._order_cache[key] = out
        return out

    # -- one run ----------------------------------------------------------
    def run_one(self, run: dict, out_dir: Path) -> dict:
        torch, nn, optim = self.torch, self.nn, self.optim
        cfg = self.cfg
        arm = gm.ARMS[run["arm"]]
        n_train, seed = int(run["n_train"]), int(run["seed"])
        data = self.prepare_n(n_train)
        C_train, C_val = data["C_train"], data["C_val"]
        y_train, y_val = data["y_train"], data["y_val"]
        Q_gauge = data["Q_gauge"]
        t0 = time.perf_counter()

        self.base.set_seed(seed)
        model = self.base.CHGNet.load()
        model.to(self.device)

        # Initial train predictions: alignment fit + s_table initialisation.
        E0, pred_diag = self.base.run_predict_on_refs(
            model, data["train_refs"], self.cache, self.device,
            int(cfg["batch_size"]), return_diagnostics=True,
        )
        if len(E0) != n_train or not np.all(np.isfinite(E0)):
            raise RuntimeError("non-finite initial train predictions")

        # Init mode: frozen config default "fitted" for every aligned arm;
        # CLI override (offset scan) applies to frozen and trainable arms
        # alike.  none_ft is always a = 0.
        init_mode = "zero" if arm.name == "none_ft" else cfg["atomref_init"]
        alignment_info = None
        a0 = np.zeros(len(data["elements"]))
        if init_mode in ("fitted", "perturbed"):
            fit = self.fit_alignment(
                "atomref", data["train_comps"], y_train - E0,
                ridge=float(cfg["alignment_ridge"]),
            )
            assert fit.elements == data["elements"]
            a0 = np.asarray(fit.coefficients, dtype=float)
            alignment_info = fit.to_dict()
        if init_mode == "zero":
            a_init = np.zeros_like(a0)
        elif init_mode == "perturbed":
            a_init, _ = gm.apply_perturbation(
                a0, C_train, float(cfg["perturb_scale"]), int(cfg["perturb_seed"])
            )
        else:
            a_init = a0.copy()

        Q_arm = gm.projection_basis(
            C_train, arm.projection,
            seed=seed * 1000003 + 17 if arm.projection == "random" else None,
        )
        s_table = gm.huber_s(E0 + C_train @ a_init - y_train,
                             float(cfg["huber_delta"]))
        s_age = np.zeros(n_train, dtype=int)

        a_param = torch.tensor(a_init, dtype=torch.float32, device=self.device,
                               requires_grad=bool(arm.atomref_trainable))
        C_train_t = torch.tensor(C_train, dtype=torch.float32, device=self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.float32, device=self.device)
        groups = [{
            "params": [p for p in model.parameters() if p.requires_grad],
            "lr": float(cfg["lr_backbone"]),
            "weight_decay": float(cfg["weight_decay_backbone"]),
        }]
        if arm.atomref_trainable:
            groups.append({
                "params": [a_param],
                "lr": float(cfg["atomref_lr"]),
                "weight_decay": float(cfg["atomref_weight_decay"]),
            })
        optimizer = optim.AdamW(
            groups, betas=tuple(cfg["adam_betas"]), eps=float(cfg["adam_eps"])
        )
        criterion = nn.HuberLoss(delta=float(cfg["huber_delta"]))
        order_info = self.batch_order(n_train, seed)
        batches, batch_ranks = order_info["batches"], order_info["batch_ranks"]

        history: list[dict] = []
        contam_rows: list[dict] = []
        best_mae, best_epoch, no_improve = float("inf"), None, 0
        ckpt_path = out_dir / "best_checkpoint.pt"
        epochs_run = 0
        for epoch in range(1, int(cfg["epochs"]) + 1):
            epochs_run = epoch
            model.train()
            epoch_losses = []
            for bidx, idx in enumerate(batches):
                graphs = [self.cache.load_graph(data["train_refs"][i]) for i in idx]
                bg = self.base.move_graph_batch_to_device(
                    self.collate_graphs(graphs), self.device
                )
                optimizer.zero_grad()
                out = model(bg, task="e")
                E = (out["e"] if isinstance(out, dict) else out).view(-1)
                if E.shape[0] != len(idx) or not torch.all(torch.isfinite(E)):
                    raise RuntimeError(
                        f"bad backbone energy output epoch={epoch} batch={bidx} "
                        f"shape={tuple(E.shape)}"
                    )
                C_b = C_train_t[torch.as_tensor(idx, device=self.device)]
                y_b = y_train_t[torch.as_tensor(idx, device=self.device)]
                pred = E + C_b @ a_param
                huber = criterion(pred, y_b)
                with torch.no_grad():
                    r_np = (pred - y_b).detach().cpu().numpy().astype(float)
                s_b = gm.huber_s(r_np, float(cfg["huber_delta"]))
                s_table[idx] = s_b
                s_age += 1
                s_age[idx] = 0
                # Contamination diagnostics (gauge basis, every arm).
                Qt_s = Q_gauge.T @ s_table
                g_gauge_slice = Q_gauge[idx] @ Qt_s
                ratio_global = float(np.linalg.norm(Qt_s) /
                                     max(np.linalg.norm(s_table), 1e-300))
                ratio_batch = float(np.linalg.norm(g_gauge_slice) /
                                    max(np.linalg.norm(s_b), 1e-300))
                # Arm correction term g = (P s_table)_batch (detached).
                if arm.projection == "none":
                    g = np.zeros(len(idx))
                elif cfg["projection_scope"] == "batch":
                    Q_b = gm.projection_basis(
                        C_train[idx], arm.projection,
                        seed=(seed * 1000003 + epoch * 1009 + bidx)
                        if arm.projection == "random" else None,
                    )
                    g = gm.project(Q_b, s_b)
                elif arm.projection == "gauge":
                    g = g_gauge_slice
                else:
                    g = Q_arm[idx] @ (Q_arm.T @ s_table)
                if arm.projection == "none":
                    loss = huber
                else:
                    g_t = torch.tensor(g, dtype=torch.float32, device=self.device)
                    loss = huber - torch.mean(g_t * E)
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(huber.item()))
                contam_rows.append({
                    "epoch": epoch, "batch": bidx,
                    "contamination_ratio_global": ratio_global,
                    "contamination_ratio_batch": ratio_batch,
                    "grad_E_norm": float(np.linalg.norm(s_b - g) / len(idx)),
                    "s_norm_over_B": float(np.linalg.norm(s_b) / len(idx)),
                    "huber_loss": float(huber.item()),
                    "rank_C_batch": int(batch_ranks[bidx]),
                })
            # Validation (fixed 5,000) with current AtomRef.
            a_now = a_param.detach().cpu().numpy().astype(float)
            val_pred = self.base.run_predict_on_refs(
                model, data["val_refs"], self.cache, self.device,
                int(cfg["batch_size"]),
            ) + C_val @ a_now
            if not np.all(np.isfinite(val_pred)):
                raise RuntimeError(f"NaN validation predictions epoch={epoch}")
            val_mae = float(np.mean(np.abs(val_pred - y_val)))
            history.append({
                "epoch": epoch,
                "train_huber_loss": float(np.mean(epoch_losses)),
                "val_mae": val_mae,
                "atomref_drift_from_init": float(np.linalg.norm(a_now - a_init)),
                "s_table_age_mean": float(np.mean(s_age)),
                "s_table_age_max": int(np.max(s_age)),
            })
            print(f"[{run['arm']} n={n_train} seed={seed}] epoch {epoch} "
                  f"huber={history[-1]['train_huber_loss']:.6f} "
                  f"val_mae={val_mae:.6f}", flush=True)
            if val_mae < best_mae:
                best_mae, best_epoch, no_improve = val_mae, epoch, 0
                torch.save({"model": model.state_dict(), "a": a_now,
                            "epoch": epoch}, ckpt_path)
            else:
                no_improve += 1
                if no_improve >= int(cfg["early_stopping_patience"]):
                    print(f"early stopping at epoch {epoch}", flush=True)
                    break

        # Restore best epoch (backbone + AtomRef together).
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        a_best = np.asarray(ckpt["a"], dtype=float)
        val_backbone = self.base.run_predict_on_refs(
            model, data["val_refs"], self.cache, self.device,
            int(cfg["batch_size"]),
        )
        val_pred = val_backbone + C_val @ a_best
        if not np.all(np.isfinite(val_pred)):
            raise RuntimeError("NaN final validation predictions")
        metrics = self.compute_metrics(y_val, val_pred, data["val_comps"])
        metrics_check = gm.val_metrics(y_val, val_pred)

        # Final contamination / staleness diagnostic on the train split.
        E_final = self.base.run_predict_on_refs(
            model, data["train_refs"], self.cache, self.device,
            int(cfg["batch_size"]),
        )
        s_final = gm.huber_s(E_final + C_train @ a_best - y_train,
                             float(cfg["huber_delta"]))
        p_table = gm.project(Q_gauge, s_table)
        p_final = gm.project(Q_gauge, s_final)
        staleness = float(np.linalg.norm(p_table - p_final) /
                          max(np.linalg.norm(p_final), 1e-300))

        with (out_dir / "preds_val.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["position", "fold_train_index", "y_true", "y_pred",
                        "y_pred_backbone", "atomref_correction"])
            for pos, (yt, yp, yb) in enumerate(zip(y_val, val_pred, val_backbone)):
                w.writerow([pos, int(data["val_idx"][pos]), repr(float(yt)),
                            repr(float(yp)), repr(float(yb)),
                            repr(float(yp - yb))])
        with (out_dir / "contamination.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(contam_rows[0].keys()))
            w.writeheader()
            w.writerows(contam_rows)
        with (out_dir / "history.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

        epoch_ratio = {}
        for epoch in range(1, epochs_run + 1):
            rows = [r for r in contam_rows if r["epoch"] == epoch]
            epoch_ratio[str(epoch)] = {
                "mean_contamination_ratio_global": float(np.mean(
                    [r["contamination_ratio_global"] for r in rows])),
                "mean_contamination_ratio_batch": float(np.mean(
                    [r["contamination_ratio_batch"] for r in rows])),
            }
        result = {
            "status": "completed",
            "arm": arm.name,
            "arm_spec": {
                "projection": arm.projection,
                "atomref_init": init_mode,
                "atomref_trainable": arm.atomref_trainable,
            },
            "n_train": n_train,
            "seed": seed,
            "config": cfg,
            "test_evaluated": False,
            "selection_metric": "fixed_validation_mae",
            "split": {
                "fold": int(cfg["fold"]),
                "split_seed": int(cfg["split_seed"]),
                "fixed_val_size": int(cfg["fixed_val_size"]),
                "train_indices_sha1": indices_hash(data["inner_idx"]),
                "val_indices_sha1": indices_hash(data["val_idx"]),
                "val_indices": [int(i) for i in data["val_idx"]],
                "batch_order_sha1": indices_hash(
                    [int(i) for i in order_info["order"]]),
                "elements": data["elements"],
            },
            "alignment_fit": alignment_info,
            "atomref": {
                "a_init": [float(v) for v in a_init],
                "a_best": [float(v) for v in a_best],
                "drift_best_from_init": float(np.linalg.norm(a_best - a_init)),
            },
            "val_metrics": metrics,
            "val_metrics_recomputed": metrics_check,
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "history": history,
            "contamination": {
                "epoch_means": epoch_ratio,
                "final_global_ratio": gm.contamination_ratio(s_final, Q_gauge),
                "rank_C_train": data["rank_C_train"],
                "projection_dim": int(Q_arm.shape[1]),
                "rank_C_batch_mean": float(np.mean(batch_ranks)),
                "rank_C_batch_min": int(np.min(batch_ranks)),
                "rank_C_batch_max": int(np.max(batch_ranks)),
                "s_table_staleness_rel": staleness,
            },
            "failed_batches": 0,
            "initial_train_prediction": pred_diag,
            "wall_time_sec": time.perf_counter() - t0,
            "versions": {
                "python": sys.version,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "device": str(self.device),
            },
            "files": {
                "preds_val": "preds_val.csv",
                "contamination": "contamination.csv",
                "history": "history.csv",
                "best_checkpoint": "best_checkpoint.pt",
            },
        }
        return result


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    runs = selected_runs(args, cfg)
    if args.dry_run:
        print(json.dumps({"config": cfg, "n_runs": len(runs), "runs": runs},
                         indent=2))
        return 0
    if cfg["projection_scope"] == "batch":
        print("[WARN] projection_scope=batch is degenerate at batch_size=32 "
              "(rank(C_batch)=32 => backbone gradient ~0). Ablation only.",
              flush=True)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    runner = Runner(args, cfg)
    runner.load_pool()
    runner.build_cache(sorted({r["n_train"] for r in runs}))
    summary = []
    for run in runs:
        out_dir = out_root / run_dir_name(run, cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path = out_dir / "results.json"
        if results_path.exists() and not args.force:
            prev = json.loads(results_path.read_text())
            if prev.get("status") == "completed":
                print(f"skip completed {out_dir.name}", flush=True)
                summary.append({"run": run, "status": "skipped_completed",
                                "dir": out_dir.name})
                continue
        try:
            result = runner.run_one(run, out_dir)
        except Exception:
            result = {
                "status": "failed", "arm": run["arm"],
                "n_train": run["n_train"], "seed": run["seed"],
                "config": cfg, "test_evaluated": False,
                "traceback": traceback.format_exc(),
            }
            print(f"FAILED {out_dir.name}\n{result['traceback']}", flush=True)
        results_path.write_text(json.dumps(result, indent=2, default=str))
        summary.append({"run": run, "status": result["status"],
                        "dir": out_dir.name,
                        "val_mae": (result.get("val_metrics") or {}).get("mae")})
    (out_root / "grid_summary.json").write_text(
        json.dumps({"config": cfg, "runs": summary}, indent=2, default=str)
    )
    n_failed = sum(1 for s in summary if s["status"] == "failed")
    print(f"grid done: {len(summary)} runs, {n_failed} failed; "
          f"summary at {out_root / 'grid_summary.json'}", flush=True)
    return 2 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

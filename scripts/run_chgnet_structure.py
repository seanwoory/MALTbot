#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
import hashlib
import inspect
import json
import random
import time
import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from matbench_data import MatbenchBenchmark  # official data+folds, no matbench pkg
from pymatgen.core import Structure
from torch.utils.data import DataLoader, Dataset

try:
    from chgnet.model import CHGNet
except ImportError:
    CHGNet = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import resolve_backbone  # noqa: E402
from energy_alignment import (  # noqa: E402
    ALIGNMENT_MODES,
    AlignmentModel,
    composition_fractions,
    compute_metrics,
    fit_alignment,
    nested_fixed_val_indices,
    record_eligibility,
    resolve_fractions,
    strict_skip_violation,
)


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    freeze_backbone: bool = False
    mode: str = "finetune"  # finetune | pretrained
    # Fraction of the selected train pool held out as inner validation.
    val_ratio: float = 0.1
    early_stopping_patience: int = 5
    # Energy-reference alignment: none | scalar | atomref | composition_head
    alignment_mode: str = "none"
    alignment_ridge: float = 1e-6
    # Strict mode: any failed train batch / skipped structure / NaN
    # prediction aborts the run instead of being silently dropped.
    strict_failures: bool = False
    max_nan_ratio: float = 0.05
    num_workers: int = 0
    alignment_shuffle_seed: int = 1234


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def structure_key(s: Structure) -> str:
    return json.dumps(s.as_dict(), sort_keys=True, ensure_ascii=False)


def structure_hash(s: Structure) -> str:
    return hashlib.sha1(structure_key(s).encode("utf-8")).hexdigest()


def _build_converter_with_cutoff(base_converter, cutoff: float):
    conv_cls = type(base_converter)
    try:
        sig = inspect.signature(conv_cls.__init__)
        kwargs = {}
        for name in sig.parameters:
            if name == "self":
                continue
            if hasattr(base_converter, name):
                kwargs[name] = getattr(base_converter, name)
        for key in ("atom_graph_cutoff", "cutoff", "radius"):
            if key in sig.parameters:
                kwargs[key] = cutoff
        return conv_cls(**kwargs)
    except Exception:
        return conv_cls(atom_graph_cutoff=cutoff)


def convert_structure_with_adaptive_cutoff(structure: Structure, converter, idx: int = -1):
    try:
        return converter(structure), None
    except ValueError as e:
        if "isolated atom" not in str(e).lower():
            raise

    for cutoff in (10.0, 20.0):
        try:
            retry_converter = _build_converter_with_cutoff(converter, cutoff)
            g = retry_converter(structure)
            print(f"[WARN] Adaptive cutoff used for structure idx={idx}: cutoff={cutoff}")
            return g, cutoff
        except ValueError as e:
            if "isolated atom" not in str(e).lower():
                raise
            continue

    raise RuntimeError(f"Graph conversion failed for structure idx={idx} after adaptive cutoffs (10.0, 20.0).")


class ChunkedGraphCache:
    """Disk-backed graph cache with chunked .pt files (e.g., 1000 graphs/file)."""

    def __init__(self, cache_dir: Path, chunk_size: int = 1000, lru_chunks: int = 30):
        self.cache_dir = cache_dir
        self.chunk_size = chunk_size
        self.lru_chunks = lru_chunks
        self.chunks_dir = self.cache_dir / "chunks"
        self.manifest_path = self.cache_dir / "manifest.json"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

        self.key_to_ref: dict[str, tuple[str, int]] = {}
        self._get_chunk_cached = functools.lru_cache(maxsize=self.lru_chunks)(self._load_chunk)

        if self.manifest_path.exists():
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.key_to_ref = {k: (v[0], int(v[1])) for k, v in raw.get("key_to_ref", {}).items()}

    def _save_manifest(self):
        payload = {
            "chunk_size": self.chunk_size,
            "key_to_ref": self.key_to_ref,
        }
        self.manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    def _next_chunk_index(self) -> int:
        files = sorted(self.chunks_dir.glob("chunk_*.pt"))
        if not files:
            return 0
        last = files[-1].stem.split("_")[-1]
        return int(last) + 1

    def build_missing(self, structures: list[Structure], converter) -> tuple[int, int, int]:
        """Convert only missing structures and append to chunk files.
        Returns: (new_count, adaptive_count, failed_count)
        """
        buffer_graphs: list[Any] = []
        buffer_keys: list[str] = []
        new_count = 0
        adaptive_count = 0
        failed_count = 0
        chunk_idx = self._next_chunk_index()

        def flush_buffer():
            nonlocal chunk_idx, buffer_graphs, buffer_keys
            if not buffer_graphs:
                return
            chunk_file = f"chunk_{chunk_idx:05d}.pt"
            out = self.chunks_dir / chunk_file
            torch.save({"keys": buffer_keys, "graphs": buffer_graphs}, out)
            for i, k in enumerate(buffer_keys):
                self.key_to_ref[k] = (chunk_file, i)
            chunk_idx += 1
            buffer_graphs = []
            buffer_keys = []

        for i, s in enumerate(structures):
            k = structure_hash(s)
            if k in self.key_to_ref:
                continue
            try:
                g, used = convert_structure_with_adaptive_cutoff(s, converter, i)
            except Exception as e:
                failed_count += 1
                print(f"[WARN] graph conversion failed idx={i}, key={k[:12]}...: {e} (skip)")
                continue

            buffer_graphs.append(g)
            buffer_keys.append(k)
            new_count += 1
            if used is not None:
                adaptive_count += 1
            if len(buffer_graphs) >= self.chunk_size:
                flush_buffer()

        flush_buffer()
        if new_count > 0:
            self._save_manifest()
        return new_count, adaptive_count, failed_count

    def has_structure(self, s: Structure) -> bool:
        return structure_hash(s) in self.key_to_ref

    def ref_for_structure(self, s: Structure) -> tuple[str, int]:
        k = structure_hash(s)
        if k not in self.key_to_ref:
            raise KeyError("Structure missing from chunk cache")
        return self.key_to_ref[k]

    def _load_chunk(self, chunk_file: str):
        payload = torch.load(self.chunks_dir / chunk_file, map_location="cpu", weights_only=False)
        return payload["graphs"]

    def load_graph(self, ref: tuple[str, int]):
        chunk_file, offset = ref
        return self._get_chunk_cached(chunk_file)[offset]


def move_graph_batch_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if hasattr(obj, "to"):
        try:
            return obj.to(device)
        except Exception:
            pass
    if isinstance(obj, list):
        return [move_graph_batch_to_device(x, device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(move_graph_batch_to_device(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: move_graph_batch_to_device(v, device) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        try:
            for k, v in obj.__dict__.items():
                setattr(obj, k, move_graph_batch_to_device(v, device))
        except Exception:
            pass
    return obj


class GraphChunkDataset(Dataset):
    def __init__(self, refs: list[tuple[str, int]], targets: list[float], cache: ChunkedGraphCache):
        self.refs = refs
        self.targets = targets
        self.cache = cache

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, idx):
        g = self.cache.load_graph(self.refs[idx])
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return g, y


def chunk_aware_shuffle(refs: list[tuple[str, int]], targets: list[float]) -> tuple[list[tuple[str, int]], list[float]]:
    buckets: dict[str, list[tuple[tuple[str, int], float]]] = {}
    for r, t in zip(refs, targets):
        buckets.setdefault(r[0], []).append((r, t))
    chunk_files = list(buckets.keys())
    random.shuffle(chunk_files)

    out_refs: list[tuple[str, int]] = []
    out_targets: list[float] = []
    for cf in chunk_files:
        pairs = buckets[cf]
        random.shuffle(pairs)
        for r, t in pairs:
            out_refs.append(r)
            out_targets.append(t)
    return out_refs, out_targets


def collate_or_fallback(batch):
    graphs, targets = zip(*batch)
    try:
        from chgnet.data.loader import collate_graphs

        return collate_graphs(list(graphs)), torch.stack(targets)
    except Exception:
        return list(graphs), torch.stack(targets)


def run_predict_on_refs(model, refs: list[tuple[str, int]], cache: ChunkedGraphCache, device: torch.device, batch_size: int, return_diagnostics: bool = False):
    model.eval()
    preds: list[float] = []
    diagnostics = {"failed_batches": 0, "failed_items": 0, "total_batches": 0}
    with torch.no_grad():
        for i in range(0, len(refs), batch_size):
            diagnostics["total_batches"] += 1
            chunk_refs = refs[i : i + batch_size]
            try:
                chunk_graphs = [cache.load_graph(r) for r in chunk_refs]

                if hasattr(model, "predict_graph"):
                    chunk_graphs = move_graph_batch_to_device(chunk_graphs, device)
                    out = model.predict_graph(chunk_graphs, task="e")
                    if isinstance(out, list):
                        for r in out:
                            if isinstance(r, dict):
                                v = r.get("e", r.get("energy"))
                                if v is None:
                                    raise KeyError("predict_graph dict response missing 'e'/'energy'")
                                preds.append(float(v))
                            else:
                                preds.append(float(r))
                    elif isinstance(out, dict):
                        v = out.get("e", out.get("energy"))
                        if v is None:
                            raise KeyError("predict_graph dict response missing 'e'/'energy'")
                        preds.append(float(v))
                    else:
                        preds.extend([float(x) for x in np.array(out).reshape(-1)])
                else:
                    bg, _ = collate_or_fallback([(g, 0.0) for g in chunk_graphs])
                    bg = move_graph_batch_to_device(bg, device)
                    out = model(bg, task="e")
                    pe = out["e"] if isinstance(out, dict) else out
                    preds.extend([float(x) for x in np.array(pe.detach().cpu()).reshape(-1)])
            except Exception as e:
                diagnostics["failed_batches"] += 1
                print(f"[WARN] prediction batch failed at offset {i}: {e}")
                # Per-item fallback to avoid full-run crash.
                for rref in chunk_refs:
                    try:
                        g = cache.load_graph(rref)
                        if hasattr(model, "predict_graph"):
                            gout = model.predict_graph(move_graph_batch_to_device([g], device), task="e")
                            if isinstance(gout, list):
                                gr = gout[0]
                            else:
                                gr = gout
                            if isinstance(gr, dict):
                                v = gr.get("e", gr.get("energy"))
                                if v is None:
                                    raise KeyError("single-item predict missing 'e'/'energy'")
                                preds.append(float(v))
                            else:
                                preds.append(float(gr))
                        else:
                            bg, _ = collate_or_fallback([(g, 0.0)])
                            bg = move_graph_batch_to_device(bg, device)
                            out = model(bg, task="e")
                            pe = out["e"] if isinstance(out, dict) else out
                            preds.append(float(np.array(pe.detach().cpu()).reshape(-1)[0]))
                    except Exception as e2:
                        diagnostics["failed_items"] += 1
                        print(f"[WARN] prediction item fallback failed: {e2}")
                        preds.append(float("nan"))
    result = np.array(preds)
    if return_diagnostics:
        return result, diagnostics
    return result


def train_one_fold(
    model,
    train_refs: list[tuple[str, int]],
    train_targets: list[float],
    cache: ChunkedGraphCache,
    cfg: TrainConfig,
    device: torch.device,
    history_csv: Path,
    ckpt_path: Path,
    train_compositions: list[dict[str, float]] | None = None,
    split_seed: int = 42,
    fixed_val_positions: list[int] | None = None,
) -> dict:
    """Train one fold; return diagnostics incl. split indices and alignment.

    The inner train/val split uses ``split_seed`` only, so changing the
    training seed does not move the split.  Alignment is fit on the inner
    train split only (never on validation or test).
    """
    diagnostics: dict[str, Any] = {
        "alignment": AlignmentModel(mode=cfg.alignment_mode).to_dict(),
        "failed_train_batches": 0,
        "total_train_batches": 0,
        "best_val_mae": None,
        "best_epoch": None,
        "epochs_run": 0,
        "val_metrics": None,
        "dummy_val_mae": None,
        "trainable_params": None,
        "total_params": None,
        "wall_time_sec": None,
    }
    fold_t0 = time.perf_counter()
    n = len(train_refs)
    if fixed_val_positions is not None:
        # Fixed validation set shared across scaling points (see
        # energy_alignment.nested_fixed_val_indices); positions index into
        # the selected train pool passed in by the caller.
        val_set = set(int(i) for i in fixed_val_positions)
        val_idx = np.array(sorted(val_set), dtype=int)
        tr_idx = np.array([i for i in range(n) if i not in val_set], dtype=int)
        if len(tr_idx) == 0 or len(val_idx) == 0:
            raise ValueError("fixed_val_positions leaves empty train or val split")
    else:
        rng = np.random.RandomState(split_seed)
        idx = rng.permutation(n)
        val_n = max(1, int(cfg.val_ratio * n)) if n > 1 else 0
        val_idx = idx[:val_n]
        tr_idx = idx[val_n:] if len(idx[val_n:]) > 0 else idx[:val_n]
    diagnostics["inner_train_positions"] = [int(i) for i in tr_idx]
    diagnostics["inner_val_positions"] = [int(i) for i in val_idx]
    diagnostics["n_inner_train"] = int(len(tr_idx))
    diagnostics["n_inner_val"] = int(len(val_idx))

    compositions = train_compositions or [{} for _ in range(n)]

    tr_refs0 = [train_refs[i] for i in tr_idx]
    tr_targets0 = [train_targets[i] for i in tr_idx]
    tr_compositions0 = [compositions[i] for i in tr_idx]
    va_refs0 = [train_refs[i] for i in val_idx]
    va_targets0 = [train_targets[i] for i in val_idx]
    va_compositions0 = [compositions[i] for i in val_idx]
    diagnostics["dummy_val_mae"] = float(
        np.mean(np.abs(np.asarray(va_targets0, dtype=float) - np.mean(tr_targets0)))
    )
    diagnostics["total_params"] = int(sum(p.numel() for p in model.parameters()))
    diagnostics["trainable_params"] = 0

    if cfg.mode == "pretrained" or cfg.epochs == 0:
        # Zero-shot (H1): no gradient training.  Alignment is fit on the
        # inner train split only and scored on the held-out validation set,
        # so the fit size is exactly len(tr_idx) and val is never fit on.
        alignment = AlignmentModel(mode=cfg.alignment_mode)
        if cfg.alignment_mode in ("scalar", "atomref", "shuffled_atomref"):
            base_pred, pred_diag = run_predict_on_refs(
                model, tr_refs0, cache, device, cfg.batch_size,
                return_diagnostics=True,
            )
            diagnostics["alignment_fit_prediction"] = pred_diag
            alignment = fit_alignment(
                cfg.alignment_mode,
                tr_compositions0,
                np.asarray(tr_targets0, dtype=float) - base_pred,
                ridge=cfg.alignment_ridge,
                shuffle_seed=cfg.alignment_shuffle_seed,
            )
            print(
                f"ALIGNMENT mode={alignment.mode} fit_n={alignment.fit_n} "
                f"residual_mae {alignment.fit_residual_mae_before:.6f} -> "
                f"{alignment.fit_residual_mae_after:.6f}"
            )
        diagnostics["alignment"] = alignment.to_dict()
        diagnostics["_alignment_model"] = alignment
        va_pred, va_diag = run_predict_on_refs(
            model, va_refs0, cache, device, cfg.batch_size,
            return_diagnostics=True,
        )
        va_pred = va_pred + alignment.correction(va_compositions0)
        diagnostics["val_prediction"] = va_diag
        diagnostics["val_metrics"] = compute_metrics(
            va_targets0, va_pred, va_compositions0
        )
        diagnostics["best_val_mae"] = diagnostics["val_metrics"]["mae"]
        diagnostics["_val_pred"] = [float(v) for v in va_pred]
        diagnostics["_val_true"] = [float(v) for v in va_targets0]
        diagnostics["best_epoch"] = 0
        diagnostics["wall_time_sec"] = time.perf_counter() - fold_t0
        history_csv.parent.mkdir(parents=True, exist_ok=True)
        with history_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["epoch", "train_loss", "val_loss", "val_mae", "val_nan", "failed_train_batches"],
            )
            w.writeheader()
        print(f"ZERO_SHOT val_mae={diagnostics['best_val_mae']:.6f} fit_n={alignment.fit_n}")
        return diagnostics

    if cfg.freeze_backbone:
        print("Freezing backbone (keeping readout/composition/mlp trainable)...")
        for name, param in model.named_parameters():
            if any(x in name for x in ["readout", "composition", "mlp"]):
                param.requires_grad = True
            else:
                param.requires_grad = False

    tr_refs = [train_refs[i] for i in tr_idx]
    tr_targets_raw = [train_targets[i] for i in tr_idx]
    tr_compositions = [compositions[i] for i in tr_idx]
    va_refs = [train_refs[i] for i in val_idx]
    va_targets = [train_targets[i] for i in val_idx]
    va_compositions = [compositions[i] for i in val_idx]

    # Fit energy-reference alignment on inner-train residuals only, then
    # train against shifted targets y - c(composition).
    alignment = AlignmentModel(mode=cfg.alignment_mode)
    if cfg.alignment_mode in ("scalar", "atomref", "shuffled_atomref"):
        base_pred, pred_diag = run_predict_on_refs(
            model, tr_refs, cache, device, cfg.batch_size,
            return_diagnostics=True,
        )
        diagnostics["alignment_fit_prediction"] = pred_diag
        alignment = fit_alignment(
            cfg.alignment_mode,
            tr_compositions,
            np.asarray(tr_targets_raw, dtype=float) - base_pred,
            ridge=cfg.alignment_ridge,
            shuffle_seed=cfg.alignment_shuffle_seed,
        )
        print(
            f"ALIGNMENT mode={alignment.mode} fit_n={alignment.fit_n} "
            f"residual_mae {alignment.fit_residual_mae_before:.6f} -> "
            f"{alignment.fit_residual_mae_after:.6f}"
        )
    diagnostics["alignment"] = alignment.to_dict()
    diagnostics["_alignment_model"] = alignment
    tr_shifts = alignment.correction(tr_compositions)
    va_shifts = alignment.correction(va_compositions)
    tr_targets = [float(y - c) for y, c in zip(tr_targets_raw, tr_shifts)]

    print(f"EFFECTIVE_SPLIT n_train={len(tr_refs)} n_val={len(va_refs)}")

    # Chunk-aware ordering to reduce Drive I/O thrashing.
    tr_refs, tr_targets = chunk_aware_shuffle(tr_refs, tr_targets)

    train_loader = DataLoader(
        GraphChunkDataset(tr_refs, tr_targets, cache),
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=collate_or_fallback,
        num_workers=cfg.num_workers,
    )

    diagnostics["trainable_params"] = int(
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )
    diagnostics["total_params"] = int(sum(p.numel() for p in model.parameters()))

    criterion = nn.HuberLoss()
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_mae = float("inf")
    rows = []
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    no_improve_epochs = 0

    fold_start = time.perf_counter()
    for ep in range(1, cfg.epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        losses = []
        for bidx, (bg, y) in enumerate(train_loader):
            diagnostics["total_train_batches"] += 1
            try:
                bg = move_graph_batch_to_device(bg, device)
                y = y.to(device)
                optimizer.zero_grad()
                out = model(bg, task="e")
                pe = out["e"] if isinstance(out, dict) else out
                loss = criterion(pe.view(-1), y.view(-1))
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            except Exception as e:
                diagnostics["failed_train_batches"] += 1
                print(f"[WARN] train batch failed (epoch={ep}, batch={bidx}): {e}")
                if cfg.strict_failures:
                    raise RuntimeError(
                        f"strict_failures: train batch failed "
                        f"(epoch={ep}, batch={bidx}): {e}"
                    ) from e
                continue

        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_pred = run_predict_on_refs(model, va_refs, cache, device, cfg.batch_size) + va_shifts
        val_true = np.array(va_targets, dtype=float)
        mask = np.isfinite(val_pred)
        if np.any(mask):
            val_mae = float(np.mean(np.abs(val_pred[mask] - val_true[mask])))
            val_loss = val_mae
        else:
            val_mae = float("inf")
            val_loss = float("inf")

        val_nan = int((~mask).sum())
        if cfg.strict_failures and val_nan > 0:
            raise RuntimeError(
                f"strict_failures: {val_nan} NaN validation predictions at epoch {ep}"
            )
        rows.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss, "val_mae": val_mae, "val_nan": val_nan, "failed_train_batches": diagnostics["failed_train_batches"]})
        diagnostics["epochs_run"] = ep

        ep_time = time.perf_counter() - ep_start
        elapsed = time.perf_counter() - fold_start
        avg_ep = elapsed / ep
        eta_sec = max(0.0, (cfg.epochs - ep) * avg_ep)
        eta_min = eta_sec / 60.0
        print(
            f"Epoch {ep}/{cfg.epochs} - Loss: {train_loss:.6f} - Val MAE: {val_mae:.6f} "
            f"- Time: {ep_time:.1f}s - ETA: {eta_min:.1f} mins remaining for this fold"
        )

        if val_mae < best_mae:
            best_mae = val_mae
            diagnostics["best_val_mae"] = float(val_mae)
            diagnostics["best_epoch"] = ep
            no_improve_epochs = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= max(1, cfg.early_stopping_patience):
                print(
                    f"Early stopping at epoch {ep}: no val MAE improvement for "
                    f"{cfg.early_stopping_patience} epochs"
                )
                break

    with history_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_mae", "val_nan", "failed_train_batches"])
        w.writeheader()
        w.writerows(rows)

    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    final_val_pred, final_val_diag = run_predict_on_refs(
        model, va_refs, cache, device, cfg.batch_size, return_diagnostics=True
    )
    final_val_pred = final_val_pred + va_shifts
    diagnostics["val_prediction"] = final_val_diag
    diagnostics["val_metrics"] = compute_metrics(
        va_targets, final_val_pred, va_compositions
    )
    diagnostics["_val_pred"] = [float(v) for v in final_val_pred]
    diagnostics["_val_true"] = [float(v) for v in va_targets]
    diagnostics["wall_time_sec"] = time.perf_counter() - fold_t0
    return diagnostics


def resolve_out_dir(cfg_raw: dict) -> Path:
    date_str = cfg_raw.get("date") or datetime.now().astimezone().strftime("%Y-%m-%d")
    run_name = cfg_raw.get("run_name", "chgnet_structure")
    out_root = Path(cfg_raw.get("output_root", "results/daily"))
    return out_root / date_str / run_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    if CHGNet is None:
        raise RuntimeError("CHGNet is not installed. Please install it first (`pip install chgnet`).")

    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    cfg_raw = yaml.safe_load(cfg_path.read_text())

    seed = int(cfg_raw.get("seed", 42))
    set_seed(seed)

    task_name = cfg_raw["task"]["name"]

    # Strict config validation: prevent silent heavy default runs.
    has_training = "training" in cfg_raw
    has_extras = "training_extras" in cfg_raw
    has_params = "params" in cfg_raw
    is_baseline_cfg = cfg_path.name in {"chgnet_mp_e_form.yaml", "run_chgnet_structure.yaml"}
    if not (has_training or has_params) and not is_baseline_cfg:
        raise ValueError(
            "Experiment config missing params/training keys. "
            "Aborting to prevent silent heavy default run."
        )

    params_dict = cfg_raw.get("params", {})
    train_dict = cfg_raw.get("training", params_dict)
    extras = cfg_raw.get("training_extras", params_dict)

    # Single-application fraction semantics (see energy_alignment.resolve_fractions).
    fraction_params = {**train_dict, **extras}
    fractions = resolve_fractions(fraction_params)
    if fractions["ignored_legacy_keys"]:
        print(
            "[WARN] ignoring legacy fraction keys "
            f"{fractions['ignored_legacy_keys']} (historical double subsampling); "
            f"using {fractions}"
        )
    alignment_mode = str(extras.get("alignment_mode", train_dict.get("alignment_mode", "none")))
    if alignment_mode not in ALIGNMENT_MODES:
        raise ValueError(f"alignment_mode must be one of {ALIGNMENT_MODES}")
    record_mode = str(extras.get("record_mode", train_dict.get("record_mode", "auto")))
    split_seed = int(extras.get("split_seed", train_dict.get("split_seed", seed)))
    # Scaling protocol: exact inner-train size + one fixed validation set
    # shared by every N (nested subsets).  skip_test_eval keeps the test set
    # untouched (not even cached) until the single final evaluation.
    train_pool_size = extras.get("train_pool_size", train_dict.get("train_pool_size"))
    train_pool_size = int(train_pool_size) if train_pool_size is not None else None
    fixed_val_size = extras.get("fixed_val_size", train_dict.get("fixed_val_size"))
    fixed_val_size = int(fixed_val_size) if fixed_val_size is not None else None
    if (train_pool_size is None) != (fixed_val_size is None):
        raise ValueError("train_pool_size and fixed_val_size must be set together")
    skip_test_eval = bool(extras.get("skip_test_eval", train_dict.get("skip_test_eval", False)))
    backbone = resolve_backbone(extras.get("backbone", train_dict.get("backbone", "chgnet")))
    if skip_test_eval and record_mode == "require":
        raise ValueError("skip_test_eval is incompatible with record_mode=require")

    cfg = TrainConfig(
        epochs=int(train_dict.get("epochs", 20)),
        batch_size=int(train_dict.get("batch_size", 64)),
        lr=float(train_dict.get("lr", 1e-4)),
        weight_decay=float(train_dict.get("weight_decay", 1e-5)),
        freeze_backbone=bool(extras.get("freeze_backbone", False)),
        mode=str(extras.get("mode", "finetune")),
        val_ratio=fractions["val_ratio"],
        early_stopping_patience=int(extras.get("early_stopping_patience", train_dict.get("early_stopping_patience", 5))),
        alignment_mode=alignment_mode,
        alignment_ridge=float(extras.get("alignment_ridge", train_dict.get("alignment_ridge", 1e-6))),
        strict_failures=bool(extras.get("strict_failures", train_dict.get("strict_failures", False))),
        max_nan_ratio=float(extras.get("max_nan_ratio", train_dict.get("max_nan_ratio", 0.05))),
        num_workers=int(extras.get("num_workers", train_dict.get("num_workers", 0))),
        alignment_shuffle_seed=int(extras.get("alignment_shuffle_seed", train_dict.get("alignment_shuffle_seed", 1234))),
    )

    run_name = str(cfg_raw.get("run_name", ""))
    if "chgnet_head_finetune_freeze" in run_name and not cfg.freeze_backbone:
        print("[WARN] forcing freeze_backbone=True for chgnet_head_finetune_freeze")
        cfg.freeze_backbone = True

    print(
        "EFFECTIVE_CONFIG "
        f"task={task_name} epochs={cfg.epochs} batch_size={cfg.batch_size} "
        f"lr={cfg.lr} wd={cfg.weight_decay} freeze_backbone={cfg.freeze_backbone} "
        f"mode={cfg.mode} data_fraction={fractions['data_fraction']} "
        f"test_fraction={fractions['test_fraction']} val_ratio={cfg.val_ratio} "
        f"alignment_mode={cfg.alignment_mode} strict_failures={cfg.strict_failures} "
        f"record_mode={record_mode} seed={seed} split_seed={split_seed} "
        f"early_stopping_patience={cfg.early_stopping_patience} "
        f"train_pool_size={train_pool_size} fixed_val_size={fixed_val_size} "
        f"skip_test_eval={skip_test_eval}"
    )

    device_cfg = cfg_raw.get("runtime", {}).get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() and device_cfg == "auto" else "cpu")
    print(f"Using device: {device}")

    mb = MatbenchBenchmark(subset=[task_name], autoload=False)
    task = next(iter(mb.tasks))
    task.load()

    folds = cfg_raw.get("task", {}).get("folds", "all")
    if folds == "all":
        folds_to_run = task.folds
    else:
        folds_to_run = folds if isinstance(folds, list) else [folds]
        normalized = []
        for f in folds_to_run:
            if isinstance(f, str) and f.startswith("fold_"):
                try:
                    normalized.append(int(f.split("_", 1)[1]))
                    continue
                except Exception:
                    pass
            normalized.append(f)
        folds_to_run = normalized

    chunk_size = int(extras.get("graph_cache_chunk_size", 1000))
    lru_chunks = int(extras.get("graph_cache_lru_chunks", 30))
    # Cache location: explicit cache_root / MALTBOT_CACHE_ROOT wins; then
    # cache_location=local|drive; default "auto" keeps legacy behaviour
    # (Drive when mounted).  Prefer local SSD on Colab for training speed.
    cache_root_cfg = extras.get("cache_root") or os.getenv("MALTBOT_CACHE_ROOT")
    cache_location = str(extras.get("cache_location", "auto")).lower()
    drive_root = Path("/content/drive/MyDrive")
    if cache_root_cfg:
        cache_root = Path(str(cache_root_cfg))
    elif cache_location == "local":
        cache_root = Path("/content/maltbot_cache/chgnet_graph_cache") if Path("/content").exists() else Path("data/chgnet_graph_cache")
    elif cache_location == "drive" or (cache_location == "auto" and drive_root.exists()):
        cache_root = drive_root / "MALTbot-cache" / "chgnet_graph_cache"
    else:
        cache_root = Path("data/chgnet_graph_cache")
    print(f"[cache] Using cache root: {cache_root} (cache_location={cache_location})")
    graph_cache = ChunkedGraphCache(cache_root / task_name, chunk_size=chunk_size, lru_chunks=lru_chunks)
    print(f"[cache] chunk_size={chunk_size} lru_chunks={lru_chunks}")

    converter_model = CHGNet.load()
    converter = converter_model.graph_converter

    fold_payload = {}
    all_structs = []
    data_fraction = fractions["data_fraction"]
    test_fraction = fractions["test_fraction"]
    if "cache_fraction" in extras:
        print(
            "[WARN] cache_fraction is deprecated and ignored: the cache is "
            "built for exactly the selected train/test structures."
        )
    print(
        "EFFECTIVE_CONFIG_EXT "
        f"folds={folds_to_run} data_fraction={data_fraction} "
        f"test_fraction={test_fraction} cache_root={cache_root} "
        f"freeze_backbone={cfg.freeze_backbone}"
    )
    if str(cache_root).startswith("/content/drive"):
        print("[WARN] cache_root is on Drive; prefer cache_location=local for training speed.")

    for fold in folds_to_run:
        tr_x, tr_y = task.get_train_and_val_data(fold)
        te_x = task.get_test_data(fold, include_target=False)
        _, te_y = task.get_test_data(fold, include_target=True)
        ids = list(getattr(te_y, "index", range(len(te_y))))

        tr_x = list(tr_x)
        tr_y = [float(v) for v in tr_y]
        te_x = list(te_x)
        te_y = [float(v) for v in te_y]
        ids = [str(x) for x in ids]
        full_train_len = len(tr_y)
        full_test_len = len(te_y)
        train_indices = list(range(full_train_len))
        test_indices = list(range(full_test_len))
        val_indices: list[int] = []
        # Deterministic selection, independent of global RNG state.
        select_rng = np.random.RandomState(split_seed + int(fold) * 100003)
        if train_pool_size is not None:
            # Nested scaling subset + fixed validation (order preserved:
            # train block first, then the shared validation block).
            inner_train_idx, val_indices = nested_fixed_val_indices(
                full_train_len, train_pool_size, fixed_val_size,
                split_seed=split_seed, fold=int(fold),
            )
            train_indices = inner_train_idx + val_indices
        elif data_fraction < 1.0 and full_train_len > 0:
            keep = max(1, int(full_train_len * data_fraction))
            train_indices = sorted(select_rng.choice(full_train_len, size=keep, replace=False).tolist())
        if test_fraction < 1.0 and full_test_len > 0:
            keep = max(1, int(full_test_len * test_fraction))
            test_indices = sorted(select_rng.choice(full_test_len, size=keep, replace=False).tolist())
        tr_x = [tr_x[i] for i in train_indices]
        tr_y = [tr_y[i] for i in train_indices]
        te_x = [te_x[i] for i in test_indices]
        te_y = [te_y[i] for i in test_indices]
        ids = [ids[i] for i in test_indices]

        fold_payload[fold] = {
            "train_x": tr_x,
            "train_y": tr_y,
            "test_x": te_x,
            "test_y": te_y,
            "test_ids": ids,
            "full_train_len": full_train_len,
            "full_test_len": full_test_len,
            "train_indices": train_indices,
            "test_indices": test_indices,
            "val_indices": val_indices,
        }
        all_structs.extend(tr_x)
        if not skip_test_eval:
            all_structs.extend(te_x)

    print(f"Building/updating chunked graph cache (chunk_size={chunk_size}) ...")
    new_count, adaptive_count, failed_count = graph_cache.build_missing(all_structs, converter)
    print(
        f"Chunked graph cache ready: {graph_cache.cache_dir} "
        f"(new={new_count}, adaptive={adaptive_count}, failed={failed_count})"
    )

    out_dir = resolve_out_dir(cfg_raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_mae = {}
    fold_record_meta = {}
    fold_diagnostics = {}
    any_recorded = False
    for fold in folds_to_run:
        print(f"\n--- Starting Fold: {fold} ---")
        payload = fold_payload[fold]

        # Skip any structures that failed conversion during cache build.
        train_pairs = [(s, y) for s, y in zip(payload["train_x"], payload["train_y"]) if graph_cache.has_structure(s)]
        skipped_train = len(payload["train_x"]) - len(train_pairs)
        if skipped_train > 0:
            print(f"[WARN] fold={fold} skipped train structures missing in cache: {skipped_train}")

        test_pairs = [
            (s, y, sid)
            for s, y, sid in zip(payload["test_x"], payload["test_y"], payload["test_ids"])
            if graph_cache.has_structure(s)
        ]
        skipped_test = len(payload["test_x"]) - len(test_pairs)
        if skipped_test > 0 and not skip_test_eval:
            print(f"[WARN] fold={fold} skipped test structures missing in cache: {skipped_test}")

        # With skip_test_eval the test set is deliberately never cached,
        # so skipped_test == full test size is expected, not a failure.
        # Train/val skips (and NaN, checked elsewhere) stay strict.
        violation = strict_skip_violation(
            skipped_train=skipped_train,
            skipped_test=skipped_test,
            skip_test_eval=skip_test_eval,
        )
        if cfg.strict_failures and violation is not None:
            raise RuntimeError(
                f"strict_failures: fold={fold} skipped structures ({violation})"
            )
        if len(train_pairs) == 0 or (not skip_test_eval and len(test_pairs) == 0):
            raise RuntimeError(
                f"fold={fold} has no usable data after cache filtering "
                f"(train={len(train_pairs)}, test={len(test_pairs)})."
            )
        # Positions of the fixed validation block inside train_pairs.  Cache
        # skips would shift positions, so strict_failures (required by the
        # scaling configs) must already have aborted above if any occurred.
        fixed_val_positions = None
        if payload.get("val_indices"):
            if skipped_train > 0:
                raise RuntimeError(
                    "fixed validation protocol requires zero skipped train "
                    f"structures, got {skipped_train}"
                )
            fixed_val_positions = list(
                range(len(train_pairs) - len(payload["val_indices"]), len(train_pairs))
            )

        print(f"EFFECTIVE_FOLD_DATA fold={fold} n_train={len(train_pairs)} n_test={len(test_pairs)}")

        train_refs = [graph_cache.ref_for_structure(s) for s, _ in train_pairs]
        train_targets = [y for _, y in train_pairs]
        test_refs = [graph_cache.ref_for_structure(s) for s, _, _ in test_pairs]
        test_targets = [y for _, y, _ in test_pairs]
        test_ids = [sid for _, _, sid in test_pairs]

        model = CHGNet.load()
        model.to(device)

        fold_tag = str(fold).replace("/", "_")
        history_csv = out_dir / f"history_fold_{fold_tag}.csv"
        ckpt_path = out_dir / f"model_fold_{fold_tag}.pth"

        train_compositions = [composition_fractions(s) for s, _ in train_pairs]
        test_compositions = [composition_fractions(s) for s, _, _ in test_pairs]
        diagnostics = train_one_fold(
            model,
            train_refs,
            train_targets,
            graph_cache,
            cfg,
            device,
            history_csv,
            ckpt_path,
            train_compositions=train_compositions,
            split_seed=split_seed,
            fixed_val_positions=fixed_val_positions,
        )
        alignment_model = diagnostics.pop("_alignment_model", AlignmentModel(mode=cfg.alignment_mode))
        val_pred_list = diagnostics.pop("_val_pred", None)
        val_true_list = diagnostics.pop("_val_true", None)
        if val_pred_list is not None and val_true_list is not None:
            val_preds_csv = out_dir / f"preds_val_fold_{fold_tag}.csv"
            with val_preds_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["position", "y_true", "y_pred"])
                for pos, (yt, yp) in enumerate(zip(val_true_list, val_pred_list)):
                    w.writerow([pos, yt, yp])

        if skip_test_eval:
            # Validation-only run: test set stays untouched for the single
            # final evaluation.  Headline metric is validation MAE.
            preds = np.array([], dtype=float)
            diagnostics["test_prediction"] = None
            diagnostics["test_metrics"] = None
            diagnostics["skipped_train"] = skipped_train
            diagnostics["skipped_test"] = 0
            fold_diagnostics[str(fold)] = diagnostics
            val_mae = (diagnostics.get("val_metrics") or {}).get("mae")
            fold_mae[fold] = float(val_mae) if val_mae is not None else float("inf")
            fold_record_meta[str(fold)] = {
                "matbench_recorded": False,
                "record_skip_reason": "skip_test_eval (validation-only run)",
                "record_mode": record_mode,
                "full_test_len": int(payload.get("full_test_len", 0)),
                "effective_test_len": 0,
                "skipped_test": 0,
                "nan_count": 0,
            }
            split_payload = {
                "fold": fold,
                "seed": seed,
                "split_seed": split_seed,
                "data_fraction": data_fraction,
                "test_fraction": test_fraction,
                "full_train_len": payload["full_train_len"],
                "full_test_len": payload["full_test_len"],
                "selected_train_indices": payload["train_indices"],
                "fixed_val_indices": payload.get("val_indices") or None,
                "train_pool_size": train_pool_size,
                "fixed_val_size": fixed_val_size,
                "skip_test_eval": True,
                "selected_test_indices": None,
                "selected_test_ids": None,
                "inner_train_positions": diagnostics.get("inner_train_positions"),
                "inner_val_positions": diagnostics.get("inner_val_positions"),
                "selection_metric": "inner_validation_mae",
                "test_used_for_selection": False,
                "test_evaluated": False,
            }
            (out_dir / f"split_fold_{fold_tag}.json").write_text(
                json.dumps(split_payload, indent=2), encoding="utf-8"
            )
            print(f"Fold {fold} validation MAE: {fold_mae[fold]:.6f} (test skipped)")
            continue
        preds, pred_diag = run_predict_on_refs(
            model, test_refs, graph_cache, device, cfg.batch_size,
            return_diagnostics=True,
        )
        preds = preds + alignment_model.correction(test_compositions)
        diagnostics["test_prediction"] = pred_diag
        diagnostics["test_metrics"] = compute_metrics(
            test_targets, preds, test_compositions
        )
        diagnostics["skipped_train"] = skipped_train
        diagnostics["skipped_test"] = skipped_test
        # Persist exact split provenance for reproducibility.
        split_payload = {
            "fold": fold,
            "seed": seed,
            "split_seed": split_seed,
            "data_fraction": data_fraction,
            "test_fraction": test_fraction,
            "full_train_len": payload["full_train_len"],
            "full_test_len": payload["full_test_len"],
            "selected_train_indices": payload["train_indices"],
            "fixed_val_indices": payload.get("val_indices") or None,
            "train_pool_size": train_pool_size,
            "fixed_val_size": fixed_val_size,
            "skip_test_eval": skip_test_eval,
            "selected_test_indices": payload["test_indices"],
            "selected_test_ids": payload["test_ids"],
            "inner_train_positions": diagnostics.get("inner_train_positions"),
            "inner_val_positions": diagnostics.get("inner_val_positions"),
            "selection_metric": "inner_validation_mae",
            "test_used_for_selection": False,
        }
        (out_dir / f"split_fold_{fold_tag}.json").write_text(
            json.dumps(split_payload, indent=2), encoding="utf-8"
        )
        fold_diagnostics[str(fold)] = diagnostics

        full_test_len = int(payload.get("full_test_len", len(test_targets)))
        effective_test_len = len(test_targets)
        y_true_tmp = np.array(test_targets, dtype=float)
        nan_count_pre = int((~np.isfinite(preds)).sum())
        should_record, skip_reason = record_eligibility(
            record_mode=record_mode,
            test_fraction=test_fraction,
            skipped_test=skipped_test,
            nan_count=nan_count_pre,
            n_preds=len(preds),
            full_test_len=full_test_len,
        )
        if record_mode == "require" and not should_record:
            raise RuntimeError(f"record_mode=require but fold {fold} cannot be recorded: {skip_reason}")
        if should_record:
            task.record(fold, preds)
            any_recorded = True
        else:
            print(f"[WARN] skip task.record for fold={fold}: {skip_reason}")
        fold_record_meta[str(fold)] = {
            "matbench_recorded": bool(should_record),
            "record_skip_reason": skip_reason,
            "record_mode": record_mode,
            "full_test_len": full_test_len,
            "effective_test_len": effective_test_len,
            "skipped_test": skipped_test,
            "nan_count": nan_count_pre,
        }

        y_true = np.array(test_targets, dtype=float)
        mask = np.isfinite(preds)
        nan_count = int((~mask).sum())
        nan_ratio = nan_count / max(1, len(preds))
        diagnostics["test_nan_count"] = nan_count
        diagnostics["test_nan_ratio"] = nan_ratio
        if cfg.strict_failures and nan_count > 0:
            raise RuntimeError(
                f"strict_failures: {nan_count} NaN test predictions on fold {fold}"
            )
        if nan_ratio > cfg.max_nan_ratio:
            raise RuntimeError(
                f"Too many invalid predictions on fold {fold}: "
                f"{nan_count}/{len(preds)} ({nan_ratio:.2%}) > {cfg.max_nan_ratio:.2%}"
            )

        if np.any(mask):
            mae = float(np.mean(np.abs(preds[mask] - y_true[mask])))
        else:
            mae = float("inf")
        fold_mae[fold] = mae
        print(f"Fold {fold} MAE: {mae:.6f} (nan_ratio={nan_ratio:.2%})")

        preds_csv = out_dir / f"preds_fold_{fold_tag}.csv"
        with preds_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "y_true", "y_pred"])
            for sid, yt, yp in zip(test_ids, y_true.tolist(), preds.tolist()):
                w.writerow([sid, yt, yp])

    mean_mae = float(np.mean(list(fold_mae.values()))) if fold_mae else None

    task_scores = None
    try:
        task_scores = task.scores if any_recorded else None
    except Exception:
        task_scores = None

    def _pkg_version(name: str):
        try:
            from importlib.metadata import version
            return version(name)
        except Exception:
            return None

    effective_config = {
        "task": task_name,
        "folds": [str(f) for f in folds_to_run],
        "seed": seed,
        "split_seed": split_seed,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "freeze_backbone": cfg.freeze_backbone,
        "mode": cfg.mode,
        "data_fraction": data_fraction,
        "test_fraction": test_fraction,
        "val_ratio": cfg.val_ratio,
        "alignment_mode": cfg.alignment_mode,
        "alignment_ridge": cfg.alignment_ridge,
        "strict_failures": cfg.strict_failures,
        "max_nan_ratio": cfg.max_nan_ratio,
        "record_mode": record_mode,
        "cache_root": str(cache_root),
        "cache_location": cache_location,
        "graph_cache_chunk_size": chunk_size,
        "graph_cache_lru_chunks": lru_chunks,
        "num_workers": cfg.num_workers,
        "early_stopping_patience": cfg.early_stopping_patience,
        "ignored_legacy_keys": fractions["ignored_legacy_keys"],
        "train_pool_size": train_pool_size,
        "fixed_val_size": fixed_val_size,
        "skip_test_eval": skip_test_eval,
        "alignment_shuffle_seed": cfg.alignment_shuffle_seed,
        "backbone": backbone["name"],
        "selection_metric": "inner_validation_mae",
        "test_used_for_selection": False,
    }
    (out_dir / "effective_config.json").write_text(
        json.dumps(effective_config, indent=2), encoding="utf-8"
    )

    result = {
        "task": {"name": task_name, "scores": task_scores},
        "effective_config": effective_config,
        "protocol": {
            "data_fraction_semantics": "fraction of fold train pool selected once before inner split",
            "test_fraction": test_fraction,
            "is_full_test_evaluation": bool(test_fraction >= 1.0),
            "record_mode": record_mode,
            "selection_metric": "inner_validation_mae",
            "test_used_for_selection": False,
            "test_evaluated": not skip_test_eval,
            "headline_metric_split": "validation" if skip_test_eval else "test",
        },
        "fold_diagnostics": fold_diagnostics,
        "versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "chgnet": _pkg_version("chgnet"),
            "matbench": _pkg_version("matbench"),
            "pymatgen": _pkg_version("pymatgen"),
            "numpy": np.__version__,
        },
        "metrics": {
            "metric_name": "validation_MAE" if skip_test_eval else "MAE",
            "metric_split": "validation" if skip_test_eval else "test",
            "metric_value": mean_mae,
            "fold_scores": fold_mae,
            "mean": mean_mae,
            "std": float(np.std(list(fold_mae.values()))) if len(fold_mae) > 1 else 0.0,
        },
        "model": {
            "name": "CHGNet-Structure",
            "mode": cfg.mode,
            "freeze_backbone": cfg.freeze_backbone,
        },
        "hparams": train_dict,
        "runtime": {"device": str(device), "total_time_sec": time.perf_counter() - t0},
        "seed": seed,
        "graph_cache": {
            "dir": str(graph_cache.cache_dir),
            "chunk_size": chunk_size,
            "num_cached_structures": len(graph_cache.key_to_ref),
        },
        "matbench_recorded": bool(any_recorded and all(v.get("matbench_recorded") for v in fold_record_meta.values())),
        "record_skip_reason": None if all(v.get("matbench_recorded") for v in fold_record_meta.values()) else "partial_or_subsample_run",
        "full_test_len": int(sum(v.get("full_test_len", 0) for v in fold_record_meta.values())),
        "effective_test_len": int(sum(v.get("effective_test_len", 0) for v in fold_record_meta.values())),
        "skipped_test": int(sum(v.get("skipped_test", 0) for v in fold_record_meta.values())),
        "fold_record_meta": fold_record_meta,
    }

    out_file = out_dir / "results.json"
    out_file.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"\nFinal mean MAE: {mean_mae}")
    print(f"Wrote results to {out_file}")

    if mean_mae is not None:
        print(f"FINAL_METRIC_MAE={mean_mae:.6f}")
    else:
        print("FINAL_METRIC_MAE=NA")


if __name__ == "__main__":
    main()

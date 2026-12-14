#!/usr/bin/env python3
"""Matbench v0.1 data access without the ``matbench``/``matminer`` packages.

Why this exists
---------------
On Colab's Python 3.13, ``pip install matbench`` fails: matbench 0.6 pins
``matminer==0.7.4``, pip then backtracks to matbench 0.5, which tries to
build an ancient scikit-learn from source and dies.  The benchmark data
itself does not need those packages, so this module fetches it directly
from the same official source matminer uses and reproduces the official
fold definition exactly.

Data source (identical to matminer)
-----------------------------------
URL and SHA-256 below are copied from matminer's
``src/matminer/datasets/dataset_metadata.json``
(hackingmaterials/matminer).  The downloaded file is verified against
that hash before use; a mismatch is a hard error, never a silent fallback.

Fold definition (identical to Matbench v0.1)
--------------------------------------------
``scripts/mvb01_generate_validation.py`` in materialsproject/matbench
generates ``matbench_v0.1_validation.json`` with
``KFold(n_splits=5, shuffle=True, random_state=18012019)`` over the
dataset rows in file order.  This module re-implements that split with
numpy only, mirroring scikit-learn's KFold exactly:

- test indices are consecutive segments of
  ``np.random.RandomState(18012019).permutation(n)``
  (sklearn shuffles ``np.arange(n)`` in place with the same RNG, which
  yields the identical sequence), segment sizes ``n // 5`` with the
  first ``n % 5`` folds getting one extra;
- train indices are the complement in ascending row order
  (sklearn builds them from a boolean mask over ``np.arange(n)``).

Sample ids follow matbench's ``data_ops.load``:
``mb-mp-e-form-000001`` ... (1-based, zero-padded to the digit count of
the dataset size).

Only the two structure regression tasks this project uses are supported.
Anything else raises instead of silently doing something different.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

MATBENCH_RANDOM_STATE = 18012019
N_SPLITS = 5

# ml.materialsproject.org rejects requests without a browser-like
# User-Agent (HTTP 403 for urllib's default), so send one explicitly.
DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def _download_request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers=DOWNLOAD_HEADERS)

TASKS: dict[str, dict[str, Any]] = {
    "matbench_mp_e_form": {
        "url": "https://ml.materialsproject.org/projects/matbench_mp_e_form.json.gz",
        "sha256": "dedcb1d4ba2e3e50dbdd45ba5bc647a00e9c2bcf8f8bf556dc8e92caa39eb21f",
        "num_entries": 132752,
        "input_column": "structure",
        "target_column": "e_form",
    },
    "matbench_mp_gap": {
        "url": "https://ml.materialsproject.org/projects/matbench_mp_gap.json.gz",
        "sha256": "58b65746bd88329986ed66031a2ac1369c7c522f7bc9f9081528e07097c2c057",
        "num_entries": 106113,
        "input_column": "structure",
        "target_column": "gap pbe",
    },
}


def fold_indices(n_samples: int, n_splits: int = N_SPLITS,
                 random_state: int = MATBENCH_RANDOM_STATE) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reproduce sklearn KFold(n_splits, shuffle=True, random_state) splits.

    Returns a list of (train_indices, test_indices) with test in shuffled
    segment order and train in ascending order, matching both sklearn's
    ``KFold.split`` and the order stored in Matbench's validation file.
    """
    indices = np.arange(n_samples)
    np.random.RandomState(random_state).shuffle(indices)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    splits = []
    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + int(fold_size)
        test = indices[start:stop]
        mask = np.ones(n_samples, dtype=bool)
        mask[test] = False
        train = np.arange(n_samples)[mask]
        splits.append((train, test))
        current = stop
    return splits


def sample_ids(task_name: str, n_samples: int) -> list[str]:
    """Matbench ids as assigned by matbench.data_ops.load."""
    prefix = task_name.replace("matbench", "mb").replace("_", "-")
    n_zeros = math.floor(math.log(n_samples, 10)) + 1
    return [f"{prefix}-{i + 1:0{n_zeros}d}" for i in range(n_samples)]


class _IndexedList(list):
    """List carrying sample ids on ``.index``, like a pandas Series."""

    def __init__(self, values, index):
        super().__init__(values)
        self.index = list(index)


class MatbenchTaskLite:
    """Drop-in subset of matbench's MatbenchTask for structure tasks."""

    def __init__(self, task_name: str, data_dir: str | Path | None = None):
        if task_name not in TASKS:
            raise ValueError(
                f"Unsupported task {task_name!r}: matbench_data only supports "
                f"{sorted(TASKS)}. Refusing to guess a data source or split."
            )
        self.name = task_name
        self.meta = TASKS[task_name]
        if data_dir is None:
            data_dir = os.getenv("MALTBOT_MATBENCH_DATA_DIR", "data/matbench")
        self.data_dir = Path(data_dir)
        self.folds = list(range(N_SPLITS))
        self._rows: list[list[Any]] | None = None
        self._columns: list[str] = []
        self._structure_cache: dict[int, Any] = {}
        self._scores: dict[str, dict[str, float]] = {}

    # -- data loading ----------------------------------------------------
    def _data_path(self) -> Path:
        return self.data_dir / f"{self.name}.json.gz"

    def _ensure_downloaded(self) -> Path:
        path = self._data_path()
        if path.exists() and self._sha256(path) == self.meta["sha256"]:
            return path
        if path.exists():
            raise RuntimeError(
                f"{path} exists but its SHA-256 does not match the official "
                f"matminer metadata hash for {self.name}. Delete it or fix "
                "the file; refusing to use unverified benchmark data."
            )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        print(f"[matbench_data] downloading {self.meta['url']} -> {path}")
        with urllib.request.urlopen(_download_request(self.meta["url"])) as resp, \
                open(tmp, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        digest = self._sha256(tmp)
        if digest != self.meta["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {self.name}: got {digest}, expected "
                f"{self.meta['sha256']} (matminer dataset_metadata.json)."
            )
        tmp.replace(path)
        return path

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def load(self) -> None:
        path = self._ensure_downloaded()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        if not (isinstance(payload, dict) and set(payload) == {"data", "columns", "index"}):
            raise RuntimeError(f"Unexpected dataset format in {path}: {type(payload)}")
        self._columns = list(payload["columns"])
        self._rows = payload["data"]
        if len(self._rows) != self.meta["num_entries"]:
            raise RuntimeError(
                f"{self.name}: expected {self.meta['num_entries']} entries, "
                f"got {len(self._rows)}. Refusing to continue."
            )
        for col in (self.meta["input_column"], self.meta["target_column"]):
            if col not in self._columns:
                raise RuntimeError(f"{self.name}: column {col!r} missing from {self._columns}")

    # -- accessors --------------------------------------------------------
    def _require_loaded(self) -> None:
        if self._rows is None:
            self.load()

    def _structure(self, row_idx: int):
        cached = self._structure_cache.get(row_idx)
        if cached is None:
            from pymatgen.core import Structure

            col = self._columns.index(self.meta["input_column"])
            cached = Structure.from_dict(self._rows[row_idx][col])
            self._structure_cache[row_idx] = cached
        return cached

    def _targets(self, row_indices) -> list[float]:
        col = self._columns.index(self.meta["target_column"])
        return [float(self._rows[i][col]) for i in row_indices]

    def _split(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        self._require_loaded()
        return fold_indices(len(self._rows))[int(fold)]

    def get_train_and_val_data(self, fold: int):
        train_idx, _ = self._split(fold)
        ids = sample_ids(self.name, len(self._rows))
        inputs = [self._structure(int(i)) for i in train_idx]
        targets = _IndexedList(self._targets(train_idx), [ids[i] for i in train_idx])
        return inputs, targets

    def get_test_data(self, fold: int, include_target: bool = False):
        _, test_idx = self._split(fold)
        ids = sample_ids(self.name, len(self._rows))
        inputs = [self._structure(int(i)) for i in test_idx]
        if not include_target:
            return inputs
        targets = _IndexedList(self._targets(test_idx), [ids[i] for i in test_idx])
        return inputs, targets

    # -- scoring ----------------------------------------------------------
    def record(self, fold: int, predictions) -> None:
        _, test_idx = self._split(fold)
        y_true = np.array(self._targets(test_idx), dtype=float)
        y_pred = np.asarray(predictions, dtype=float)
        if len(y_pred) != len(y_true):
            raise ValueError(
                f"record(fold={fold}): {len(y_pred)} predictions for "
                f"{len(y_true)} test samples."
            )
        err = y_pred - y_true
        self._scores[f"fold_{int(fold)}"] = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "max_error": float(np.max(np.abs(err))),
        }

    @property
    def scores(self) -> dict[str, Any]:
        if not self._scores:
            return {}
        out: dict[str, Any] = dict(self._scores)
        for metric in ("mae", "rmse", "max_error"):
            out[f"mean_{metric}"] = float(
                np.mean([s[metric] for s in self._scores.values()])
            )
        return out


class MatbenchBenchmark:
    """Subset of matbench.bench.MatbenchBenchmark used by this repo."""

    def __init__(self, subset=None, autoload: bool = False):
        names = list(subset) if subset else sorted(TASKS)
        self.tasks = [MatbenchTaskLite(name) for name in names]
        if autoload:
            for task in self.tasks:
                task.load()

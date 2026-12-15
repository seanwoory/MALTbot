#!/usr/bin/env python3
"""Frozen MACE-MH-1 descriptor extraction with an on-disk cache.

The descriptor for a structure is the mean-pooled per-atom descriptor from
``MACECalculator.get_descriptors`` (invariant node features), paired with the
calculator's total energy per atom on the same head.  The energy is what the
AtomRef alignment is fit against; the descriptor is what the trainable head
sees.  Both are cached per sample id so re-runs (and larger N, which are
nested subsets) never recompute a structure.

Head naming note: the MPtrj head of MACE-MH-1 is ``mp_pbe_refit_add`` in
mace-torch >= 0.3.14; there is no plain ``mp_pbe`` head.  Selecting a head
the checkpoint does not have fails loudly here instead of silently falling
back to the default ``omat_pbe`` head.

This module imports mace/ase/pymatgen lazily so the cache and pooling logic
can be unit-tested with a fake extractor and no GPU stack installed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

DEFAULT_MODEL = "mh-1"
DEFAULT_HEAD = "mp_pbe_refit_add"
KNOWN_HEADS = (
    "omat_pbe",
    "mp_pbe_refit_add",
    "matpes_r2scan",
    "oc20_usemppbe",
    "omol",
    "spice_wB97M",
    "rgd1_b3lyp",
)

# extractor(structure) -> (mean-pooled descriptor vector, energy per atom)
Extractor = Callable[[object], tuple[np.ndarray, float]]


def mean_pool(per_atom: np.ndarray) -> np.ndarray:
    """Mean-pool per-atom descriptors (n_atoms, dim) -> (dim,)."""
    arr = np.asarray(per_atom, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"per-atom descriptors must be (n_atoms>=1, dim), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("per-atom descriptors contain non-finite values")
    return arr.mean(axis=0)


class DescriptorCache:
    """npz cache keyed by sample id: descriptor vector + energy per atom."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._data: dict[str, tuple[np.ndarray, float]] = {}
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as z:
                ids = [str(i) for i in z["ids"]]
                desc = z["descriptors"]
                energy = z["energy_per_atom"]
            if len(ids) != len(desc) or len(ids) != len(energy):
                raise RuntimeError(f"corrupt descriptor cache {self.path}: length mismatch")
            self._data = {
                sid: (np.asarray(desc[i], dtype=float), float(energy[i]))
                for i, sid in enumerate(ids)
            }

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, sample_id: str) -> tuple[np.ndarray, float]:
        return self._data[sample_id]

    def put(self, sample_id: str, descriptor: np.ndarray, energy_per_atom: float) -> None:
        vec = np.asarray(descriptor, dtype=float).reshape(-1)
        if not np.all(np.isfinite(vec)) or not np.isfinite(energy_per_atom):
            raise ValueError(f"non-finite descriptor/energy for {sample_id}")
        self._data[str(sample_id)] = (vec, float(energy_per_atom))

    def save(self) -> None:
        if not self._data:
            return
        ids = sorted(self._data)
        dims = {self._data[i][0].shape[0] for i in ids}
        if len(dims) != 1:
            raise RuntimeError(f"descriptor dim mismatch in cache: {sorted(dims)}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            ids=np.array(ids),
            descriptors=np.stack([self._data[i][0] for i in ids]),
            energy_per_atom=np.array([self._data[i][1] for i in ids], dtype=float),
        )
        tmp.replace(self.path)


def extract_with_cache(
    structures: Sequence,
    sample_ids: Sequence[str],
    cache: DescriptorCache,
    extractor: Extractor,
    *,
    save_every: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Descriptors + energies for ``structures``, computing only cache misses.

    Returns (descriptors, energy_per_atom, failed_sample_ids).  A structure
    whose extraction raises or returns non-finite values is recorded in
    ``failed_sample_ids`` with a NaN row; the caller decides whether that is
    a strict failure.  Nothing is silently dropped or substituted.
    """
    if len(structures) != len(sample_ids):
        raise ValueError("structures and sample_ids length mismatch")
    rows: list[np.ndarray | None] = [None] * len(structures)
    energies = np.full(len(structures), np.nan, dtype=float)
    failed: list[str] = []
    dim: int | None = None
    computed = 0
    for i, (structure, sid) in enumerate(zip(structures, sample_ids)):
        sid = str(sid)
        try:
            if sid in cache:
                vec, energy = cache.get(sid)
            else:
                vec, energy = extractor(structure)
                vec = np.asarray(vec, dtype=float).reshape(-1)
                cache.put(sid, vec, float(energy))
                computed += 1
                if save_every and computed % save_every == 0:
                    cache.save()
            if dim is None:
                dim = int(vec.shape[0])
            elif vec.shape[0] != dim:
                raise ValueError(f"descriptor dim {vec.shape[0]} != {dim} for {sid}")
            rows[i] = vec
            energies[i] = float(energy)
        except Exception:
            failed.append(sid)
    cache.save()
    if dim is None:
        raise RuntimeError("descriptor extraction failed for every structure")
    descriptors = np.stack(
        [r if r is not None else np.full(dim, np.nan) for r in rows]
    )
    return descriptors, energies, failed


def make_mace_extractor(
    model: str = DEFAULT_MODEL,
    head: str = DEFAULT_HEAD,
    device: str = "cuda",
    default_dtype: str = "float32",
) -> Extractor:
    """Build the real MACE-MH-1 extractor (imports mace/ase/pymatgen lazily)."""
    if head not in KNOWN_HEADS:
        raise ValueError(
            f"unknown MACE-MH-1 head {head!r}; known heads: {list(KNOWN_HEADS)}. "
            "Note the MPtrj head is 'mp_pbe_refit_add', not 'mp_pbe'."
        )
    try:
        from mace.calculators import mace_mp
    except ImportError as e:  # pragma: no cover - exercised only on Colab
        raise RuntimeError(
            "mace-torch is not installed. Install it in the Colab runtime "
            "(`pip install mace-torch`); it pins e3nn==0.4.4, which conflicts "
            "with e3nn>=0.5 backends, so do not co-install those."
        ) from e
    from pymatgen.io.ase import AseAtomsAdaptor

    calc = mace_mp(model=model, head=head, device=device, default_dtype=default_dtype)
    selected = getattr(calc, "head", None)
    if selected is not None and selected != head:
        raise RuntimeError(
            f"MACE calculator selected head {selected!r}, not requested {head!r}; "
            f"available: {getattr(calc, 'available_heads', None)}"
        )
    adaptor = AseAtomsAdaptor()

    def extract(structure) -> tuple[np.ndarray, float]:
        atoms = adaptor.get_atoms(structure)
        per_atom = calc.get_descriptors(atoms)
        atoms.calc = calc
        energy_per_atom = float(atoms.get_potential_energy()) / len(atoms)
        return mean_pool(np.asarray(per_atom, dtype=float)), energy_per_atom

    return extract

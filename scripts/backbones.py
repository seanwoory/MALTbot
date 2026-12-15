#!/usr/bin/env python3
"""Pretrained backbone registry for the performance track.

The headline claim of this project is model performance on
``matbench_mp_e_form``, not the alignment mechanism.  CHGNet alone has a
literature floor around 0.03 eV/atom (30 meV/atom energy MAE on MPtrj;
29.38 meV/atom formation-energy MAE after AtomRef-aligned fine-tuning in
Huang et al., npj Comput. Mater. 2025), which does not reach the Matbench
leaderboard top-1 of 0.0170.  Stronger foundation backbones do:
ORB-V2 fine-tuned on fold 0 reports 9.4 meV/atom and JMP-S 13.6 meV/atom
(MatterTune, Digital Discovery 2025, Table 2), and a frozen MACE-MH-1
descriptor + small head claims 0.0169 (unmerged Matbench PR, 2026-03).

This registry is the single place a backbone is declared.  ``chgnet`` is
implemented by ``run_chgnet_structure.py`` today.  Other backbones are
declared with their expected route (frozen descriptor extraction + head, or
full fine-tune via MatterTune) so configs can reference them; selecting one
before its adapter lands fails loudly instead of silently training CHGNet.
"""
from __future__ import annotations

BACKBONES: dict[str, dict] = {
    "chgnet": {
        "implemented": True,
        "route": "native runner (frozen head / full fine-tune)",
        "expected_mae_ev_per_atom": "0.03-0.06 frozen full-data; ~0.025-0.04 full fine-tune (estimate)",
        "reference": "CHGNet MPtrj energy MAE 30 meV/atom; Huang et al. 2025 formation MAE 29.38 meV/atom",
    },
    "mace_mh1": {
        # Adapter implemented (scripts/run_mace_descriptor.py); stays False
        # until the Colab smoke gate passes, per the adapter spec.
        "implemented": False,
        "adapter": "scripts/run_mace_descriptor.py (runner: mace_descriptor)",
        "route": "frozen descriptor extraction (mace-torch, mp_pbe_refit_add head) + MLP/ridge head",
        "expected_mae_ev_per_atom": "~0.017 claimed for frozen descriptor + head (unmerged PR); treat as unverified",
        "reference": "MACE-MH-1 multi-head foundation model, OMAT-24 pretraining, MPtrj head available",
    },
    "orb_v2": {
        "implemented": False,
        "route": "full fine-tune via MatterTune",
        "expected_mae_ev_per_atom": "0.0094 fold-0 fine-tune reported",
        "reference": "MatterTune Table 2 (fold 0, MP E_form)",
    },
    "jmp_s": {
        "implemented": False,
        "route": "full fine-tune via MatterTune",
        "expected_mae_ev_per_atom": "0.0136 fold-0 reported in original JMP-S results",
        "reference": "MatterTune Table 2 (fold 0, MP E_form)",
    },
}


def resolve_backbone(name: str | None) -> dict:
    """Validate a backbone name from config; fail loudly if unimplemented."""
    key = str(name or "chgnet").lower()
    if key not in BACKBONES:
        raise ValueError(
            f"unknown backbone {key!r}; known backbones: {sorted(BACKBONES)}"
        )
    info = dict(BACKBONES[key])
    info["name"] = key
    if not info["implemented"]:
        raise NotImplementedError(
            f"backbone {key!r} is declared but its adapter is not implemented yet. "
            f"Planned route: {info['route']}. Expected MAE: "
            f"{info['expected_mae_ev_per_atom']} ({info['reference']}). "
            "Refusing to silently substitute CHGNet."
        )
    return info

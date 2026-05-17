"""Shared DECT physics helper functions.

`mu_over_rho(comp, E_keV)`  : mixture mass attenuation coefficient (cm^2/g) at E.
`hu_to_mu(hu, mu_water)`    : HU at one effective energy -> linear attenuation (cm^-1).

These were previously copy-pasted across baseline_lsq.py, baseline_xue2017.py,
material_decomp_gt.py, material_decomp_gt_v2.py, and evaluate.py. Consolidated
here to eliminate duplication; values they consume (compositions, μ/ρ tables,
densities) live in src/constants.py.

Note: `mu_over_rho` requires xraydb at runtime — if xraydb is not installed,
callers should fall back to the precomputed MU_*_E1 / MU_*_E2_FALLBACK constants
from src.constants.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def mu_over_rho(comp: Dict[str, float], E_keV: float) -> float:
    """Mixture mass attenuation coefficient (cm^2/g) at E_keV.

    Args:
        comp:   {element_symbol: mass_fraction}. Mass fractions must sum to 1.
        E_keV:  photon energy in keV (note: xraydb wants eV; we convert here).

    Returns:
        Sum_i (mass_fraction_i * (mu/rho)_i(E_keV))  in cm^2/g.
    """
    import xraydb   # local import: keep module importable without xraydb
    return sum(
        wt * xraydb.mu_elam(elem, E_keV * 1000.0, kind="total")
        for elem, wt in comp.items()
    )


def hu_to_mu(hu: np.ndarray, mu_water: float) -> np.ndarray:
    """HU at one effective energy -> linear attenuation coefficient (cm^-1).

    Inverse of HU(E) = 1000 * (mu - mu_water) / mu_water  (water=0 HU,
    air=-1000 HU). Returns mu in cm^-1.
    """
    return mu_water * (hu / 1000.0 + 1.0)

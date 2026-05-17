"""Single source of truth for project-wide physics & geometry constants.

All scripts and modules read from here instead of redeclaring values locally.
Values are mass density (g/cm^3), keV energies, NIST mass attenuation
coefficients (cm^2/g), and per-material display windows. Channel ordering
(water=0, calcium=1, iodine=2) is fixed by `MATERIAL_NAMES` and the channel
indices are *derived* from it (NOT independently re-typed).

Adding a new constant?  Add it HERE, never inline in scripts/.
"""
from __future__ import annotations

from typing import Dict, Tuple


# ---------------------------------------------------------------------------
# Material channel order (water=0, calcium=1, iodine=2)
# ---------------------------------------------------------------------------
MATERIAL_NAMES: Tuple[str, str, str] = ("water", "calcium", "iodine")

CH_WATER:   int = MATERIAL_NAMES.index("water")
CH_CALCIUM: int = MATERIAL_NAMES.index("calcium")
CH_IODINE:  int = MATERIAL_NAMES.index("iodine")


# ---------------------------------------------------------------------------
# Pure-material mass density (g/cm^3, NIST)
# ---------------------------------------------------------------------------
RHO_PURE_WATER: float = 1.000
RHO_PURE_HA:    float = 3.156   # hydroxyapatite Ca5(PO4)3(OH), NIST
RHO_PURE_I:     float = 4.93    # elemental iodine
RHO_PURE_AIR:   float = 0.001205

PURE_DENSITY: Tuple[float, float, float] = (RHO_PURE_WATER, RHO_PURE_HA, RHO_PURE_I)


# ---------------------------------------------------------------------------
# Element-mass-fraction composition for each basis material
# Sources: ICRU Report 44 (water), Wikipedia/literature (HA), elemental.
# ---------------------------------------------------------------------------
WATER_COMP: Dict[str, float] = {"H": 0.1119, "O": 0.8881}
HA_COMP:    Dict[str, float] = {"Ca": 0.3989, "P": 0.1850, "O": 0.4141, "H": 0.0020}
I_COMP:     Dict[str, float] = {"I": 1.0}
AIR_COMP:   Dict[str, float] = {"N": 0.755, "O": 0.232, "Ar": 0.013}


# ---------------------------------------------------------------------------
# Effective monochromatic energies (keV) of the GE Revolution 80/140 kVp spectra
# ---------------------------------------------------------------------------
E1_KEV: float = 49.2   # 80 kVp eff (Al filter)
E2_KEV: float = 94.1   # 140 kVp eff (Al + 0.6 mm Sn)


# ---------------------------------------------------------------------------
# Mass attenuation coefficient mu/rho (cm^2/g) at (E1, E2)
# At E1 = 49.2 keV: NIST tabulated values for baseline_lsq / xue2017.
# E2 fallback values are NIST tabulated and accurate to ~1% vs xraydb.
# ---------------------------------------------------------------------------
MU_WATER_E1: float = 0.22924
MU_HA_E1:    float = 0.6076
MU_I_E1:     float = 12.86

MU_WATER_E2_FALLBACK: float = 0.171
MU_HA_E2_FALLBACK:    float = 0.184
MU_I_E2_FALLBACK:     float = 1.94

MU_AIR_E1_FALLBACK:   float = 0.198
MU_AIR_E2_FALLBACK:   float = 0.170


# ---------------------------------------------------------------------------
# Mono-keV mass attenuation table for virtual-mono HU synthesis (metrics.py).
# Note: keys are LITERAL monochromatic energies (80, 140 keV), distinct from
# the polychromatic-spectrum effective energies E1/E2 above.
# Source: NIST XCOM (water = H2O, calcium = Ca10(PO4)6(OH)2 (HA), iodine = I).
# ---------------------------------------------------------------------------
DEFAULT_MASS_ATTEN_COEF: Dict[int, Tuple[float, float, float]] = {
    80:  (0.184, 0.225, 1.715),
    140: (0.155, 0.165, 0.500),
}


# ---------------------------------------------------------------------------
# Display windows (per-material vmax) for paper Fig 3 / LPIPS normalization
# ---------------------------------------------------------------------------
PER_MATERIAL_VMAX: Tuple[float, float, float] = (1.2, 0.13, 3e-4)

# Display window for HU images
HU_WINDOW: Tuple[int, int] = (-200, 400)


# ---------------------------------------------------------------------------
# Default volume geometry for XCAT phantom data
# ---------------------------------------------------------------------------
DEFAULT_VOL_SHAPE: Tuple[int, int, int] = (800, 512, 512)        # (D, H, W) voxel
DEFAULT_VOL_TAG: str = "512x512x800"                              # filename tag
DEFAULT_VOXEL_PITCH: Tuple[float, float, float] = (0.2, 0.625, 0.625)  # mm / voxel

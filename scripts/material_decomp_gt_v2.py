"""
material_decomp_gt_v2.py — 6-channel material decomposition GT.

Differs from the original `material_decomp_gt.py`:
  - 6 basis materials: water, lipid, collagen, HA (calcium), iodine, air
  - Per-organ active basis subset (extends paper Method B)
  - Element-conservation LSQ (NOT energy-based) -> works with 3+ basis
  - Iodine in iodinated blood is FIXED from composition (not solved)
  - Air is added for lung / esophagus / sinus

Why element-conservation LSQ?
  With only 2 X-ray energies (80kvp, 140kvp), energy-based LSQ can solve at
  most 2 unknowns per voxel (current method). To support 3-basis per organ
  (e.g. liver = water + lipid + collagen), we project the known elemental
  chemistry directly onto the basis materials. Number of equations = number
  of elements in the organ (typically 4-5: H, C, N, O, plus Ca/P for bone),
  so the system is OVER-determined for any sensible 3-basis choice.

Usage:
  py scripts/material_decomp_gt_v2.py --phantom female_pt106
  py scripts/material_decomp_gt_v2.py --phantom female_pt106 --reg-z 400
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import xraydb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Reference X-ray energies + 6-basis material table
# Water/HA/iodine/air constants imported from src.constants (SSoT). Lipid &
# collagen are v2-specific extension materials and stay local.
# ---------------------------------------------------------------------------
from src.constants import (   # noqa: E402
    E1_KEV,
    WATER_COMP, HA_COMP, I_COMP, AIR_COMP,
    RHO_PURE_WATER, RHO_PURE_HA, RHO_PURE_I, RHO_PURE_AIR,
)

BASIS_MATERIALS = {
    'water':    (RHO_PURE_WATER, WATER_COMP),
    'lipid':    (0.95,     {'H': 0.1140, 'C': 0.5980, 'N': 0.0070, 'O': 0.2780}),
    'collagen': (1.34,     {'H': 0.0650, 'C': 0.4950, 'N': 0.1600, 'O': 0.2800}),
    'HA':       (RHO_PURE_HA, HA_COMP),
    'iodine':   (RHO_PURE_I, I_COMP),
    'air':      (RHO_PURE_AIR, AIR_COMP),
}
BASIS_NAMES = list(BASIS_MATERIALS.keys())  # fixed order: water, lipid, collagen, HA, iodine, air


# ---------------------------------------------------------------------------
# ORGAN MATERIAL REGISTRY — same as original (ICRU 44 reference compositions)
# ---------------------------------------------------------------------------
MATERIALS = {
    'air':        (0.001205, {'C': 0.000124, 'N': 0.755268, 'O': 0.231781, 'Ar': 0.012817}),
    'muscle':     (1.05,     {'H': 0.102, 'C': 0.143, 'N': 0.034, 'O': 0.710,
                              'Na': 0.001, 'P': 0.002, 'S': 0.003, 'Cl': 0.001, 'K': 0.004}),
    'liver':      (1.06,     {'H': 0.102, 'C': 0.139, 'N': 0.030, 'O': 0.716,
                              'Na': 0.002, 'P': 0.003, 'S': 0.003, 'Cl': 0.002, 'K': 0.003}),
    'spleen':     (1.06,     {'H': 0.103, 'C': 0.113, 'N': 0.032, 'O': 0.741,
                              'Na': 0.001, 'P': 0.003, 'S': 0.002, 'Cl': 0.002, 'K': 0.003}),
    'stomach':    (1.06,     {'H': 0.102, 'C': 0.143, 'N': 0.034, 'O': 0.708,
                              'Na': 0.002, 'P': 0.003, 'S': 0.003, 'Cl': 0.002, 'K': 0.003}),
    'pancreas':   (1.04,     {'H': 0.106, 'C': 0.169, 'N': 0.022, 'O': 0.694,
                              'Na': 0.002, 'P': 0.002, 'S': 0.001, 'Cl': 0.002, 'K': 0.002}),
    'cartilage':  (1.10,     {'H': 0.096, 'C': 0.099, 'N': 0.022, 'O': 0.744,
                              'Na': 0.005, 'P': 0.022, 'S': 0.009, 'Cl': 0.003}),
    'spine':      (1.42,     {'H': 0.063, 'C': 0.261, 'N': 0.039, 'O': 0.436,
                              'Na': 0.001, 'P': 0.001, 'S': 0.061, 'Cl': 0.003,
                              'K': 0.001, 'Ca': 0.133}),
    'cortical_bone': (1.92,  {'H': 0.034, 'C': 0.155, 'N': 0.042, 'O': 0.435,
                              'Na': 0.001, 'Mg': 0.002, 'P': 0.103, 'S': 0.003, 'Ca': 0.225}),
    'lung':       (0.26,     {'H': 0.103, 'C': 0.105, 'N': 0.031, 'O': 0.749,
                              'Na': 0.002, 'P': 0.002, 'S': 0.003, 'Cl': 0.003, 'K': 0.002}),
    'skin':       (1.09,     {'H': 0.100, 'C': 0.204, 'N': 0.042, 'O': 0.645,
                              'P': 0.002, 'S': 0.001, 'Cl': 0.002, 'K': 0.003, 'Fe': 0.001}),
    'blood':      (1.06,     {'H': 0.102, 'C': 0.110, 'N': 0.033, 'O': 0.745,
                              'Na': 0.001, 'P': 0.001, 'S': 0.002, 'Cl': 0.003,
                              'K': 0.002, 'Fe': 0.001}),
    'blood_i07':  (1.067472, {'H': 0.101286, 'C': 0.109230, 'N': 0.032769, 'O': 0.739785,
                              'Na': 0.000993, 'P': 0.000993, 'S': 0.001986, 'Cl': 0.002979,
                              'K': 0.001986, 'Fe': 0.000993, 'I': 0.007000}),
    'blood_i09':  (1.069627, {'H': 0.101082, 'C': 0.109010, 'N': 0.032703, 'O': 0.738295,
                              'Na': 0.000991, 'P': 0.000991, 'S': 0.001982, 'Cl': 0.002973,
                              'K': 0.001982, 'Fe': 0.000991, 'I': 0.009000}),
    'blood_i11':  (1.071789, {'H': 0.100878, 'C': 0.108790, 'N': 0.032637, 'O': 0.736805,
                              'Na': 0.000989, 'P': 0.000989, 'S': 0.001978, 'Cl': 0.002967,
                              'K': 0.001978, 'Fe': 0.000989, 'I': 0.011000}),
    'adipose':    (0.95,     {'H': 0.114, 'C': 0.598, 'N': 0.007, 'O': 0.278,
                              'Na': 0.001, 'S': 0.001, 'Cl': 0.001}),
}

LABEL_TO_MATERIAL = {
    0:  'air',         1:  'adipose',       2:  'cartilage',     3:  'cortical_bone',
    4:  'muscle',      5:  'cortical_bone', 6:  'lung',          7:  'muscle',
    8:  'cortical_bone', 9: 'spine',        10: 'liver',         11: 'muscle',
    12: 'stomach',     13: 'air',           14: 'spleen',        15: 'stomach',
    16: 'muscle',      17: 'muscle',        18: 'muscle',
    19: 'blood_i09',   20: 'blood_i07',     21: 'blood_i09',     22: 'blood_i07',
    23: 'skin',
    24: 'blood_i07',   25: 'blood_i11',     26: 'blood_i11',     27: 'blood_i07',
    28: 'blood_i11',   29: 'adipose',       70: 'air',
}


# ---------------------------------------------------------------------------
# ACTIVE BASIS V2 — per-label basis subset for element-conservation LSQ.
# Markers:
#   'iodine_fixed'  -> c_iodine is taken DIRECTLY from organ composition,
#                      NOT solved. The remaining basis are LSQ-solved over
#                      the residual elements.
# Air-only / iodine-only basis are listed alone where appropriate.
# ---------------------------------------------------------------------------
ACTIVE_BASIS_V2 = {
    # Air-like
    0:  ('air',),                                        # air (background)
    13: ('air',),                                        # esophagus (XCAT models as air)
    70: ('air',),                                        # sinus

    # Lung: porous tissue (mostly air + thin cellular)
    6:  ('air', 'water', 'collagen'),

    # Adipose: water + lipid 2-mat (over-determined: 4 elem H/C/N/O vs 2 unknowns)
    1:  ('water', 'lipid'),
    29: ('water', 'lipid'),

    # Cartilage: water + collagen + small HA
    2:  ('water', 'collagen', 'HA'),

    # Cortical bone: water + HA + collagen
    3:  ('water', 'HA', 'collagen'),
    5:  ('water', 'HA', 'collagen'),
    8:  ('water', 'HA', 'collagen'),

    # Spine: water + HA + lipid (marrow content)
    9:  ('water', 'HA', 'lipid'),

    # Soft tissues -> water + collagen + lipid (3 mat over H/C/N/O = over-det)
    4:  ('water', 'collagen', 'lipid'),                  # muscle
    7:  ('water', 'collagen', 'lipid'),                  # muscle (trach/bronch)
    10: ('water', 'collagen', 'lipid'),                  # liver
    11: ('water', 'collagen', 'lipid'),                  # muscle (pancreas/airway)
    12: ('water', 'collagen', 'lipid'),                  # stomach
    14: ('water', 'collagen', 'lipid'),                  # spleen
    15: ('water', 'collagen', 'lipid'),                  # stomach/gallbladder/myoLV
    16: ('water', 'collagen', 'lipid'),                  # muscle (kidney/myoRV)
    17: ('water', 'collagen', 'lipid'),                  # myoLA
    18: ('water', 'collagen', 'lipid'),                  # myoRA
    23: ('water', 'collagen', 'lipid'),                  # skin

    # Iodinated blood: water + collagen (Hb proxy) + iodine_fixed
    19: ('water', 'collagen', 'iodine_fixed'),           # LV (0.9% I)
    20: ('water', 'collagen', 'iodine_fixed'),           # RV (0.7% I)
    21: ('water', 'collagen', 'iodine_fixed'),           # LA (0.9% I)
    22: ('water', 'collagen', 'iodine_fixed'),           # RA (0.7% I)
    24: ('water', 'collagen', 'iodine_fixed'),           # vein
    25: ('water', 'collagen', 'iodine_fixed'),           # artery (1.1% I)
    26: ('water', 'collagen', 'iodine_fixed'),           # coronary artery
    27: ('water', 'collagen', 'iodine_fixed'),           # coronary vein
    28: ('water', 'collagen', 'iodine_fixed'),           # aorta
}


# ---------------------------------------------------------------------------
# Element-conservation LSQ solver
# ---------------------------------------------------------------------------
# Elements we model. Trace elements (Na, P beyond HA, S, Cl, K, Fe, Mg, Ar)
# are absorbed into the LSQ residual — we don't try to fit them since none of
# our 6 basis materials contain them in significant amounts.
ELEMENTS_TRACKED = ('H', 'C', 'N', 'O', 'Ca', 'I')


def _build_lut_v2():
    """Returns: lut[label] = dict {basis_name: concentration_g_cm3} for all 6 basis."""
    lut = {}
    summary = []  # for logging
    for label, mat_name in LABEL_TO_MATERIAL.items():
        rho_organ, comp_organ = MATERIALS[mat_name]
        active = ACTIVE_BASIS_V2.get(label, ('water',))

        # Initialize all 6 basis to 0
        c = {b: 0.0 for b in BASIS_NAMES}

        # Handle iodine_fixed first: take from composition directly
        wt_I_organ = comp_organ.get('I', 0.0)
        c_I_fixed = rho_organ * wt_I_organ if 'iodine_fixed' in active else 0.0

        # Basis to LSQ-solve = active minus 'iodine_fixed' marker
        basis_to_solve = [b for b in active if b != 'iodine_fixed']

        # Build A matrix (rows = elements, cols = basis_to_solve)
        # and b vector (target element mass concentrations in organ)
        # Subtract iodine_fixed contribution from b first.
        A_rows = []
        b_vec = []
        for elem in ELEMENTS_TRACKED:
            row = []
            for bname in basis_to_solve:
                row.append(BASIS_MATERIALS[bname][1].get(elem, 0.0))
            A_rows.append(row)
            target = rho_organ * comp_organ.get(elem, 0.0)
            # Subtract iodine_fixed contribution (iodine only contributes to elem='I')
            if elem == 'I':
                target -= c_I_fixed
            b_vec.append(target)
        A = np.asarray(A_rows, dtype=np.float64)
        b = np.asarray(b_vec, dtype=np.float64)

        # LSQ solve, then clamp non-negative
        if len(basis_to_solve) > 0:
            x, _residual, _rank, _sv = np.linalg.lstsq(A, b, rcond=None)
            x = np.clip(x, 0.0, None)
            for i, bname in enumerate(basis_to_solve):
                c[bname] = float(x[i])

        # Set iodine if fixed
        if 'iodine_fixed' in active:
            c['iodine'] = c_I_fixed

        # Compute residual = sum(c_basis) vs rho_organ
        sum_basis = sum(c.values())
        residual_pct = 100.0 * (sum_basis - rho_organ) / max(rho_organ, 1e-9)

        lut[label] = c
        summary.append((label, mat_name, '+'.join(active),
                        c, sum_basis, rho_organ, residual_pct))
    return lut, summary


def print_lut_summary(summary):
    print("\n  ===== Per-label LUT (6-basis) =====")
    print(f"  {'lab':>3}  {'organ':<14}  {'active':<32}  "
          f"{'water':>7} {'lipid':>7} {'collag':>7} {'HA':>7} {'iodine':>9} {'air':>9}  "
          f"{'sum':>6} {'ρ_org':>6} {'resid%':>7}")
    for (label, mat, act, c, sb, rho, res) in summary:
        print(f"  {label:>3}  {mat:<14}  {act:<32}  "
              f"{c['water']:>7.4f} {c['lipid']:>7.4f} {c['collagen']:>7.4f} "
              f"{c['HA']:>7.4f} {c['iodine']:>9.5f} {c['air']:>9.6f}  "
              f"{sb:>6.4f} {rho:>6.3f} {res:>+6.2f}%")


# ---------------------------------------------------------------------------
# Phantom loading (re-used from original)
# ---------------------------------------------------------------------------
# Shared with material_decomp_gt.py
from src.material_decomp_common import load_full_phantom, downsample_to  # noqa: E402


def build_full_volume_v2(P_u8: np.ndarray, lut: dict, fallback_label: int = 4,
                         target_xy: int = 512) -> dict:
    """Apply 6-basis LUT slice-by-slice + downsample. Returns dict of 6 volumes."""
    Z, ny, nx = P_u8.shape
    fb = lut[fallback_label]

    # Build per-basis 256-entry LUT arrays
    arrs = {}
    for bname in BASIS_NAMES:
        a = np.full(256, fb[bname], dtype=np.float32)
        for label, c in lut.items():
            a[label] = c[bname]
        arrs[bname] = a

    out = {b: np.empty((Z, target_xy, target_xy), dtype=np.float32) for b in BASIS_NAMES}

    print(f"  Processing {Z} z-slices ({nx}x{nx} -> {target_xy}x{target_xy}) ...")
    t0 = time.time()
    for z in range(Z):
        sl = P_u8[z]
        for bname in BASIS_NAMES:
            hi = arrs[bname][sl]
            out[bname][z] = downsample_to(hi, target_xy)
        if (z + 1) % 100 == 0 or z == Z - 1:
            elapsed = time.time() - t0
            rate = (z + 1) / elapsed
            eta = (Z - z - 1) / max(rate, 1e-9)
            print(f"    z={z+1:3d}/{Z}  ({rate:.1f} slice/s, ETA {eta:5.1f} s)")
    return out


# ---------------------------------------------------------------------------
# CT loading + preview (re-used / extended from original)
# ---------------------------------------------------------------------------
from src.material_decomp_common import load_ct_slice  # noqa: E402


# Per-material display windows for preview (same as paper Fig 3 + extras)
PREVIEW_VMAX = {
    'water':    1.2,
    'lipid':    1.0,        # adipose-like
    'collagen': 0.5,
    'HA':       1.5,        # paper used 1.5 for Ca display window
    'iodine':   0.012,      # actual aorta value, not paper's 3e-4
    'air':      0.002,      # very low (only relevant in lung)
}


def save_v2_registration(out_dir: Path, ct80, ct140, gt_v2: dict, z_local: int,
                         phantom: str):
    """Big preview figure: 2 rows x 6 cols.
       Row 0: CT80, CT140, sum, sum-ρ_residual, blank, blank
       Row 1: 6 GT channels (water, lipid, collagen, HA, iodine, air)
    """
    fig, axes = plt.subplots(3, 6, figsize=(28, 14))
    ct_w = (-160, 240)

    # --- Row 0: input CTs + sanity checks ---
    axes[0, 0].imshow(ct80,  cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[0, 0].set_title('CT 80 kVp (HU)', fontsize=11)
    axes[0, 1].imshow(ct140, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[0, 1].set_title('CT 140 kVp (HU)', fontsize=11)

    # Sum of all 6 basis at z (should approximate organ density)
    sum_basis = sum(gt_v2[b][z_local] for b in BASIS_NAMES)
    h = axes[0, 2].imshow(sum_basis, cmap='viridis', vmin=0, vmax=2.0)
    axes[0, 2].set_title('Σ basis (≈ ρ_organ)\nshould match anatomy', fontsize=11)
    plt.colorbar(h, ax=axes[0, 2], fraction=0.046)

    # Sanity: implied μ at 80 kVp (using xraydb via NIST)
    # μ = Σ_basis c_basis × μ/ρ_basis(E1)
    mu_E1 = np.zeros_like(sum_basis)
    for bname in BASIS_NAMES:
        rho_b, comp_b = BASIS_MATERIALS[bname]
        mu_over_rho_b = sum(wt * xraydb.mu_elam(elem, E1_KEV * 1000.0, kind='total')
                             for elem, wt in comp_b.items())
        mu_E1 += gt_v2[bname][z_local] * mu_over_rho_b
    mu_w_E1 = sum(wt * xraydb.mu_elam(elem, E1_KEV * 1000.0, kind='total')
                  for elem, wt in BASIS_MATERIALS['water'][1].items())
    implied_hu = 1000.0 * (mu_E1 - mu_w_E1) / mu_w_E1
    diff = ct80 - implied_hu
    h = axes[0, 3].imshow(diff, cmap='RdBu_r', vmin=-200, vmax=200)
    axes[0, 3].set_title('CT80 − v2-GT-implied HU\n(input vs new GT match)', fontsize=11)
    plt.colorbar(h, ax=axes[0, 3], fraction=0.046, label='HU diff')

    # Empty row 0 cells 4, 5
    for j in (4, 5):
        axes[0, j].axis('off')

    # --- Row 1: 6 GT channels (gray, paper-style display) ---
    for j, bname in enumerate(BASIS_NAMES):
        vmax = PREVIEW_VMAX[bname]
        h = axes[1, j].imshow(gt_v2[bname][z_local], cmap='gray', vmin=0, vmax=vmax)
        axes[1, j].set_title(f'{bname} (vmax={vmax:g})', fontsize=11)
        plt.colorbar(h, ax=axes[1, j], fraction=0.046, label='g/cm³')

    # --- Row 2: per-material overlay on CT80 (vessel/bone/lung registration) ---
    # Iodine overlay: vessels in cyan
    iod_mask = np.where(gt_v2['iodine'][z_local] > 0.001,
                        gt_v2['iodine'][z_local], np.nan)
    axes[2, 0].imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[2, 0].imshow(iod_mask, cmap='cool', alpha=0.7, vmin=0, vmax=0.012)
    axes[2, 0].set_title('CT80 + iodine (cyan)\nvessel reg check', fontsize=11)

    # HA (calcium) overlay: bones in red
    HA_mask = np.where(gt_v2['HA'][z_local] > 0.05,
                       gt_v2['HA'][z_local], np.nan)
    axes[2, 1].imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[2, 1].imshow(HA_mask, cmap='autumn', alpha=0.6, vmin=0, vmax=1.5)
    axes[2, 1].set_title('CT80 + HA (red)\nbone reg check', fontsize=11)

    # Air overlay: lung in green
    air_mask = np.where(gt_v2['air'][z_local] > 0.0005,
                        gt_v2['air'][z_local], np.nan)
    axes[2, 2].imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[2, 2].imshow(air_mask, cmap='Greens', alpha=0.5, vmin=0, vmax=0.001205)
    axes[2, 2].set_title('CT80 + air (green)\nlung reg check', fontsize=11)

    # Lipid overlay: adipose in yellow
    lipid_mask = np.where(gt_v2['lipid'][z_local] > 0.1,
                          gt_v2['lipid'][z_local], np.nan)
    axes[2, 3].imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[2, 3].imshow(lipid_mask, cmap='YlOrBr', alpha=0.6, vmin=0, vmax=0.95)
    axes[2, 3].set_title('CT80 + lipid (yellow)\nfat reg check', fontsize=11)

    # Collagen overlay: muscle/skin in purple
    col_mask = np.where(gt_v2['collagen'][z_local] > 0.05,
                        gt_v2['collagen'][z_local], np.nan)
    axes[2, 4].imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[2, 4].imshow(col_mask, cmap='Purples', alpha=0.6, vmin=0, vmax=0.5)
    axes[2, 4].set_title('CT80 + collagen (purple)\nmuscle/skin reg', fontsize=11)

    # Water overlay: soft tissue in blue
    wat_mask = np.where(gt_v2['water'][z_local] > 0.3,
                        gt_v2['water'][z_local], np.nan)
    axes[2, 5].imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    axes[2, 5].imshow(wat_mask, cmap='Blues', alpha=0.6, vmin=0, vmax=1.2)
    axes[2, 5].set_title('CT80 + water (blue)\nsoft tissue reg', fontsize=11)

    for ax in axes[:2, :].ravel():
        ax.axis('off')
    for ax in axes[2, :]:
        ax.axis('off')

    plt.suptitle(f'{phantom}  z={z_local}  -- 6-basis GT v2 (element-conservation LSQ)',
                 fontsize=13)
    plt.tight_layout()
    p = out_dir / f'{phantom}_v2_registration_z{z_local}.png'
    plt.savefig(p, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"    REG: {p}")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phantom', required=True,
                        help='Phantom name (e.g. female_pt106)')
    parser.add_argument('--xcat-root', type=Path,
                        default=Path('/Volumes/Molloilab/Yishu/XCAT'))
    parser.add_argument('--ct80-dir', type=Path,
                        default=Path('/Volumes/Molloilab/Yishu/BasisSimulator_ge_results/80kvp_iodine'))
    parser.add_argument('--ct140-dir', type=Path,
                        default=Path('/Volumes/Molloilab/Yishu/BasisSimulator_ge_results/140kvp_iodine'))
    parser.add_argument('--out-dir', type=Path,
                        default=Path('/Volumes/Molloilab/Yishu/BasisSimulator_ge_results/material_decomp_gt_v2'))
    parser.add_argument('--target-xy', type=int, default=512)
    parser.add_argument('--target-z',  type=int, default=800)
    parser.add_argument('--reg-z',     type=int, default=400)
    args = parser.parse_args()

    out_dir = args.out_dir
    preview_dir = out_dir / '_previews'
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print(f'V2 6-basis material decomposition GT (element-conservation LSQ)')
    print(f'  Phantom    : {args.phantom}')
    print(f'  XCAT dir   : {args.xcat_root}')
    print(f'  Output     : {out_dir}')
    print(f'  Reg-z      : {args.reg_z}')
    print('=' * 70)

    # Build LUT
    print('\n[setup] Building 6-basis LUT (per-label element-conservation LSQ) ...')
    lut, summary = _build_lut_v2()
    print_lut_summary(summary)

    # Save LUT csv
    csv_path = out_dir / 'label_lut_v2.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label', 'material', 'active_basis']
                   + [f'c_{b}_g_cm3' for b in BASIS_NAMES]
                   + ['sum_basis', 'rho_organ', 'residual_pct'])
        for (label, mat, act, c, sb, rho, res) in summary:
            w.writerow([label, mat, act]
                       + [f'{c[b]:.6f}' for b in BASIS_NAMES]
                       + [f'{sb:.6f}', f'{rho:.6f}', f'{res:+.4f}'])
    print(f'\n[setup] saved LUT csv -> {csv_path}')

    # Find phantom raw label file
    phantom = args.phantom
    folder = args.xcat_root / f'{phantom}_phantom'
    candidates = list(folder.glob(f'{phantom}_liver_1600_1400_*_8bit_act_1.raw'))
    if not candidates:
        print(f'\n[ERROR] no liver_act_1.raw found in {folder}', file=sys.stderr)
        return 1
    raw_path = candidates[0]
    m = re.search(r'_liver_1600_1400_(\d+)_8bit_act_1', raw_path.name)
    nz_raw = int(m.group(1))
    print(f'\n[load] phantom raw: {raw_path.name}  (nz_raw={nz_raw})')

    t0 = time.time()
    P = load_full_phantom(str(raw_path), nz_raw=nz_raw, target_z=args.target_z)
    gt_v2 = build_full_volume_v2(P, lut, target_xy=args.target_xy)
    P = None

    # Save 6 .raw files
    for bname in BASIS_NAMES:
        path = out_dir / f'{phantom}_{bname}_{args.target_xy}x{args.target_xy}x{args.target_z}.raw'
        gt_v2[bname].tofile(path)
        print(f'  saved {bname}: {path}  '
              f'(range [{gt_v2[bname].min():.5f}, {gt_v2[bname].max():.5f}])')

    # Registration figure
    ct80_path  = args.ct80_dir  / f'{phantom}_{args.target_xy}x{args.target_xy}x{args.target_z}.raw'
    ct140_path = args.ct140_dir / f'{phantom}_{args.target_xy}x{args.target_xy}x{args.target_z}.raw'
    if ct80_path.exists() and ct140_path.exists():
        ct80  = load_ct_slice(str(ct80_path),  args.reg_z)
        ct140 = load_ct_slice(str(ct140_path), args.reg_z)
        save_v2_registration(preview_dir, ct80, ct140, gt_v2, args.reg_z, phantom)
    else:
        print(f'\n[WARN] CT files missing, skipping registration figure:')
        print(f'  CT80  exists={ct80_path.exists()}: {ct80_path}')
        print(f'  CT140 exists={ct140_path.exists()}: {ct140_path}')

    elapsed = time.time() - t0
    print(f'\n[DONE] {phantom} in {elapsed:.1f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())

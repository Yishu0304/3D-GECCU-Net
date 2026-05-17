"""
build_matdecomp_gt.py — Material decomposition ground truth from XCAT label phantom.

First-prototype version: single phantom (female_pt71), no downsampling.
Outputs the z=400 mid-slice as preview PNG + per-channel .raw, plus a
label LUT csv for inspection.

Method:
  Basis     : water (H2O), hydroxyapatite Ca5(PO4)3OH, iodine
  Energies  : E1=49.2 keV (80 kVp eff), E2=94.1 keV (140 kVp eff, Sn-filtered)
  Iodine    : c_I = rho_material * mass_fraction(I)        [direct from composition]
  Water+Ca  : 2x2 linear system at (E1,E2) after subtracting iodine contribution

Per-pixel output = mass density (g/cm^3). Units mg/ml = x1000, vol fraction = c/rho_pure.

Run: py Z:\\Yishu\\3D-GECCU-Net\\scripts\\build_matdecomp_gt.py
"""

from __future__ import annotations
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Physics constants (E1/E2 energies, element compositions, pure densities)
# imported from src.constants — single source of truth.
from src.constants import (   # noqa: E402
    E1_KEV, E2_KEV,
    WATER_COMP, HA_COMP, I_COMP,
    RHO_PURE_WATER as WATER_RHO,
    RHO_PURE_HA    as HA_RHO,
    RHO_PURE_I     as I_RHO,
)

# ---------------------------------------------------------------------------
# Material registry — transcribed from GE_liver.jl (lines 82-149)
# Each entry: (rho [g/cm^3], {element: mass_fraction})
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

# Label -> material (from GE_liver.jl MATERIAL_MAP_IODINE, lines 203-235)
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


# Active basis subset per label (constrained Method B).
# Basis materials NOT in the active set are STRUCTURALLY FORCED to 0 in the
# solver -- this guarantees no spurious Ca in soft tissue, no spurious iodine
# in non-vessel tissue, etc.
#
# Solve modes (auto-detected from active subset):
#   ('water',)             -> 1 unknown, 2 energies -> LSQ for c_water (over-determined)
#   ('water','HA')         -> 2 unknowns, 2 energies -> exact 2x2 solve
#   ('water','iodine')     -> c_I direct from composition + LSQ for c_water
ACTIVE_BASIS = {
    # Air-like + lung -> only water (low-density water-equivalent)
    0:  ('water',),                # air
    13: ('water',),                # esophagus (XCAT models as air)
    70: ('water',),                # sinus
    6:  ('water',),                # lung

    # Fat -> only water
    1:  ('water',),                # adipose (subcutaneous)
    29: ('water',),                # adipose (pericardium)

    # Soft tissue -> only water
    4:  ('water',),                # muscle
    7:  ('water',),                # muscle (trach/bronch wall)
    10: ('water',),                # liver
    11: ('water',),                # muscle (pancreas/airway)
    12: ('water',),                # stomach
    14: ('water',),                # spleen
    15: ('water',),                # stomach (gall_bladder/myoLV)
    16: ('water',),                # muscle (kidneys/myoRV)
    17: ('water',),                # myoLA
    18: ('water',),                # myoRA
    23: ('water',),                # skin

    # Cartilage -> water + HA (per user request; PiMMD also includes HA here)
    2:  ('water', 'HA'),

    # Bones -> water + HA
    3:  ('water', 'HA'),           # cortical_bone (sternum)
    5:  ('water', 'HA'),           # cortical_bone (rib)
    8:  ('water', 'HA'),           # cortical_bone (generic)
    9:  ('water', 'HA'),           # spine

    # Iodinated blood -> water + iodine (c_I from composition, c_w via LSQ)
    19: ('water', 'iodine'),       # LV blood (0.9% I)
    20: ('water', 'iodine'),       # RV blood (0.7% I)
    21: ('water', 'iodine'),       # LA blood (0.9% I)
    22: ('water', 'iodine'),       # RA blood (0.7% I)
    24: ('water', 'iodine'),       # vein
    25: ('water', 'iodine'),       # artery
    26: ('water', 'iodine'),       # coronary artery
    27: ('water', 'iodine'),       # coronary vein
    28: ('water', 'iodine'),       # aorta
}


# ---------------------------------------------------------------------------
# μ helpers
# ---------------------------------------------------------------------------
from src.physics_utils import mu_over_rho   # noqa: E402

# ---------------------------------------------------------------------------
# Build per-label LUT
# ---------------------------------------------------------------------------
def build_lut() -> tuple[dict, dict]:
    """Constrained Method B: per-label active basis subset.

    Returns:
        lut             : {label: (c_water, c_Ca, c_I)}  g/cm^3
        active_used     : {label: tuple_of_active_basis_names}  -- for csv
    """
    # Pre-compute basis (mu/rho) at the two reference energies
    mwr_E1 = mu_over_rho(WATER_COMP, E1_KEV)
    mwr_E2 = mu_over_rho(WATER_COMP, E2_KEV)
    mhar_E1 = mu_over_rho(HA_COMP,    E1_KEV)
    mhar_E2 = mu_over_rho(HA_COMP,    E2_KEV)
    mi_E1   = mu_over_rho(I_COMP,     E1_KEV)
    mi_E2   = mu_over_rho(I_COMP,     E2_KEV)

    print(f"\n  Basis mass-attn coeff (cm^2/g) at E1={E1_KEV} / E2={E2_KEV} keV:")
    print(f"    water : {mwr_E1:.4f}  /  {mwr_E2:.4f}")
    print(f"    Ca-HA : {mhar_E1:.4f}  /  {mhar_E2:.4f}")
    print(f"    I     : {mi_E1:.4f} /  {mi_E2:.4f}\n")

    # Helper: 1-unknown LSQ for c_water given residual mu after subtracting
    # the contribution of any composition-fixed basis materials.
    def lsq_water(r1, r2):
        return (r1 * mwr_E1 + r2 * mwr_E2) / (mwr_E1 ** 2 + mwr_E2 ** 2)

    lut = {}
    active_used = {}
    for label, mat_name in LABEL_TO_MATERIAL.items():
        rho, comp = MATERIALS[mat_name]
        mu_E1 = rho * mu_over_rho(comp, E1_KEV)
        mu_E2 = rho * mu_over_rho(comp, E2_KEV)
        active = ACTIVE_BASIS.get(label, ('water',))

        c_w, c_Ca, c_I = 0.0, 0.0, 0.0

        if active == ('water',):
            # 1 unknown, 2 energies -> LSQ
            c_w = lsq_water(mu_E1, mu_E2)

        elif active == ('water', 'HA'):
            # 2 unknowns, 2 energies -> exact 2x2 solve
            A = np.array([[mwr_E1, mhar_E1],
                          [mwr_E2, mhar_E2]], dtype=np.float64)
            b = np.array([mu_E1, mu_E2], dtype=np.float64)
            c_w, c_Ca = np.linalg.solve(A, b)

        elif active == ('water', 'iodine'):
            # c_I direct from composition; subtract iodine; LSQ for water
            c_I = rho * comp.get('I', 0.0)
            r1 = mu_E1 - c_I * mi_E1
            r2 = mu_E2 - c_I * mi_E2
            c_w = lsq_water(r1, r2)

        else:
            raise ValueError(f"Unsupported active basis {active} for label {label}")

        lut[label] = (float(c_w), float(c_Ca), float(c_I))
        active_used[label] = active
    return lut, active_used


# ---------------------------------------------------------------------------
# Phantom loading + preprocessing (mirrors GE_liver.jl)
# ---------------------------------------------------------------------------
# load_full_phantom + downsample_to live in src.material_decomp_common
# (shared with material_decomp_gt_v2.py).
from src.material_decomp_common import load_full_phantom, downsample_to  # noqa: E402


# ---------------------------------------------------------------------------
# Full-volume processing: LUT replace + downsample, slice-by-slice (memory safe)
# ---------------------------------------------------------------------------
def build_full_volume(P_u8: np.ndarray,
                      lut: dict,
                      fallback_label: int = 4,
                      target_xy: int = 512) -> tuple:
    """For each z, apply LUT (1600x1600 float32 per channel) then downsample
    to target_xy. Returns 3 buffers shape (Z, target_xy, target_xy) Float32.
    Memory peak per channel ~ 1600*1600*4 = 10 MB during inner loop."""
    Z, ny, nx = P_u8.shape
    assert ny == nx, f"expected square phantom xy after y-pad, got {ny}x{nx}"

    # Build 256-entry LUT arrays
    fb_w, fb_Ca, fb_I = lut[fallback_label]
    arr_w  = np.full(256, fb_w,  dtype=np.float32)
    arr_Ca = np.full(256, fb_Ca, dtype=np.float32)
    arr_I  = np.full(256, fb_I,  dtype=np.float32)
    for label, (cw, cCa, cI) in lut.items():
        arr_w[label]  = cw
        arr_Ca[label] = cCa
        arr_I[label]  = cI

    out_w  = np.empty((Z, target_xy, target_xy), dtype=np.float32)
    out_Ca = np.empty((Z, target_xy, target_xy), dtype=np.float32)
    out_I  = np.empty((Z, target_xy, target_xy), dtype=np.float32)

    t0 = time.time()
    print(f"  Processing {Z} z-slices ({nx}x{nx} -> {target_xy}x{target_xy}) ...")
    for z in range(Z):
        sl = P_u8[z]                                  # (1600, 1600)
        w_hi  = arr_w[sl];   out_w[z]  = downsample_to(w_hi,  target_xy)
        c_hi  = arr_Ca[sl];  out_Ca[z] = downsample_to(c_hi,  target_xy)
        i_hi  = arr_I[sl];   out_I[z]  = downsample_to(i_hi,  target_xy)

        if (z + 1) % 100 == 0 or z == Z - 1:
            elapsed = time.time() - t0
            rate    = (z + 1) / elapsed
            eta     = (Z - z - 1) / max(rate, 1e-9)
            print(f"    z={z+1:3d}/{Z}  ({rate:.1f} slice/s, ETA {eta:5.1f} s)")
    return out_w, out_Ca, out_I


# load_ct_slice lives in src.material_decomp_common (shared with v2).
from src.material_decomp_common import load_ct_slice  # noqa: E402


# ---------------------------------------------------------------------------
# Preview & I/O
# ---------------------------------------------------------------------------
def save_registration(out_dir: Path,
                      ct80, ct140,
                      water, calcium, iodine,
                      z_local: int):
    """Side-by-side CT vs GT plus overlay panels to visually verify
    voxel-to-voxel alignment between the simulated CT and the downsampled GT."""
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))

    # Soft-tissue window for CT
    ct_w = (-160, 240)

    # Row 1: raw CT + raw GT panels
    panels_top = [
        ('CT 80 kVp (HU)',      ct80,    'gray',  ct_w,                      'HU'),
        ('CT 140 kVp (HU)',     ct140,   'gray',  ct_w,                      'HU'),
        ('GT Water',            water,   'gray',  (0.0, 1.2),                'g/cm^3'),
        ('GT Ca (HA)',          calcium, 'gray',  (0.0, 1.5),                'g/cm^3'),
        ('GT Iodine',           iodine,  'gray',  (0.0, 0.012),              'g/cm^3'),
    ]
    for ax, (title, im, cmap, vrng, lbl) in zip(axes[0], panels_top):
        h = ax.imshow(im, cmap=cmap, vmin=vrng[0], vmax=vrng[1])
        ax.set_title(title); ax.axis('off')
        plt.colorbar(h, ax=ax, fraction=0.046, label=lbl)

    # Row 2: CT80 with GT overlays at same coordinates  (registration check)
    # Bone overlay: GT Ca > 0.05 in red on CT
    # Iodine overlay: GT I > 0.001 in cyan on CT
    # Body outline: CT > -500 vs GT (water > 0.05) — agreement check via diff
    bone_mask    = np.where(calcium > 0.05, calcium, np.nan)
    iodine_mask  = np.where(iodine  > 0.001, iodine,  np.nan)

    # Panel: CT80 + Ca overlay (bone alignment)
    ax = axes[1, 0]
    ax.imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    ax.imshow(bone_mask, cmap='autumn', alpha=0.6, vmin=0.0, vmax=1.5)
    ax.set_title('CT 80 + GT Ca overlay  (bone reg. check)'); ax.axis('off')

    # Panel: CT80 + Iodine overlay (vessel alignment)
    ax = axes[1, 1]
    ax.imshow(ct80, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    ax.imshow(iodine_mask, cmap='cool', alpha=0.7, vmin=0.0, vmax=0.012)
    ax.set_title('CT 80 + GT Iodine overlay  (vessel reg. check)'); ax.axis('off')

    # Panel: CT140 + Ca + Iodine combined overlay
    ax = axes[1, 2]
    ax.imshow(ct140, cmap='gray', vmin=ct_w[0], vmax=ct_w[1])
    ax.imshow(bone_mask,    cmap='autumn', alpha=0.6, vmin=0.0, vmax=1.5)
    ax.imshow(iodine_mask,  cmap='cool',   alpha=0.7, vmin=0.0, vmax=0.012)
    ax.set_title('CT 140 + Ca (red) + I (cyan)'); ax.axis('off')

    # Panel: body outline mismatch  (CT body mask XOR GT body mask)
    ct_body = ct80 > -500             # body voxels (rough)
    gt_body = water > 0.05
    xor = np.logical_xor(ct_body, gt_body).astype(np.uint8)
    ax = axes[1, 3]
    ax.imshow(xor, cmap='hot', vmin=0, vmax=1)
    n_mismatch = int(xor.sum())
    n_total = ct_body.sum() + gt_body.sum()
    ax.set_title(f'Body mask XOR  ({n_mismatch}/{n_total} pixels)'); ax.axis('off')

    # Panel: per-pixel diff CT80 - implied μ from GT (sanity)
    # Implied μ at E1 (49.2 keV) from GT (cm^-1) = c_w*μ_w + c_Ca*μ_HA + c_I*μ_I
    from src.constants import MU_WATER_E1, MU_HA_E1, MU_I_E1
    implied_mu80 = water * MU_WATER_E1 + calcium * MU_HA_E1 + iodine * MU_I_E1
    # CT HU at E1: HU = 1000 * (mu - mu_w) / mu_w
    implied_hu80 = 1000.0 * (implied_mu80 - MU_WATER_E1) / MU_WATER_E1
    diff = ct80 - implied_hu80
    ax = axes[1, 4]
    h = ax.imshow(diff, cmap='RdBu_r', vmin=-200, vmax=200)
    ax.set_title('CT80(HU) - GT-implied HU  (CT physics check)'); ax.axis('off')
    plt.colorbar(h, ax=ax, fraction=0.046, label='HU diff')

    plt.suptitle(f'female_pt71 z={z_local}  registration check '
                 f'(CT 512x512 vs GT 1600->512 area-resampled)',
                 fontsize=13)
    plt.tight_layout()
    p = out_dir / f'registration_z{z_local}.png'
    plt.savefig(p, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"    REG: {p}")


def save_lut_csv(out_dir: Path, lut: dict, active_used: dict):
    p = out_dir / 'label_lut.csv'
    with open(p, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label', 'material', 'active_basis',
                    'c_water_g_cm3', 'c_Ca_HA_g_cm3', 'c_I_g_cm3'])
        for label in sorted(lut.keys()):
            cw, cCa, cI = lut[label]
            active_str = '+'.join(active_used[label])
            w.writerow([label, LABEL_TO_MATERIAL[label], active_str,
                        f'{cw:.6f}', f'{cCa:.6f}', f'{cI:.6f}'])
    print(f"    CSV: {p}")


def save_meta(out_dir: Path, phantom_path: str, z_local: int):
    p = out_dir / 'meta.txt'
    with open(p, 'w', encoding='utf-8') as f:
        f.write("Material decomposition GT  (batch over all XCAT phantoms)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Source root    : {phantom_path}\n")
        f.write(f"Reg-check z    : {z_local}\n")
        f.write("Phantom (full)  : 1600 x 1600 x 800  (post-preprocessing, before downsample)\n")
        f.write("GT (downsampled): 512 x 512 x 800    (matches CT recon grid voxel-by-voxel)\n")
        f.write("Voxel (full)    : 0.2 mm isotropic\n")
        f.write("Voxel (downsamp): 0.625 mm xy (32 cm FOV / 512), 0.2 mm z\n")
        f.write("Preprocessing   : z-center-crop(800) -> y-pad(1400->1600) -> material LUT\n")
        f.write("                  -> area-weighted downsample 1600->512 (skimage.resize\n")
        f.write("                     order=1 bilinear, anti_aliasing=True)\n")
        f.write("                 [NO y-flip: GE_liver.jl flips on load AND flips back\n")
        f.write("                  before saving CT raw, net zero -> GT must skip y-flip too]\n")
        f.write(f"Slice saved    : z = {z_local} / 800\n\n")
        f.write("Basis materials\n")
        f.write(f"  water (H2O)                       : rho = {WATER_RHO} g/cm^3\n")
        f.write(f"  hydroxyapatite Ca5(PO4)3(OH)      : rho = {HA_RHO}   g/cm^3\n")
        f.write(f"  iodine (elemental)                : rho = {I_RHO}   g/cm^3\n\n")
        f.write("Reference energies\n")
        f.write(f"  E1 = {E1_KEV} keV  (80 kVp effective, Al filter)\n")
        f.write(f"  E2 = {E2_KEV} keV  (140 kVp effective, Al + 0.6 mm Sn)\n\n")
        f.write("Method  (constrained Method B, per-label active basis)\n")
        f.write("  Each label has an explicit ACTIVE_BASIS subset.\n")
        f.write("  Basis materials NOT in the subset are STRUCTURALLY forced to 0.\n")
        f.write("  Solver branches:\n")
        f.write("    ('water',)         -> 1 unknown / 2 energies -> LSQ for c_water\n")
        f.write("    ('water','HA')     -> 2 unknowns / 2 energies -> exact 2x2 solve\n")
        f.write("    ('water','iodine') -> c_I = rho*wt(I) [direct]; c_water via LSQ\n")
        f.write("  See ACTIVE_BASIS dict in build_matdecomp_gt.py for per-label assignment.\n")
        f.write("  Soft tissue / fat / lung / air: c_Ca = c_I = 0 (guaranteed).\n")
        f.write("  Bone: c_I = 0 (guaranteed); cartilage uses {water, HA}.\n")
        f.write("  Iodinated blood: c_Ca = 0 (guaranteed).\n")
    print(f"    META: {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Per-phantom worker (batch building block)
# ---------------------------------------------------------------------------
def process_phantom(folder_path: Path,
                    ct80_dir: Path,
                    ct140_dir: Path,
                    out_dir: Path,
                    preview_dir: Path,
                    lut: dict,
                    target_xy: int = 512,
                    target_z: int = 800,
                    reg_z: int = 400) -> bool:
    """Process ONE phantom folder. Returns True on success, False on skip/fail.
    Resumable: if all 3 output .raw already exist, skip phantom entirely."""
    folder = folder_path.name                                    # female_pt71_phantom
    patient = folder.replace('_phantom', '')                     # female_pt71

    # Locate raw label file + parse Z
    candidates = list(folder_path.glob(f'{patient}_liver_1600_1400_*_8bit_act_1.raw'))
    if not candidates:
        print(f"  [SKIP] no liver _act_1.raw found for {patient}")
        return False
    raw_path = candidates[0]
    m = re.search(r'_liver_1600_1400_(\d+)_8bit_act_1', raw_path.name)
    if not m:
        print(f"  [SKIP] cannot parse Z from {raw_path.name}")
        return False
    nz_raw = int(m.group(1))

    out_paths = {
        'water':   out_dir / f'{patient}_water_{target_xy}x{target_xy}x{target_z}.raw',
        'calcium': out_dir / f'{patient}_calcium_{target_xy}x{target_xy}x{target_z}.raw',
        'iodine':  out_dir / f'{patient}_iodine_{target_xy}x{target_xy}x{target_z}.raw',
    }
    if all(p.exists() for p in out_paths.values()):
        print(f"  [SKIP] {patient}: all 3 outputs already exist")
        return True

    ct80_path  = ct80_dir  / f'{patient}_512x512x800.raw'
    ct140_path = ct140_dir / f'{patient}_512x512x800.raw'
    if not ct80_path.exists() or not ct140_path.exists():
        print(f"  [SKIP] {patient}: CT files missing "
              f"(80={ct80_path.exists()}, 140={ct140_path.exists()})")
        return False

    t0 = time.time()
    P = load_full_phantom(str(raw_path), nz_raw=nz_raw, target_z=target_z)
    water, calcium, iodine = build_full_volume(P, lut, target_xy=target_xy)
    P = None

    water.tofile(out_paths['water'])
    calcium.tofile(out_paths['calcium'])
    iodine.tofile(out_paths['iodine'])

    # Single registration figure at reg_z for visual sanity
    try:
        ct80  = load_ct_slice(str(ct80_path),  reg_z)
        ct140 = load_ct_slice(str(ct140_path), reg_z)
        save_registration(preview_dir,
                          ct80, ct140,
                          water[reg_z], calcium[reg_z], iodine[reg_z], reg_z)
        # Rename so all phantom previews live in one folder identifiable by patient
        src = preview_dir / f'registration_z{reg_z}.png'
        dst = preview_dir / f'{patient}_registration_z{reg_z}.png'
        if src.exists():
            if dst.exists():
                dst.unlink()
            src.rename(dst)
    except Exception as e:
        print(f"  [WARN] {patient}: registration figure failed: {e}")

    elapsed = time.time() - t0
    print(f"  [OK]   {patient}  Z_raw={nz_raw}  -> {target_xy}x{target_xy}x{target_z}  "
          f"in {elapsed:5.1f}s  "
          f"(water[{water.min():.3f},{water.max():.3f}] "
          f"Ca[{calcium.min():.3f},{calcium.max():.3f}] "
          f"I[{iodine.min():.5f},{iodine.max():.5f}])")
    return True


def main():
    xcat_dir   = Path(r"Z:\Yishu\XCAT")
    ct80_dir   = Path(r"Z:\Yishu\BasisSimulator_ge_results\80kvp_iodine")
    ct140_dir  = Path(r"Z:\Yishu\BasisSimulator_ge_results\140kvp_iodine")
    out_dir    = Path(r"Z:\Yishu\BasisSimulator_ge_results\matdecomp_gt")
    preview_dir = out_dir / "_previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    target_xy = 512
    target_z  = 800
    reg_z     = 400

    print("=" * 70)
    print("BATCH material decomposition GT")
    print(f"  XCAT dir   : {xcat_dir}")
    print(f"  CT 80kVp   : {ct80_dir}")
    print(f"  CT 140kVp  : {ct140_dir}")
    print(f"  Output     : {out_dir}")
    print(f"  Previews   : {preview_dir}")
    print(f"  Target     : {target_xy}x{target_xy}x{target_z}, reg_z={reg_z}")
    print("=" * 70)

    print("\n[setup] Building label LUT (shared across all phantoms) ...")
    lut, active_used = build_lut()
    save_lut_csv(out_dir, lut, active_used)

    folders = sorted(p for p in xcat_dir.iterdir()
                     if p.is_dir() and p.name.endswith('_phantom'))
    n_total = len(folders)
    print(f"\n[setup] Found {n_total} phantom folders")

    t_batch = time.time()
    n_ok = n_skip = n_fail = 0
    for i, folder in enumerate(folders, 1):
        elapsed_min = (time.time() - t_batch) / 60
        eta_min = elapsed_min * (n_total - i + 1) / max(i - 1, 1) if i > 1 else 0
        print(f"\n[{i:2d}/{n_total}] {folder.name}  (elapsed {elapsed_min:.1f} min, ETA {eta_min:.1f} min)")
        try:
            ok = process_phantom(folder, ct80_dir, ct140_dir,
                                 out_dir, preview_dir, lut,
                                 target_xy=target_xy, target_z=target_z,
                                 reg_z=reg_z)
            if ok:
                n_ok += 1
            else:
                n_skip += 1
        except Exception as e:
            n_fail += 1
            print(f"  [FAIL] {folder.name}: {type(e).__name__}: {e}", file=sys.stderr)
            import traceback; traceback.print_exc()

    save_meta(out_dir, str(xcat_dir), reg_z)
    total_min = (time.time() - t_batch) / 60
    print("\n" + "=" * 70)
    print(f"BATCH DONE in {total_min:.1f} min  |  ok={n_ok}, skip={n_skip}, fail={n_fail}")
    print("=" * 70)


if __name__ == '__main__':
    main()

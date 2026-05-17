#!/usr/bin/env python3
"""
Xue 2017 Statistical Image-Domain Multi-Material Decomposition (PWSQS) baseline.

Reference:
    Xue Y, Ruan R, Hu X, Kuang Y, Wang J, Long Y, Niu T.
    "Statistical image-domain multimaterial decomposition for dual-energy CT."
    Medical Physics 44(3):886-901, 2017.

Per-pixel cost (image-domain MMD):
    Psi(c) = (A c - mu)^T V^-1 (A c - mu) + sum_l beta_l * R_l(c_l)
where R_l uses Xue's hyperbola edge-preserving potential
    psi_l(t) = (delta_l^2 / 3) * (sqrt(1 + 3*(t/delta_l)^2) - 1).

Optimization: pixel-wise separable quadratic surrogate (PWSQS), all voxels
updated in parallel each iteration (Xue 2017 Section 2.C).

Adaptations vs. the original paper -- because the GECCU-Net GT is in mass
density (g/cm^3), not volume fractions:
  * A holds mass-attenuation coefficients (cm^2/g); c is mass density.
  * Sum-to-one constraint is DROPPED (not valid for mass density when air /
    lung / fat are present). Only c >= 0 is enforced.
  * "At-most-three materials per pixel" is trivially satisfied: we only
    have 3 basis materials (water, hydroxyapatite-Ca, iodine), so the paper's
    triplet library reduces to a single triplet -- no triplet selection.
  * Default regularizer is 3D 6-neighbor (matches the 3D GECCU pipeline);
    --reg-2d switches to the paper's slice-wise 4-neighbor.

Comparison group naming maps to Xue 2017 Sec. 3 as:
  * `baseline_lsq.py` (existing)        ~ "direct inversion" (Mendoca-style)
  * `baseline_xue2017.py` (this file)   ~ "proposed method" (PWSQS)

Usage mirrors baseline_lsq.py exactly so it slots into the same eval flow:

  # Per-fold over a finished kfold experiment:
  python scripts/baseline_xue2017.py \
      --kfold-dir results/kfold/exp3_lpips_alex \
      --data-root Z:/Yishu/BasisSimulator_ge_results \
      --num-iter 30

  # Or a fixed phantom list:
  python scripts/baseline_xue2017.py \
      --phantoms female_pt106 female_pt117 \
      --data-root Z:/Yishu/BasisSimulator_ge_results

Memory note: a single 800x512x512 phantom keeps a peak working set of roughly
15-20 GB in float32. If RAM-constrained, use --chunk-z to process in z-slabs
with 1-voxel overlap (3D regularizer needs +/- 1 z-neighbor).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# evaluate_all is pure numpy/skimage -- always import from src for full
# consistency with training-time evaluation (scripts/evaluate.py).
from src.metrics import evaluate_all       # noqa: E402
from src.physics_utils import hu_to_mu     # noqa: E402

# src.datasets and src.utils transitively import torch. Try them first; fall
# back to local inlines so this baseline runs in plain-numpy environments
# (the math here is pure numpy and doesn't need torch).
try:
    from src.datasets import load_real_volume  # type: ignore  # noqa: E402
    from src.utils import dump_json, load_config  # type: ignore  # noqa: E402
except ImportError as _e:
    print(f"[xue2017] note: torch-dependent src.* imports failed ({_e}); "
          f"using local inlines for load_real_volume / dump_json / load_config",
          file=sys.stderr)
    import json as _json
    import yaml as _yaml

    def load_real_volume(data_root, phantom: str,
                         vol_shape: Tuple[int, int, int] = (800, 512, 512),
                         vol_tag: str = "512x512x800",
                         into_ram: bool = True):
        """Local copy of src.datasets.load_real_volume (numpy-only).
        Layout matches BasisSimulator_ge_results: 80kvp_iodine,
        140kvp_iodine, material_decomp_gt_iodine."""
        data_root = Path(data_root)
        paths = {
            "kvp80":   data_root / "80kvp_iodine"
                      / f"{phantom}_{vol_tag}.raw",
            "kvp140":  data_root / "140kvp_iodine"
                      / f"{phantom}_{vol_tag}.raw",
            "water":   data_root / "material_decomp_gt_iodine"
                      / f"{phantom}_water_{vol_tag}.raw",
            "calcium": data_root / "material_decomp_gt_iodine"
                      / f"{phantom}_calcium_{vol_tag}.raw",
            "iodine":  data_root / "material_decomp_gt_iodine"
                      / f"{phantom}_iodine_{vol_tag}.raw",
        }
        if into_ram:
            def _load(p):
                return np.fromfile(p, dtype=np.float32).reshape(vol_shape)
        else:
            def _load(p):
                return np.array(np.memmap(p, dtype=np.float32, mode="r",
                                          shape=vol_shape))
        inp = np.stack([_load(paths["kvp80"]), _load(paths["kvp140"])]
                       ).astype(np.float32)
        tgt = np.stack([_load(paths["water"]), _load(paths["calcium"]),
                        _load(paths["iodine"])]).astype(np.float32)
        return inp, tgt

    def dump_json(path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            _json.dump(data, f, indent=2)

    def load_config(path):
        with open(Path(path), "r") as f:
            return _yaml.safe_load(f)


# Channel order + display vmax mirrored from scripts/evaluate.py so the
# preview PNGs use the same windows as training-time eval (paper Fig 3).


# Visualisation helpers live in src.viz — call them with the Xue 2017 method
# label.  All three baselines (GECCU-net, LSQ, Xue) share one implementation.
from src.viz import (   # noqa: E402
    save_raw_predictions,
    save_lineprofile_pngs as _viz_save_lineprofile_pngs,
    save_slice_previews   as _viz_save_slice_previews,
)


def save_lineprofile_pngs(per_phantom_metrics: Dict, line_cfgs,
                          phantom: str, out_dir: Path) -> None:
    _viz_save_lineprofile_pngs(per_phantom_metrics, line_cfgs, phantom, out_dir,
                               method_label="Xue 2017",
                               pred_color="tab:orange")


def save_slice_previews(pred: np.ndarray, gt: np.ndarray,
                        phantom: str, out_dir: Path,
                        slices) -> None:
    _viz_save_slice_previews(pred, gt, phantom, out_dir, slices,
                             method_label="Xue 2017",
                             mask_target="none")


# ---------------------------------------------------------------------------
# Mass-attenuation coefficients mu/rho (cm^2/g) at the two effective energies.
# All physics constants imported from src.constants — the single source of
# truth for water/HA/iodine values. Air is added here as the 4th "filler"
# basis specific to the Xue formulation.
# ---------------------------------------------------------------------------
from src.constants import (   # noqa: E402
    E1_KEV, E2_KEV,
    MU_WATER_E1, MU_HA_E1, MU_I_E1,
    MU_WATER_E2_FALLBACK, MU_HA_E2_FALLBACK, MU_I_E2_FALLBACK,
    MU_AIR_E1_FALLBACK, MU_AIR_E2_FALLBACK,
    RHO_PURE_WATER as RHO_WATER,
    RHO_PURE_HA    as RHO_HA,
    RHO_PURE_I     as RHO_I,
    RHO_PURE_AIR   as RHO_AIR,
)

BASIS_NAMES = ("water", "calcium", "iodine", "air")
BASIS_RHO   = np.array([RHO_WATER, RHO_HA, RHO_I, RHO_AIR], dtype=np.float64)

# Triplet library (Xue 2017 sec 2.A: at-most-three constraint with material-
# triplet variation per pixel). Each entry is the 3-channel subset (out of 4)
# whose volume fractions can be non-zero. Order chosen so feasible-tied
# pixels prefer the simplest triplet (soft tissue + bone before iodine).
TRIPLET_LIBRARY = (
    (0, 1, 3),  # 0: water, calcium, air      -- soft tissue / bone / fat / lung
    (0, 2, 3),  # 1: water, iodine, air       -- iodinated blood + soft tissue
    (0, 1, 2),  # 2: water, calcium, iodine   -- iodinated bone (rare)
    (1, 2, 3),  # 3: calcium, iodine, air     -- non-physical (rare fallback)
)
NUM_TRIPLETS = len(TRIPLET_LIBRARY)


def build_lac_matrix(use_xraydb: bool = False) -> np.ndarray:
    """Return LAC matrix M of shape (2, 4): rows = [E1=low/80kVp, E2=high/140kVp],
    cols = [water, hydroxyapatite-Ca, iodine, air]. Units cm^-1.

    LAC = mass-attn (cm^2/g) * pure-material density (g/cm^3). This is what
    the volume-fraction equation mu_E = sum_l (LAC_lE) * x_l requires.
    """
    if use_xraydb:
        import importlib.util
        if importlib.util.find_spec("xraydb") is None:
            print("[xue2017] xraydb not installed; using fallback constants",
                  file=sys.stderr)
            use_xraydb = False
    if use_xraydb:
        from src.constants import WATER_COMP, HA_COMP, I_COMP
        from src.physics_utils import mu_over_rho
        AIR_COMP = {'C': 0.000124, 'N': 0.755268, 'O': 0.231781, 'Ar': 0.012817}

        mu_w_E1   = mu_over_rho(WATER_COMP, E1_KEV)
        mu_w_E2   = mu_over_rho(WATER_COMP, E2_KEV)
        mu_ha_E1  = mu_over_rho(HA_COMP,    E1_KEV)
        mu_ha_E2  = mu_over_rho(HA_COMP,    E2_KEV)
        mu_i_E1   = mu_over_rho(I_COMP,     E1_KEV)
        mu_i_E2   = mu_over_rho(I_COMP,     E2_KEV)
        mu_air_E1 = mu_over_rho(AIR_COMP,   E1_KEV)
        mu_air_E2 = mu_over_rho(AIR_COMP,   E2_KEV)
    else:
        mu_w_E1, mu_w_E2     = MU_WATER_E1, MU_WATER_E2_FALLBACK
        mu_ha_E1, mu_ha_E2   = MU_HA_E1,    MU_HA_E2_FALLBACK
        mu_i_E1, mu_i_E2     = MU_I_E1,     MU_I_E2_FALLBACK
        mu_air_E1, mu_air_E2 = MU_AIR_E1_FALLBACK, MU_AIR_E2_FALLBACK

    M_mass = np.array([
        [mu_w_E1,  mu_ha_E1, mu_i_E1, mu_air_E1],
        [mu_w_E2,  mu_ha_E2, mu_i_E2, mu_air_E2],
    ], dtype=np.float64)

    # LAC = mass-attn * density per column
    M_lac = M_mass * BASIS_RHO[None, :]
    return M_lac, M_mass




# ---------------------------------------------------------------------------
# Noise variance of mu_low / mu_high estimated from a homogeneous central ROI.
# We pick a soft-tissue cube near the volume center because the central voxels
# of these phantoms are reliably inside the body. User can override via --
# variance-ratio if a more accurate value is known.
# ---------------------------------------------------------------------------
def estimate_noise_variance(mu_low: np.ndarray, mu_high: np.ndarray,
                            roi_size: int = 32) -> Tuple[float, float]:
    D, H, W = mu_low.shape
    z0 = max(0, D // 2 - roi_size // 2)
    y0 = max(0, H // 2 - roi_size // 2)
    x0 = max(0, W // 2 - roi_size // 2)
    rl = mu_low [z0:z0 + roi_size, y0:y0 + roi_size, x0:x0 + roi_size]
    rh = mu_high[z0:z0 + roi_size, y0:y0 + roi_size, x0:x0 + roi_size]
    return float(np.var(rl)), float(np.var(rh))


# ---------------------------------------------------------------------------
# Triplet selection by HU-based heuristic. Mirrors how the GT was generated
# (scripts/material_decomp_gt.py uses per-label active basis subsets); we
# don't have labels at inference time, but the same hard physical constraint
# can be approximated from the (HU_80, HU_140) signature:
#
#   - "Iodine-likely" voxels:  HU_80 - HU_140 > diff_threshold AND HU_80 in
#     [-air_threshold, +bone_threshold] -> triplet 1 (water, iodine, air).
#   - Everything else (soft tissue / fat / lung / bone / air) -> triplet 0
#     (water, Ca, air).
#
# This avoids Mendoca's tiebreaker ambiguity in regions where multiple
# triplets fit feasibly but only one is anatomically plausible. Triplets 2
# and 3 from the library (iodinated bone, no-water) are not used in the
# baseline; they cover non-physical cases that don't appear in our XCAT
# phantoms.
#
# After triplet assignment, each pixel's 3 active fractions are obtained
# from direct 3x3 inversion (Mendoca-style):  [LAC; LAC; 1's] x = [mu; mu; 1].
# ---------------------------------------------------------------------------
def init_triplet_hu_based(mu_low: np.ndarray, mu_high: np.ndarray,
                          M_lac: np.ndarray,
                          hu_diff_threshold: float = 150.0,
                          bone_threshold_hu: float = 700.0,
                          air_threshold_hu: float = -200.0,
                          verbose: bool = True
                          ) -> Tuple[np.ndarray, np.ndarray]:
    D, H, W = mu_low.shape
    mu_water_E1 = M_lac[0, 0]
    mu_water_E2 = M_lac[1, 0]

    # HU at each energy (water = 0).
    hu_low  = (mu_low  / mu_water_E1 - 1.0) * 1000.0
    hu_high = (mu_high / mu_water_E2 - 1.0) * 1000.0
    hu_diff = hu_low - hu_high

    # Default: triplet 0 (water, Ca, air). Switch to triplet 1 (water, I,
    # air) only where the iodine signature is clear.
    triplet_idx = np.zeros((D, H, W), dtype=np.uint8)
    iodine_mask = ((hu_diff > hu_diff_threshold)
                   & (hu_low > air_threshold_hu)
                   & (hu_low < bone_threshold_hu))
    triplet_idx[iodine_mask] = 1

    if verbose:
        n_t0 = int((triplet_idx == 0).sum())
        n_t1 = int((triplet_idx == 1).sum())
        N = triplet_idx.size
        print(f"  [init] HU-heuristic triplets:  T0(w,Ca,air)={n_t0/N*100:.2f}%  "
              f"T1(w,I,air)={n_t1/N*100:.2f}%  "
              f"(thresholds diff>{hu_diff_threshold}, "
              f"HU in ({air_threshold_hu}, {bone_threshold_hu}))",
              flush=True)

    # Direct 3x3 inversion within each triplet to get x.
    x_init = np.zeros((4, D, H, W), dtype=np.float32)
    for t_idx, triplet in enumerate(TRIPLET_LIBRARY[:2]):    # only T0, T1
        mask_t = (triplet_idx == t_idx)
        if not mask_t.any():
            continue
        A_aug = np.array([
            [M_lac[0, triplet[0]], M_lac[0, triplet[1]], M_lac[0, triplet[2]]],
            [M_lac[1, triplet[0]], M_lac[1, triplet[1]], M_lac[1, triplet[2]]],
            [1.0, 1.0, 1.0],
        ], dtype=np.float64)
        A_inv = np.linalg.inv(A_aug)

        # Per-pixel solve: x_r = A_inv[r, :] @ [mu_low; mu_high; 1].
        for a, l in enumerate(triplet):
            x_r = (A_inv[a, 0] * mu_low
                   + A_inv[a, 1] * mu_high
                   + A_inv[a, 2])
            x_init[l][mask_t] = np.clip(x_r[mask_t], 0.0, 1.0).astype(np.float32)

    # Renormalize sum to 1 per pixel (clipping might break sum-to-one).
    s = x_init.sum(axis=0, keepdims=True)
    x_init = x_init / np.maximum(s, 1e-12)
    return x_init, triplet_idx


# ---------------------------------------------------------------------------
# Hyperbola potential and its surrogate weights.
#   psi(t)        = (delta^2 / 3) * (sqrt(1 + 3*(t/delta)^2) - 1)
#   dpsi(t)       = t / sqrt(1 + 3*(t/delta)^2)                  -- gradient
#   omega(t)      = dpsi(t)/t = 1 / sqrt(1 + 3*(t/delta)^2)      -- Huber curvature
# Both stable at t = 0.
# ---------------------------------------------------------------------------
def hyperbola(t: np.ndarray, delta: float) -> Tuple[np.ndarray, np.ndarray]:
    s = np.sqrt(1.0 + 3.0 * (t / delta) ** 2)
    omega = 1.0 / s
    dpsi = t * omega
    return dpsi, omega


def _accumulate_neighbor_terms(c_l: np.ndarray, delta_l: float,
                               reg_3d: bool) -> Tuple[np.ndarray, np.ndarray]:
    """For one material image c_l (D,H,W), accumulate sum_k dpsi(c_lp - c_lk)
    and sum_k omega(c_lp - c_lk) over the chosen neighborhood.

    Boundary policy: a neighbor outside the volume contributes nothing
    (Neumann / zero-difference -- matches the implicit boundary in image-grid
    edge-preserving regularizers).

    Returns (grad_sum, omega_sum), each shape (D, H, W).
    """
    grad_sum = np.zeros_like(c_l, dtype=np.float64)
    omega_sum = np.zeros_like(c_l, dtype=np.float64)

    def add_pair(diff: np.ndarray, mask: Tuple[slice, ...]):
        dp, om = hyperbola(diff, delta_l)
        grad_sum[mask] += dp
        omega_sum[mask] += om

    # In-plane (always)
    # +y neighbor:  diff[p] = c[p] - c[p+1y]
    diff = c_l[:, :-1, :] - c_l[:, 1:, :]
    add_pair(diff, (slice(None), slice(0, -1), slice(None)))
    # -y neighbor
    diff = c_l[:, 1:, :] - c_l[:, :-1, :]
    add_pair(diff, (slice(None), slice(1, None), slice(None)))
    # +x
    diff = c_l[:, :, :-1] - c_l[:, :, 1:]
    add_pair(diff, (slice(None), slice(None), slice(0, -1)))
    # -x
    diff = c_l[:, :, 1:] - c_l[:, :, :-1]
    add_pair(diff, (slice(None), slice(None), slice(1, None)))

    if reg_3d:
        # +z
        diff = c_l[:-1] - c_l[1:]
        add_pair(diff, (slice(0, -1), slice(None), slice(None)))
        # -z
        diff = c_l[1:] - c_l[:-1]
        add_pair(diff, (slice(1, None), slice(None), slice(None)))

    return grad_sum, omega_sum


# ---------------------------------------------------------------------------
# One PWSQS iteration -- updates ALL voxels in parallel (separability of the
# pixel-wise surrogate; Xue 2017 eq 16, 24-26).
#
# Surrogate per pixel p:
#   phi_p^{(n)}(c_p) = (1/2) c_p^T H_p c_p + q_p^T c_p
#
#   H_p = 2 * A^T V^-1 A + diag(H_R[:, p])             (eq 25)
#   q_p = 2 A^T V^-1 A c_p^{(n)} - 2 A^T V^-1 mu_p
#         + grad_R[:, p]   - H_p^T c_p^{(n)}            (eq 26)
#
# Since H_R is diagonal and 2 A^T V^-1 A is symmetric, H_p is symmetric,
# H_p^T = H_p. Substituting q into H_p c* = -q_p simplifies to:
#
#   H_p c* = 2 A^T V^-1 mu_p + diag(H_R[:, p]) c_p^{(n)} - grad_R[:, p]
#
# We solve this 3x3 system per voxel (vectorized in z-slab batches).
# ---------------------------------------------------------------------------
def pwsqs_step(x: np.ndarray,
               triplet_idx: np.ndarray,
               mu_low: np.ndarray, mu_high: np.ndarray,
               AtVA: np.ndarray, AtV: np.ndarray,
               beta: np.ndarray, delta: np.ndarray,
               reg_3d: bool,
               batch_voxels: int = 4_000_000) -> np.ndarray:
    """One PWSQS iteration with per-pixel FIXED triplet (assigned at init).

    Per-pixel constrained QP over the triplet's 3 active fractions:
        min  (1/2) x_p^T H_p x_p + q_p^T x_p
        s.t. sum(x_p) = 1, 0 <= x_p <= 1
    Closed-form Lagrangian for the equality + clip + renormalize for box.

    Inactive channels (e.g., x_I in T0 pixels, x_Ca in T1 pixels) stay 0
    by construction.

    x: (4, D, H, W) float32 with sum-to-one. Returns updated x.
    """
    L0 = 4
    D, H, W = mu_low.shape

    # Data-fidelity rhs per channel.
    AtVm = np.empty((L0, D, H, W), dtype=np.float32)
    for l in range(L0):
        AtVm[l] = (AtV[l, 0] * mu_low + AtV[l, 1] * mu_high).astype(np.float32)

    # Regularization grad / Hessian-diag per material.
    grad_R = np.empty((L0, D, H, W), dtype=np.float32)
    H_Rdiag = np.empty((L0, D, H, W), dtype=np.float32)
    for l in range(L0):
        gs, oms = _accumulate_neighbor_terms(x[l], delta[l], reg_3d)
        grad_R [l] = (beta[l] * gs ).astype(np.float32)
        H_Rdiag[l] = (4.0 * beta[l] * oms).astype(np.float32)

    x_new = np.zeros_like(x)

    # Update each triplet group separately. We only iterate over T0 and T1
    # because init_triplet_hu_based only assigns those two.
    for t_idx, triplet in enumerate(TRIPLET_LIBRARY[:2]):
        mask = (triplet_idx == t_idx)
        N_t = int(mask.sum())
        if N_t == 0:
            continue
        active = triplet                                      # (i, j, k)
        AtVA_tau = AtVA[np.ix_(active, active)]               # (3, 3)

        rhs_tau = np.empty((N_t, 3), dtype=np.float32)
        diag_tau = np.empty((N_t, 3), dtype=np.float32)
        for a, l in enumerate(active):
            rhs_tau[:, a] = (AtVm[l][mask]
                             - grad_R[l][mask]
                             + H_Rdiag[l][mask] * x[l][mask])
            diag_tau[:, a] = H_Rdiag[l][mask]

        sol = np.empty((N_t, 3), dtype=np.float32)
        idx3 = np.arange(3)
        for s_idx in range(0, N_t, batch_voxels):
            e_idx = min(N_t, s_idx + batch_voxels)
            chunk = e_idx - s_idx
            H_chunk = np.broadcast_to(AtVA_tau, (chunk, 3, 3)).copy()
            H_chunk[:, idx3, idx3] += diag_tau[s_idx:e_idx].astype(np.float64)

            rhs_pair = np.empty((chunk, 3, 2), dtype=np.float64)
            rhs_pair[:, :, 0] = rhs_tau[s_idx:e_idx]
            rhs_pair[:, :, 1] = 1.0
            sol_pair = np.linalg.solve(H_chunk, rhs_pair)     # (chunk, 3, 2)
            x_unc = sol_pair[:, :, 0]
            Hi_e  = sol_pair[:, :, 1]

            sum_x  = x_unc.sum(axis=-1)
            sum_He = Hi_e.sum(axis=-1)
            lam    = (sum_x - 1.0) / np.maximum(sum_He, 1e-12)
            x_chunk = x_unc - lam[:, None] * Hi_e             # (chunk, 3)
            sol[s_idx:e_idx] = x_chunk.astype(np.float32)

        np.clip(sol, 0.0, 1.0, out=sol)
        s_sum = sol.sum(axis=-1, keepdims=True)
        sol = sol / np.maximum(s_sum, 1e-12)

        for a, l in enumerate(active):
            x_new[l][mask] = sol[:, a]

    return x_new


def xue_decompose(kvp80_hu: np.ndarray, kvp140_hu: np.ndarray,
                  M_lac: np.ndarray, *,
                  beta: np.ndarray, delta: np.ndarray,
                  num_iter: int = 30,
                  reg_3d: bool = True,
                  rel_tol: float = 1e-5,
                  variance_ratio: float | None = None,
                  batch_voxels: int = 4_000_000,
                  verbose: bool = True) -> np.ndarray:
    """Run Xue 2017 PWSQS multi-material decomposition on a paired phantom.

    Internally uses 4-basis volume fractions (water, calcium, iodine, air)
    with sum-to-one + at-most-three triplet selection per pixel. Output is
    converted back to mass density (g/cm^3) and the air channel is dropped
    so the 3-channel output matches the GECCU-Net GT format exactly.

    Args:
        kvp80_hu, kvp140_hu : (D,H,W) float32 in HU
        M_lac               : (2,4) LAC matrix (cm^-1) for [w, Ca, I, air]
        beta, delta         : (4,) regularization params [w, Ca, I, air]
        num_iter            : max PWSQS iterations
        reg_3d              : True -> 3D 6-neighbor; False -> 2D 4-neighbor (slice-wise)
        rel_tol             : early-stop when ||x_new - x|| / ||x|| < rel_tol
        variance_ratio      : override var_low/var_high; None = auto-estimate
        batch_voxels        : voxel batch size for the 3x3 solve (RAM control)
    Returns:
        c : (3, D, H, W) float32  [water, calcium, iodine] in g/cm^3.
    """
    # HU -> linear attenuation (cm^-1). Use water LAC at each energy; that's
    # the same conversion baseline_lsq.py uses (HU defined w.r.t. water=0).
    mu_water_E1 = M_lac[0, 0]   # LAC of pure water at E1 = LAC col 0
    mu_water_E2 = M_lac[1, 0]
    mu_low  = hu_to_mu(kvp80_hu .astype(np.float64), mu_water_E1).astype(np.float32)
    mu_high = hu_to_mu(kvp140_hu.astype(np.float64), mu_water_E2).astype(np.float32)

    # Statistical weight V_p = diag(var_low, var_high). Uniform-noise approx.
    if variance_ratio is None:
        var_L, var_H = estimate_noise_variance(mu_low, mu_high)
        var_L = max(var_L, 1e-12)
        var_H = max(var_H, 1e-12)
        ratio = var_L / var_H
        if verbose:
            print(f"  [variance] central ROI: var_low={var_L:.3e}  "
                  f"var_high={var_H:.3e}  ratio L/H={ratio:.3f}", flush=True)
    else:
        ratio = float(variance_ratio)
        if verbose:
            print(f"  [variance] using user-supplied var_low/var_high = {ratio:.3f}",
                  flush=True)
    # V^-1 = diag(1/ratio, 1). Noisier energy gets smaller weight (BLUE).
    V_inv = np.diag([1.0 / max(ratio, 1e-12), 1.0]).astype(np.float64)

    # Pre-compute data-fidelity blocks (constant across iterations).
    # AtVA: (4, 4) symmetric;  AtV: (4, 2).
    A0   = M_lac.astype(np.float64)
    AtVA = 2.0 * (A0.T @ V_inv @ A0)
    AtV  = 2.0 * (A0.T @ V_inv)

    # HU-heuristic triplet assignment + direct 3x3 inversion (Mendoca-style).
    if verbose:
        print("  [init] HU-heuristic triplet assignment ...", flush=True)
    t_init = time.time()
    x, triplet_idx = init_triplet_hu_based(mu_low, mu_high, M_lac,
                                            verbose=verbose)
    if verbose:
        print(f"  [init] x mean (w,Ca,I,air) = "
              f"({x[0].mean():.4f}, {x[1].mean():.4f}, "
              f"{x[2].mean():.5f}, {x[3].mean():.4f})  "
              f"({time.time()-t_init:.1f}s)", flush=True)

    # PWSQS outer iterations: 3-unknown constrained QP per pixel (within its
    # assigned triplet, sum-to-one).
    for it in range(1, num_iter + 1):
        t0 = time.time()
        x_new = pwsqs_step(x, triplet_idx, mu_low, mu_high, AtVA, AtV,
                           beta, delta, reg_3d=reg_3d,
                           batch_voxels=batch_voxels)
        norm_x_new = float(np.linalg.norm(x_new))
        rel = float(np.linalg.norm(x_new - x) / max(norm_x_new, 1e-12))
        x = x_new
        if verbose:
            print(f"  iter {it:3d}/{num_iter}  rel_change={rel:.2e}  "
                  f"({time.time() - t0:.1f}s)", flush=True)
        if rel < rel_tol:
            if verbose:
                print(f"  [converged] rel_change < {rel_tol}", flush=True)
            break

    # Convert volume fraction -> mass density (g/cm^3) and drop the air
    # channel so the output matches the 3-channel GECCU GT format.
    c = np.empty((3, *mu_low.shape), dtype=np.float32)
    c[0] = (x[0] * RHO_WATER).astype(np.float32)
    c[1] = (x[1] * RHO_HA   ).astype(np.float32)
    c[2] = (x[2] * RHO_I    ).astype(np.float32)
    return c


# ---------------------------------------------------------------------------
# Phantom-list runner (mirrors baseline_lsq.py for direct comparability).
# ---------------------------------------------------------------------------
def evaluate_phantoms(phantoms: List[str], data_root: Path,
                      M_lac: np.ndarray, *,
                      vol_shape: Tuple[int, int, int], vol_tag: str,
                      beta: np.ndarray, delta: np.ndarray,
                      num_iter: int, reg_3d: bool,
                      variance_ratio: float | None,
                      batch_voxels: int,
                      lpips_eval_net: str | None,
                      lpips_eval_device: str,
                      line_cfgs: List[Dict] | None,
                      save_mode: str,
                      preview_slices: List[int],
                      preview_dir: Path,
                      raw_pred_dir: Path) -> Tuple[List[Dict], Dict]:
    # Metric keys we print to stdout per-phantom -- match user's request.
    PRINT_METRICS = ("rmse", "mae", "psnr", "ssim", "fsim",
                     "rmse_water", "rmse_calcium", "rmse_iodine")
    per_vol: List[Dict] = []
    for i, ph in enumerate(phantoms):
        print(f"[xue2017] {i + 1}/{len(phantoms)}  {ph}", flush=True)
        inp, gt = load_real_volume(data_root, ph, vol_shape=vol_shape,
                                   vol_tag=vol_tag, into_ram=True)
        # inp[0] = 80 kVp HU, inp[1] = 140 kVp HU
        pred = xue_decompose(
            inp[0], inp[1], M_lac,
            beta=beta, delta=delta, num_iter=num_iter, reg_3d=reg_3d,
            variance_ratio=variance_ratio,
            batch_voxels=batch_voxels,
        )
        rec = evaluate_all(pred, gt,
                           lpips_eval_net=lpips_eval_net,
                           lpips_eval_device=lpips_eval_device,
                           lineprofile_configs=line_cfgs or None)
        rec["phantom"] = ph
        per_vol.append(rec)
        # Compact print: only the user-requested metrics
        printable = {k: rec[k] for k in PRINT_METRICS if k in rec
                     and isinstance(rec[k], float) and not isinstance(rec[k], bool)}
        print("   " + "  ".join(f"{k}={v:.4f}" for k, v in printable.items()),
              flush=True)

        # Save predictions (mirrors scripts/evaluate.py behavior).
        if save_mode in ("light", "full"):
            try:
                save_slice_previews(pred, gt, ph, preview_dir,
                                    slices=preview_slices)
                print(f"   preview PNGs -> {preview_dir}/{ph}_z*.png", flush=True)
            except Exception as e:
                print(f"   [preview] WARN failed for {ph}: {e}", flush=True)
            if line_cfgs:
                try:
                    save_lineprofile_pngs(rec, line_cfgs, ph, preview_dir)
                    print(f"   line profile PNGs -> "
                          f"{preview_dir}/{ph}_lp_*.png", flush=True)
                except Exception as e:
                    print(f"   [lineprofile] WARN failed for {ph}: {e}", flush=True)
        if save_mode == "full":
            try:
                save_raw_predictions(pred, ph, raw_pred_dir, vol_tag=vol_tag)
                print(f"   .raw predictions -> "
                      f"{raw_pred_dir}/{ph}_*_pred_*.raw", flush=True)
            except Exception as e:
                print(f"   [raw] WARN failed for {ph}: {e}", flush=True)

    agg = {}
    keys = set()
    for r in per_vol:
        keys |= set(r.keys())
    for k in sorted(keys):
        if k == "phantom":
            continue
        vals = np.array([r.get(k, np.nan) for r in per_vol], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            agg[k] = {"mean": float("nan"), "std": float("nan"), "n": 0}
        else:
            agg[k] = {"mean": float(vals.mean()),
                      "std": float(vals.std(ddof=0)),
                      "n": int(vals.size)}
    return per_vol, agg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path,
                        default=Path("/Volumes/Molloilab/Yishu/BasisSimulator_ge_results"))
    parser.add_argument("--vol-shape", type=int, nargs=3, default=(800, 512, 512))
    parser.add_argument("--vol-tag", type=str, default="512x512x800")

    # Phantom selection (mutually exclusive)
    parser.add_argument("--kfold-dir", type=Path, default=None,
                        help="Path like results/kfold/exp3_lpips_alex/. "
                             "Reads test_phantoms from each fold's "
                             "split_manifest.json and runs PWSQS per fold.")
    parser.add_argument("--phantoms", nargs="+", default=None,
                        help="Direct phantom list (alternative to --kfold-dir)")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "results" / "baseline_xue2017")

    # Mass-attenuation source
    parser.add_argument("--use-xraydb", action="store_true",
                        help="Use xraydb (NIST mu_elam) instead of fallback constants")

    # PWSQS hyperparameters
    parser.add_argument("--num-iter", type=int, default=30,
                        help="Max PWSQS iterations (default 30)")
    parser.add_argument("--rel-tol", type=float, default=1e-5,
                        help="Early stop on relative change between iterations")
    parser.add_argument("--reg-2d", action="store_true",
                        help="2D 4-neighbor (slice-wise) regularizer; "
                             "default is 3D 6-neighbor")
    # Note: 4 values, not 3. Internal representation uses volume fractions
    # over (water, calcium, iodine, air) with sum-to-one. Defaults are tuned
    # for vol-fraction units (water/Ca/I peak ~ 1, 0.16, 2.4e-3; air ~ 1).
    parser.add_argument("--beta", type=float, nargs=4,
                        default=(1e-2, 1e-2, 1e-3, 1e-2),
                        metavar=("B_W", "B_Ca", "B_I", "B_AIR"),
                        help="Regularization weight for [water, Ca, iodine, air]")
    parser.add_argument("--delta", type=float, nargs=4,
                        default=(0.05, 0.02, 2e-4, 0.1),
                        metavar=("D_W", "D_Ca", "D_I", "D_AIR"),
                        help="Edge-preserve scale (vol fraction) for "
                             "[water, Ca, iodine, air]")
    parser.add_argument("--variance-ratio", type=float, default=None,
                        help="Override auto-estimated var_low/var_high ratio")
    parser.add_argument("--batch-voxels", type=int, default=4_000_000,
                        help="Voxels per batched 3x3 solve (RAM control)")

    # Eval-time options. Same evaluate_all() as training, but with LPIPS off
    # by default (Xue 2017 paper has no LPIPS) and only PNG previews saved
    # (no .raw, per user request).
    parser.add_argument("--lpips-eval-net", type=str, default="none",
                        choices=["alex", "vgg", "squeeze", "none"],
                        help="LPIPS backbone for eval (default 'none' = skip; "
                             "set to 'alex'/'vgg'/'squeeze' to compare against "
                             "a perceptually-trained GECCU model)")
    parser.add_argument("--lpips-eval-device", type=str, default="cpu",
                        help="Device for LPIPS eval forward pass (default cpu)")
    parser.add_argument("--lineprofile-config", type=str,
                        default=str(PROJECT_ROOT / "configs" / "lineprofiles.yaml"),
                        help="YAML file with line profile definitions "
                             "(matches evaluate.py default). Set to '' to disable.")
    parser.add_argument("--save-predictions", type=str, default="light",
                        choices=["none", "light", "full"],
                        help="What to save per phantom: "
                             "'none' = metrics only, "
                             "'light' = preview PNGs only (default), "
                             "'full' = preview PNGs + 3 .raw volumes per phantom")
    parser.add_argument("--preview-slices", type=int, nargs="+",
                        default=[100, 200, 300, 400, 500, 600, 700],
                        help="z indices to render as preview PNGs "
                             "(matches evaluate.py default)")
    args = parser.parse_args()

    M_lac, M_mass = build_lac_matrix(use_xraydb=args.use_xraydb)
    print(f"[xue2017] M_mass (2 energies x 4 materials, cm^2/g) =\n{M_mass}")
    print(f"[xue2017] M_lac  (2 energies x 4 materials, cm^-1) =\n{M_lac}")
    print(f"[xue2017] basis: {BASIS_NAMES}  triplets: {TRIPLET_LIBRARY}")

    beta = np.asarray(args.beta, dtype=np.float64)
    delta = np.asarray(args.delta, dtype=np.float64)
    reg_3d = not args.reg_2d
    print(f"[xue2017] beta={beta.tolist()}  delta={delta.tolist()}  "
          f"num_iter={args.num_iter}  reg_3d={reg_3d}  "
          f"rel_tol={args.rel_tol}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve LPIPS eval net (None disables) -- mirrors scripts/evaluate.py.
    lpips_eval_net = None if args.lpips_eval_net == "none" else args.lpips_eval_net

    # Load line profile configs (mirrors scripts/evaluate.py).
    line_cfgs: List[Dict] = []
    if args.lineprofile_config:
        lp_path = Path(args.lineprofile_config)
        if lp_path.exists():
            lp_yaml = load_config(lp_path)
            line_cfgs = list(lp_yaml.get("lineprofiles", []))
            print(f"[xue2017] line profiles loaded ({len(line_cfgs)}) from {lp_path}")
        else:
            print(f"[xue2017] WARN line profile config not found: {lp_path}")

    # Output sub-dirs for predictions/previews (mirrors evaluate.py layout).
    preview_dir = args.out_dir / "preview"
    raw_pred_dir = args.out_dir / "predictions"

    common_kwargs = dict(
        vol_shape=tuple(args.vol_shape), vol_tag=args.vol_tag,
        beta=beta, delta=delta, num_iter=args.num_iter, reg_3d=reg_3d,
        variance_ratio=args.variance_ratio, batch_voxels=args.batch_voxels,
        lpips_eval_net=lpips_eval_net, lpips_eval_device=args.lpips_eval_device,
        line_cfgs=line_cfgs,
        save_mode=args.save_predictions,
        preview_slices=list(args.preview_slices),
        preview_dir=preview_dir,
        raw_pred_dir=raw_pred_dir,
    )
    params_record = {
        "method": "xue2017_pwsqs_4basis_triplet",
        "basis": list(BASIS_NAMES),
        "triplet_library": [list(t) for t in TRIPLET_LIBRARY],
        "beta": beta.tolist(),
        "delta": delta.tolist(),
        "num_iter": args.num_iter,
        "rel_tol": args.rel_tol,
        "reg_3d": reg_3d,
        "use_xraydb": bool(args.use_xraydb),
        "variance_ratio": args.variance_ratio,
        "lpips_eval_net": lpips_eval_net,
        "lineprofile_config": args.lineprofile_config or None,
        "num_lineprofiles": len(line_cfgs),
        "save_predictions": args.save_predictions,
        "preview_slices": list(args.preview_slices),
        "M_mass_attn_4basis": M_mass.tolist(),
        "M_lac_4basis": M_lac.tolist(),
    }

    if args.kfold_dir is not None:
        fold_dirs = sorted(p for p in args.kfold_dir.glob("fold*") if p.is_dir())
        if not fold_dirs:
            print(f"[xue2017] no fold* dirs under {args.kfold_dir}")
            return 1
        all_fold_aggs = []
        for fd in fold_dirs:
            manifest_path = fd / "split_manifest.json"
            if not manifest_path.is_file():
                print(f"[xue2017] skip {fd.name}: no split_manifest.json")
                continue
            manifest = json.loads(manifest_path.read_text())
            test_phantoms = manifest["test_phantoms"]
            print(f"\n=== {fd.name}: {len(test_phantoms)} test phantoms ===")
            per_vol, agg = evaluate_phantoms(
                test_phantoms, args.data_root, M_lac, **common_kwargs,
            )
            fold_out = args.out_dir / fd.name
            fold_out.mkdir(exist_ok=True)
            dump_json(fold_out / "per_volume.json", {"records": per_vol})
            dump_json(fold_out / "metrics_test.json", {
                "method": "xue2017_pwsqs_4basis_triplet",
                "fold": fd.name,
                "num_volumes": len(per_vol),
                "phantoms": test_phantoms,
                "params": params_record,
                "metrics": agg,
            })
            all_fold_aggs.append(agg)

        if all_fold_aggs:
            keys = set().union(*[set(a.keys()) for a in all_fold_aggs])
            cross = {}
            for k in sorted(keys):
                means = [a[k]["mean"] for a in all_fold_aggs
                         if k in a and np.isfinite(a[k]["mean"])]
                if not means:
                    cross[k] = {"mean": float("nan"), "std": float("nan"),
                                "num_folds": 0}
                else:
                    arr = np.array(means)
                    cross[k] = {"mean": float(arr.mean()),
                                "std": float(arr.std(ddof=0)),
                                "num_folds": int(arr.size)}
            dump_json(args.out_dir / "aggregate.json", {
                "method": "xue2017_pwsqs_4basis_triplet",
                "params": params_record,
                "num_folds_completed": len(all_fold_aggs),
                "aggregate": cross,
            })
            print(f"\n[xue2017] cross-fold aggregate ({len(all_fold_aggs)} folds):")
            for k, s in cross.items():
                print(f"  {k:<20s} = {s['mean']:.6f} +/- {s['std']:.6f}")
        return 0

    if args.phantoms:
        per_vol, agg = evaluate_phantoms(
            args.phantoms, args.data_root, M_lac, **common_kwargs,
        )
        dump_json(args.out_dir / "per_volume.json", {"records": per_vol})
        dump_json(args.out_dir / "metrics.json", {
            "method": "xue2017_pwsqs_4basis_triplet",
            "num_volumes": len(per_vol),
            "phantoms": args.phantoms,
            "params": params_record,
            "metrics": agg,
        })
        return 0

    print("[xue2017] supply --kfold-dir or --phantoms")
    return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Traditional LSQ baseline for 2-energy CT material decomposition.

Solves y = M·ρ where:
    y = (mu_at_80kvp, mu_at_140kvp)         # linear attenuation, cm^-1
    M = (2 energies × 3 materials) mass-attenuation coefficients (cm^2/g)
    ρ = (water, calcium-as-HA, iodine)       # concentrations, g/cm^3

The system is underdetermined (2 eq, 3 unknowns) so we use the minimum-norm
pseudo-inverse and clip ρ ≥ 0. This is the standard "matrix inversion"
baseline reported in DECT material-decomposition literature.

Inputs (from BasisSimulator_ge_results/{80,140}kvp_iodine/*.raw) are in HU
at the effective keV; we convert to linear attenuation first via:

    mu  =  mu_water * (HU/1000 + 1)

Outputs are written to results/baseline_lsq/, and metrics are computed on
the same test phantoms as a given k-fold experiment for direct comparison.

Usage:
    # Evaluate on a specific k-fold experiment's test sets (one per fold):
    python scripts/baseline_lsq.py \
        --kfold-dir results/kfold/exp3_lpips_alex \
        --data-root /Volumes/Molloilab/Yishu/BasisSimulator_ge_results

    # Or a single phantom list:
    python scripts/baseline_lsq.py \
        --phantoms female_pt106 female_pt117 ... \
        --data-root /Volumes/Molloilab/Yishu/BasisSimulator_ge_results
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_real_volume  # noqa: E402
from src.metrics import evaluate_all       # noqa: E402
from src.physics_utils import hu_to_mu     # noqa: E402
from src.utils import dump_json            # noqa: E402


# ---------------------------------------------------------------------------
# Visualization (paper-style previews + line profiles)
# Self-contained copies of the helpers in scripts/evaluate.py so this script
# stays independent of evaluate.py's import surface (and doesn't risk breaking
# the running MCCV's auto-eval).
# ---------------------------------------------------------------------------


# Visualisation helpers live in src.viz — call them with the LSQ method label
# and pred-only mask target (LSQ predicts ρ_water≈1 in air; masking pred only
# matches GT visual without altering GT pixel values).
from src.viz import (   # noqa: E402
    save_lineprofile_pngs as _viz_save_lineprofile_pngs,
    save_slice_previews   as _viz_save_slice_previews,
)


def _save_lineprofile_pngs_lsq(per_phantom_metrics, line_cfgs,
                                phantom, out_dir, method_label="LSQ-volconv"):
    _viz_save_lineprofile_pngs(per_phantom_metrics, line_cfgs, phantom, out_dir,
                               method_label=method_label,
                               pred_color="tab:orange")


def _save_slice_previews_lsq(pred, gt, phantom, out_dir, slices,
                              method_label="LSQ-volconv",
                              mask_air_in_pred: bool = True,
                              body_mask_eps: float = 1e-2):
    _viz_save_slice_previews(pred, gt, phantom, out_dir, slices,
                             method_label=method_label,
                             mask_target=("pred" if mask_air_in_pred else "none"),
                             body_mask_eps=body_mask_eps)


# ---------------------------------------------------------------------------
# Multiprocessing worker setup (kept module-level so Pool can pickle it)
# ---------------------------------------------------------------------------
def _worker_init(threads_per_worker: int):
    """Each worker caps its numpy/BLAS thread count to prevent oversubscription.

    Set BEFORE the worker imports numpy. Using mp.get_context('spawn') ensures
    each worker is a fresh interpreter, so these env vars take effect.
    """
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads_per_worker)


def _process_one_phantom(args_tuple):
    """Worker function — process 1 phantom end-to-end, return metrics dict.

    args_tuple = (phantom, data_root, M, vol_shape, vol_tag, use_volconv,
                  compute_fsim, n_jobs, body_mask_mode,
                  line_cfgs, preview_dir, preview_slices)
    body_mask_mode is "auto" or "none".
    line_cfgs may be None (skip line profiles) or a list of cfg dicts.
    preview_dir may be None (skip slice PNGs) or a Path.
    Returns dict including 'phantom' key and per-metric scalars (or 'error').
    """
    (phantom, data_root, M, vol_shape, vol_tag, use_volconv,
     compute_fsim, n_jobs, body_mask_mode,
     line_cfgs, preview_dir, preview_slices) = args_tuple
    try:
        inp, gt = load_real_volume(data_root, phantom, vol_shape=vol_shape,
                                   vol_tag=vol_tag, into_ram=True)
        pred = lsq_decompose(inp[0], inp[1], M, use_volconv=use_volconv)
        body_mask = body_mask_mode if body_mask_mode == "auto" else None
        rec = evaluate_all(pred, gt, lpips_eval_net=None,
                           compute_fsim=compute_fsim, n_jobs=n_jobs,
                           body_mask=body_mask,
                           lineprofile_configs=line_cfgs)
        rec["phantom"] = phantom
        # Write preview PNGs + line profile PNGs alongside the metrics
        if preview_dir is not None and preview_slices:
            try:
                _save_slice_previews_lsq(pred, gt, phantom, preview_dir,
                                         slices=preview_slices)
            except Exception as e:
                print(f"   [preview] WARN slice previews failed: {e}",
                      flush=True)
        if preview_dir is not None and line_cfgs:
            try:
                _save_lineprofile_pngs_lsq(rec, line_cfgs, phantom, preview_dir)
            except Exception as e:
                print(f"   [preview] WARN line profile pngs failed: {e}",
                      flush=True)
        return rec
    except Exception as e:
        return {"phantom": phantom, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Mass-attenuation coefficients μ/ρ (cm²/g) at effective keVs
# E1 = 49.2 keV (80 kVp eff, Al filter)
# E2 = 94.1 keV (140 kVp eff, Al + 0.6mm Sn filter)
#
# Values for E1 are exactly those used in material_decomp_gt.py docstring.
# Values for E2 are computed via NIST mass-attn tables (linear interpolation
# from Hubbell-Seltzer); they can be re-derived with xraydb if installed.
# ---------------------------------------------------------------------------
# All physics constants imported from src.constants (single source of truth).
# Volume-conservation constraint (Liu 2009 / Mendonca 2014):
#   ρ_w/ρ_w⁰ + ρ_HA/ρ_HA⁰ + ρ_I/ρ_I⁰ = 1
# augments the 2-energy system into a 3×3 invertible one.
from src.constants import (   # noqa: E402
    E1_KEV, E2_KEV,
    MU_WATER_E1, MU_HA_E1, MU_I_E1,
    MU_WATER_E2_FALLBACK, MU_HA_E2_FALLBACK, MU_I_E2_FALLBACK,
    RHO_PURE_WATER, RHO_PURE_HA, RHO_PURE_I,
)


def build_mu_matrix(use_xraydb: bool = False) -> np.ndarray:
    """Return M of shape (2, 3): rows = [E1, E2], cols = [water, HA, iodine]."""
    if use_xraydb:
        import importlib.util
        if importlib.util.find_spec("xraydb") is None:
            print("[baseline_lsq] xraydb not installed; using fallback constants",
                  file=sys.stderr)
            use_xraydb = False
    if use_xraydb:
        from src.constants import WATER_COMP, HA_COMP, I_COMP
        from src.physics_utils import mu_over_rho

        mu_w_E1 = mu_over_rho(WATER_COMP, E1_KEV)
        mu_w_E2 = mu_over_rho(WATER_COMP, E2_KEV)
        mu_ha_E1 = mu_over_rho(HA_COMP, E1_KEV)
        mu_ha_E2 = mu_over_rho(HA_COMP, E2_KEV)
        mu_i_E1 = mu_over_rho(I_COMP, E1_KEV)
        mu_i_E2 = mu_over_rho(I_COMP, E2_KEV)
    else:
        mu_w_E1, mu_w_E2 = MU_WATER_E1, MU_WATER_E2_FALLBACK
        mu_ha_E1, mu_ha_E2 = MU_HA_E1, MU_HA_E2_FALLBACK
        mu_i_E1, mu_i_E2 = MU_I_E1, MU_I_E2_FALLBACK
    M = np.array([
        [mu_w_E1,  mu_ha_E1, mu_i_E1],
        [mu_w_E2,  mu_ha_E2, mu_i_E2],
    ], dtype=np.float64)
    return M


def lsq_decompose(kvp80_hu: np.ndarray, kvp140_hu: np.ndarray,
                  M: np.ndarray, use_volconv: bool = False) -> np.ndarray:
    """Solve y = M ρ for material densities. Two modes:

    use_volconv=False (default, "naive DECT"):
        2×3 underdetermined system. Min-norm pseudo-inverse
        ρ = M^T (M M^T)^{-1} y  →  iodine collapses to ~0 (small values,
        clipped by ρ ≥ 0). RMSE on iodine looks artificially small.

    use_volconv=True ("standard DECT 3-material", Liu 2009, Mendonca 2014):
        Adds constraint ρ_w/ρ_w⁰ + ρ_HA/ρ_HA⁰ + ρ_I/ρ_I⁰ = 1 (volume
        fractions sum to 1). System becomes 3×3, directly invertible.
        Iodine is recoverable. Standard literature baseline.

    Args:
        kvp80_hu, kvp140_hu : (D, H, W) arrays in HU
        M                   : (2, 3) mass-attenuation matrix
        use_volconv         : whether to add volume-conservation row
    Returns:
        rho : (3, D, H, W) float32  [water, calcium, iodine] in g/cm^3
    """
    mu_w_E1 = M[0, 0]
    mu_w_E2 = M[1, 0]
    mu80 = hu_to_mu(kvp80_hu.astype(np.float64), mu_w_E1)
    mu140 = hu_to_mu(kvp140_hu.astype(np.float64), mu_w_E2)

    if use_volconv:
        vol_row = np.array(
            [1.0 / RHO_PURE_WATER, 1.0 / RHO_PURE_HA, 1.0 / RHO_PURE_I])
        M_aug = np.vstack([M, vol_row])               # (3, 3)
        ones = np.ones_like(mu80)
        y = np.stack([mu80, mu140, ones], axis=0)     # (3, D, H, W)
        flat = y.reshape(3, -1)
        Minv = np.linalg.inv(M_aug)                   # (3, 3)
    else:
        y = np.stack([mu80, mu140], axis=0)           # (2, D, H, W)
        flat = y.reshape(2, -1)
        Minv = M.T @ np.linalg.inv(M @ M.T)           # (3, 2) min-norm

    rho_flat = Minv @ flat                            # (3, N)
    rho_flat = np.clip(rho_flat, 0.0, None)
    rho = rho_flat.reshape(3, *y.shape[1:]).astype(np.float32)
    return rho


def evaluate_phantoms(phantoms: List[str], data_root: Path, M: np.ndarray,
                      vol_shape: Tuple[int, int, int],
                      vol_tag: str,
                      num_workers: int = 1,
                      threads_per_worker: int = 4,
                      use_volconv: bool = False,
                      compute_fsim: bool = True,
                      body_mask_mode: str = "auto",
                      line_cfgs=None,
                      preview_dir=None,
                      preview_slices=None,
                      ) -> Tuple[List[Dict], Dict]:
    """Run LSQ on a list of phantoms; serial (num_workers=1) or parallel.

    body_mask_mode: "auto" (derive body from GT, exclude air) or "none"
    (compute metrics on the whole volume — useful only to inspect the LSQ
    air-collapse failure mode).

    line_cfgs / preview_dir / preview_slices: optional visualization output.
    If preview_dir is given, writes z-slice PNGs (per preview_slices list) +
    one PNG per line_cfg into that directory. Mirrors the GECCU eval format.

    Returns (per_vol records, aggregate mean/std dict).
    """
    # In serial mode, pass threads_per_worker as n_jobs so SSIM/FSIM use
    # ThreadPoolExecutor inside the single phantom process. In parallel
    # (multi-phantom) mode, set n_jobs=1 per phantom so threads don't fight
    # across workers (each worker is already in its own process).
    n_jobs_per_phantom = threads_per_worker if num_workers <= 1 else 1
    args_list = [(ph, data_root, M, vol_shape, vol_tag, use_volconv,
                  compute_fsim, n_jobs_per_phantom, body_mask_mode,
                  line_cfgs, preview_dir, preview_slices)
                 for ph in phantoms]
    n = len(args_list)
    per_vol: List[Dict] = []

    # Try to apply BLAS thread cap at runtime via threadpoolctl. Setting
    # env vars (OMP_NUM_THREADS etc.) here would be too late — numpy reads
    # them only at import time. threadpoolctl reconfigures the already-loaded
    # OpenBLAS/MKL/OpenMP libs dynamically, so it works in the serial path.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads_per_worker)
        print(f"[baseline_lsq] BLAS threads set to {threads_per_worker} "
              f"via threadpoolctl", flush=True)
    except ImportError:
        print("[baseline_lsq] WARNING: threadpoolctl not installed — "
              "BLAS threads will use OMP_NUM_THREADS env (set in shell "
              "BEFORE python launch for serial mode to use multi-thread).",
              flush=True)

    if num_workers <= 1:
        # ---- serial path (original behavior) ----
        for i, args in enumerate(args_list):
            ph = args[0]
            print(f"[baseline_lsq] {i+1}/{n}  {ph}", flush=True)
            rec = _process_one_phantom(args)
            per_vol.append(rec)
            if "error" in rec:
                print(f"   ERROR: {rec['error']}", flush=True)
            else:
                print("   " + "  ".join(
                    f"{k}={v:.4f}" for k, v in rec.items()
                    if isinstance(v, float) and not isinstance(v, bool)
                )[:200], flush=True)
    else:
        # ---- parallel path (multiprocessing.Pool with spawn ctx) ----
        ctx = mp.get_context("spawn")
        print(f"[baseline_lsq] launching {num_workers} workers, "
              f"{threads_per_worker} threads each = "
              f"{num_workers * threads_per_worker} total CPU threads", flush=True)
        with ctx.Pool(num_workers, initializer=_worker_init,
                      initargs=(threads_per_worker,)) as pool:
            for i, rec in enumerate(pool.imap_unordered(_process_one_phantom, args_list)):
                per_vol.append(rec)
                ph = rec.get("phantom", "?")
                if "error" in rec:
                    print(f"[baseline_lsq] {i+1}/{n}  {ph}: ERROR {rec['error']}",
                          flush=True)
                else:
                    rmse = rec.get("rmse", float("nan"))
                    ssim = rec.get("ssim", float("nan"))
                    print(f"[baseline_lsq] {i+1}/{n}  {ph}  "
                          f"rmse={rmse:.5f}  ssim={ssim:.4f}", flush=True)

    # ---- aggregate (mean ± std across phantoms; skip non-scalar keys) ----
    agg = {}
    keys = set()
    for r in per_vol:
        keys |= set(r.keys())
    for k in sorted(keys):
        if k in ("phantom", "error"):
            continue
        # filter to numeric scalars only (skip line profiles which are lists)
        vals = []
        for r in per_vol:
            v = r.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(v)
        arr = np.array(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue   # skip metrics with no numeric values (e.g., line profiles)
        agg[k] = {"mean": float(arr.mean()),
                  "std": float(arr.std(ddof=0)),
                  "n": int(arr.size)}
    return per_vol, agg


def _print_aggregate(agg: dict, label: str = "") -> None:
    """Pretty-print aggregate mean ± std for the standard metric keys."""
    KEY_ORDER = [
        "rmse", "rmse_water", "rmse_calcium", "rmse_iodine",
        "mae",  "mae_water",  "mae_calcium",  "mae_iodine",
        "psnr", "psnr_water", "psnr_calcium", "psnr_iodine",
        "ssim", "ssim_water", "ssim_calcium", "ssim_iodine",
        "fsim", "fsim_water", "fsim_calcium", "fsim_iodine",
        "dice_water", "dice_calcium", "dice_iodine",
        "edge_l1", "tv_pred", "tv_gt",
    ]
    print()
    print("=" * 70)
    print(f"  AGGREGATE  {label}".rstrip())
    print("=" * 70)
    def _fmt(s):
        n = s.get("n", s.get("num_folds", "?"))
        return f"{s['mean']:.5f} ± {s['std']:.5f}  (n={n})"

    for k in KEY_ORDER:
        if k in agg:
            print(f"  {k:<14s} = {_fmt(agg[k])}")
    extra = sorted(k for k in agg if k not in KEY_ORDER)
    if extra:
        print("  --- other metrics ---")
        for k in extra:
            print(f"  {k:<14s} = {_fmt(agg[k])}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path,
                        default=Path("/Volumes/Molloilab/Yishu/BasisSimulator_ge_results"))
    parser.add_argument("--vol-shape", type=int, nargs=3, default=(800, 512, 512))
    parser.add_argument("--vol-tag", type=str, default="512x512x800")
    parser.add_argument("--kfold-dir", type=Path, default=None,
                        help="Path like results/kfold/exp3_lpips_alex/. "
                             "Reads test_phantoms from each fold's "
                             "split_manifest.json and runs LSQ per fold.")
    parser.add_argument("--phantoms", nargs="+", default=None,
                        help="Direct phantom list (alternative to --kfold-dir)")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "results" / "baseline_lsq")
    parser.add_argument("--use-xraydb", action="store_true",
                        help="Compute mu via xraydb instead of fallback constants")
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Parallel phantom workers via spawn-based "
                             "multiprocessing. Default 1 = serial. Each "
                             "worker is a separate Python interpreter, so "
                             "no GIL contention on numpy/skimage CPU work.")
    parser.add_argument("--threads-per-worker", type=int, default=4,
                        help="OMP/MKL/BLAS thread cap PER worker. Total CPU "
                             "thread budget = num_workers × threads_per_worker. "
                             "Default 4. Only used when --num-workers > 1.")
    parser.add_argument("--volume-conservation", action="store_true",
                        help="Add volume-conservation row to make 2-energy "
                             "3-material LSQ fully determined (Liu 2009 / "
                             "Mendonca 2014 standard DECT baseline). Without "
                             "this flag, uses min-norm pinv which collapses "
                             "iodine to ~0 (sparse-signal failure mode).")
    parser.add_argument("--skip-fsim", action="store_true",
                        help="Skip FSIM (slowest metric, single-threaded "
                             "Python loop over 4800+ slices ~6-8 min/phantom). "
                             "Keep RMSE/SSIM/PSNR/MAE/dice/edge/TV.")
    parser.add_argument("--body-mask", choices=["auto", "none"], default="auto",
                        help="'auto' (default): derive body mask from GT "
                             "(voxels where any material has >1e-6 density). "
                             "RMSE/MAE/PSNR/dice are computed only inside the "
                             "mask, excluding air voxels — standard DECT paper "
                             "convention. 'none': compute on the full volume "
                             "(LSQ-volconv will look much worse because it "
                             "hallucinates ρ_water≈1 in air voxels).")
    parser.add_argument("--lineprofile-config", type=str,
                        default="configs/lineprofiles.yaml",
                        help="YAML with `lineprofiles:` list. Each entry "
                             "extracts a 1D pred-vs-GT line + saves a PNG. "
                             "Pass '' to disable.")
    parser.add_argument("--preview-slices", type=int, nargs="+",
                        default=[100, 200, 300, 400, 500, 600, 700],
                        help="z indices to render as preview PNGs "
                             "(clean + witherr versions per slice). Pass an "
                             "empty list to disable: --preview-slices ''.")
    args = parser.parse_args()

    # Load line profile configs if requested
    line_cfgs = None
    if args.lineprofile_config:
        lp_path = Path(args.lineprofile_config)
        if lp_path.is_file():
            import yaml
            lp_yaml = yaml.safe_load(lp_path.read_text())
            line_cfgs = list(lp_yaml.get("lineprofiles", []))
            print(f"[baseline_lsq] loaded {len(line_cfgs)} line profile(s) "
                  f"from {lp_path}")
        else:
            print(f"[baseline_lsq] WARN lineprofile config not found: {lp_path}")

    M = build_mu_matrix(use_xraydb=args.use_xraydb)
    mode = ("3×3 with volume conservation"
            if args.volume_conservation
            else "2×3 min-norm pinv (naive)")
    print(f"[baseline_lsq] M (2 energies × 3 materials) =\n{M}")
    print(f"[baseline_lsq] LSQ mode: {mode}")
    print(f"[baseline_lsq] body mask: {args.body_mask}  "
          f"({'RMSE/MAE/PSNR/dice computed inside body only'  if args.body_mask == 'auto' else 'metrics on full volume incl. air'})")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.kfold_dir is not None:
        # Per-fold LSQ to mirror the GECCU-net fold structure
        fold_dirs = sorted(p for p in args.kfold_dir.glob("fold*")
                           if p.is_dir())
        if not fold_dirs:
            print(f"[baseline_lsq] no fold* dirs under {args.kfold_dir}")
            return 1
        all_fold_aggs = []
        for fd in fold_dirs:
            manifest_path = fd / "split_manifest.json"
            if not manifest_path.is_file():
                print(f"[baseline_lsq] skip {fd.name}: no split_manifest.json")
                continue
            manifest = json.loads(manifest_path.read_text())
            test_phantoms = manifest["test_phantoms"]
            print(f"\n=== {fd.name}: {len(test_phantoms)} test phantoms ===")
            fold_out = args.out_dir / fd.name
            fold_preview = fold_out / "preview" if args.preview_slices else None
            per_vol, agg = evaluate_phantoms(
                test_phantoms, args.data_root, M,
                vol_shape=tuple(args.vol_shape), vol_tag=args.vol_tag,
                num_workers=args.num_workers,
                threads_per_worker=args.threads_per_worker,
                use_volconv=args.volume_conservation,
                compute_fsim=not args.skip_fsim,
                body_mask_mode=args.body_mask,
                line_cfgs=line_cfgs,
                preview_dir=fold_preview,
                preview_slices=args.preview_slices,
            )
            fold_out.mkdir(exist_ok=True)
            method_tag = ("lsq_volconv" if args.volume_conservation
                          else "lsq_pinv_minnorm")
            dump_json(fold_out / "per_volume.json", {"records": per_vol})
            dump_json(fold_out / "metrics_test.json", {
                "method": method_tag,
                "lsq_mode": mode,
                "fold": fd.name,
                "num_volumes": len(per_vol),
                "phantoms": test_phantoms,
                "metrics": agg,
            })
            all_fold_aggs.append(agg)

        # Cross-fold aggregate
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
                "method": method_tag,
                "lsq_mode": mode,
                "num_folds_completed": len(all_fold_aggs),
                "aggregate": cross,
            })
            _print_aggregate(cross,
                             label=f"(cross-fold over {len(all_fold_aggs)} folds)")
        return 0

    if args.phantoms:
        preview_dir = args.out_dir / "preview" if args.preview_slices else None
        per_vol, agg = evaluate_phantoms(
            args.phantoms, args.data_root, M,
            vol_shape=tuple(args.vol_shape), vol_tag=args.vol_tag,
            num_workers=args.num_workers,
            threads_per_worker=args.threads_per_worker,
            use_volconv=args.volume_conservation,
            compute_fsim=not args.skip_fsim,
            body_mask_mode=args.body_mask,
            line_cfgs=line_cfgs,
            preview_dir=preview_dir,
            preview_slices=args.preview_slices,
        )
        # Count successes / failures for sanity
        n_ok = sum(1 for r in per_vol if "error" not in r)
        n_err = len(per_vol) - n_ok
        method_tag = ("lsq_volconv" if args.volume_conservation
                      else "lsq_pinv_minnorm")
        dump_json(args.out_dir / "per_volume.json", {"records": per_vol})
        dump_json(args.out_dir / "metrics.json", {
            "method": method_tag,
            "lsq_mode": mode,
            "num_volumes": len(per_vol),
            "num_ok": n_ok,
            "num_failed": n_err,
            "phantoms": args.phantoms,
            "metrics": agg,
        })
        # Also save aggregate.json (matches kfold-dir output convention so
        # downstream tools / paper figures can read it the same way).
        dump_json(args.out_dir / "aggregate.json", {
            "method": method_tag,
            "lsq_mode": mode,
            "num_phantoms": len(per_vol),
            "num_ok": n_ok,
            "num_failed": n_err,
            "phantoms": [r.get("phantom") for r in per_vol],
            "aggregate": agg,
        })
        _print_aggregate(agg, label=f"({n_ok}/{len(per_vol)} phantoms OK)")
        if n_err > 0:
            print(f"⚠️  {n_err} phantom(s) failed:")
            for r in per_vol:
                if "error" in r:
                    print(f"   {r['phantom']}: {r['error']}")
        print("✅ outputs:")
        print(f"   {args.out_dir}/per_volume.json")
        print(f"   {args.out_dir}/metrics.json")
        print(f"   {args.out_dir}/aggregate.json")
        return 0

    print("[baseline_lsq] supply --kfold-dir or --phantoms")
    return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Evaluate a trained 3D GECCU-net on the validation set.

Usage:
    python scripts/evaluate.py --exp-dir results/exp1_vgg19_baseline

Steps:
    1. Load config_used.yaml from <exp-dir>
    2. Load best_model.pth
    3. Build val dataset (same config as training)
    4. Run sliding-window inference on each val volume
    5. Compute metrics (RMSE/MAE/PSNR/SSIM/LPIPS/edge_l1/TV)
    6. Save to <exp-dir>/metrics.json and per-volume metrics.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (  # noqa: E402
    sliding_window_inference,
    load_volumes_from_globs,
    create_synthetic_volumes,
    load_real_volume,
)
from src.metrics import evaluate_all  # noqa: E402
from src.models import GECCUNet3D, build_model_from_config  # noqa: E402
from src.utils import (               # noqa: E402
    append_jsonl, dump_json, get_device, load_checkpoint, load_config,
)


def build_model(cfg: dict) -> GECCUNet3D:
    """Thin wrapper for backward compat — see src.models.build_model_from_config."""
    return build_model_from_config(cfg, training=False)


def load_eval_volumes(data_cfg: dict, which: str = "test"):
    """Yield (phantom_id, input, gt) for each evaluation volume.

    `which` selects the phantom list when in real-phantom mode:
      - "test": data_cfg.real.test_phantoms
      - "val":  data_cfg.real.val_phantoms

    Backwards-compatible: falls through to .npy globs (val) and synthetic
    if real-phantom mode is not enabled.
    """
    real_cfg = data_cfg.get("real", {})
    if real_cfg.get("enabled", False):
        key = f"{which}_phantoms"
        if key not in real_cfg:
            raise KeyError(f"data.real.{key} not in config")
        phantoms = list(real_cfg[key])
        data_root = real_cfg["data_root"]
        vol_shape = tuple(real_cfg.get("vol_shape", (800, 512, 512)))
        vol_tag = real_cfg.get("vol_tag", "512x512x800")
        use_volume_fraction = bool(real_cfg.get("use_volume_fraction", False))
        pure_density = tuple(real_cfg.get(
            "pure_density", (RHO_PURE_WATER, RHO_PURE_HA, RHO_PURE_I)))
        if use_volume_fraction:
            print(f"[eval] use_volume_fraction=True; "
                  f"GT will be loaded as volume fraction "
                  f"(pure_density={pure_density})")
        print(f"[eval] real-phantom {which} set: {len(phantoms)} phantoms")
        for ph in phantoms:
            inp, tgt = load_real_volume(data_root, ph, vol_shape=vol_shape,
                                        vol_tag=vol_tag, into_ram=True,
                                        use_volume_fraction=use_volume_fraction,
                                        pure_density=pure_density)
            yield ph, inp, tgt
        return

    has_glob = all(k in data_cfg for k in ("val_input_glob", "val_target_glob"))
    if has_glob:
        ins, gts = load_volumes_from_globs(data_cfg["val_input_glob"],
                                           data_cfg["val_target_glob"])
        for i, (a, b) in enumerate(zip(ins, gts)):
            yield f"vol{i:03d}", a, b
        return

    syn = data_cfg.get("synthetic", {})
    if not syn.get("enabled", False):
        raise RuntimeError("No real/glob/synthetic eval data configured.")
    n_val = syn.get("num_val_volumes", 1)
    vol_size = tuple(syn.get("vol_size", (3, 32, 64, 64)))
    num_materials = data_cfg.get("num_materials", 3)
    print("[eval] using SYNTHETIC eval data")
    ins, gts = create_synthetic_volumes(
        n_val, vol_size=vol_size, num_materials=num_materials, seed=1
    )
    for i, (a, b) in enumerate(zip(ins, gts)):
        yield f"syn{i:03d}", a, b


def aggregate(per_volume: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Return {metric: {mean, std, n}} over volumes, ignoring NaN.

    Skips non-scalar fields (e.g., line profile 1D arrays under `lp_*` keys);
    those stay in the per-volume jsonl for downstream paper-figure scripts.
    """
    agg: Dict[str, Dict[str, float]] = {}
    if not per_volume:
        return agg
    keys = set()
    for rec in per_volume:
        keys |= set(rec.keys())
    for k in sorted(keys):
        # Only aggregate numeric (int/float) fields; skip lists, dicts, strings.
        scalar_vals: List[float] = []
        for rec in per_volume:
            v = rec.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                scalar_vals.append(float(v))
        if not scalar_vals:
            continue
        vals = np.array(scalar_vals, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            agg[k] = {"mean": float("nan"), "std": float("nan"), "n": 0}
        else:
            agg[k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "n": int(vals.size),
            }
    return agg


# ---------------------------------------------------------------------------
# Material constants — aligned with UNet-baseline so dual-unit / HU metrics
# are directly comparable across the two models.
# ---------------------------------------------------------------------------
# Channel order, display windows, pure-material densities, effective energies
# and element compositions are imported from src.constants (single source of
# truth). Channel order is (water=0, calcium=1, iodine=2).
from src.constants import (  # noqa: E402
    PER_MATERIAL_VMAX as _MATERIAL_VMAX,
    RHO_PURE_WATER, RHO_PURE_HA, RHO_PURE_I,
    E1_KEV, E2_KEV,
    WATER_COMP, HA_COMP, I_COMP,
)

MATERIAL_RHO_G_PER_CM3 = {
    "water":   RHO_PURE_WATER,
    "calcium": RHO_PURE_HA,
    "iodine":  RHO_PURE_I,
}

# HU forward-model: GE simulator effective energies + element compositions.
_HU_E_KEV = {"HU80": E1_KEV, "HU140": E2_KEV}    # 80kVp eff, 140kVp eff
_HU_MATERIAL_COMP = {
    "water":   WATER_COMP,
    "calcium": HA_COMP,
    "iodine":  I_COMP,
}

# (μ/ρ)[material][HU_tag] — populated lazily on first call so import doesn't
# crash if xraydb is missing (eval still runs, HU metrics just get skipped).
_MU_RHO_CACHE: Dict[str, Dict[str, float]] = {}


def _ensure_mu_rho_cache() -> bool:
    """Compute mass attenuation coefficients via xraydb on first use.
    Returns True on success, False if xraydb not importable."""
    if _MU_RHO_CACHE:
        return True
    try:
        import xraydb  # type: ignore
    except ImportError:
        return False
    for tag, E_keV in _HU_E_KEV.items():
        E_eV = E_keV * 1000.0
        per_mat = {}
        for mat, comp in _HU_MATERIAL_COMP.items():
            mu_rho = sum(wt * xraydb.mu_elam(elem, E_eV, kind="total")
                         for elem, wt in comp.items())
            per_mat[mat] = float(mu_rho)
        _MU_RHO_CACHE[tag] = per_mat
    return True


def _to_virtual_mono_HU(vol: np.ndarray, mu_rho_per_mat: dict) -> np.ndarray:
    """Convert (3, D, H, W) material decomposition [g/cm^3] to a virtual
    monoenergetic HU image (D, H, W) at one chosen energy.

    HU = 1000 * (μ_total - μ_water_pure) / μ_water_pure
    where μ_total = Σ ρ_X * (μ/ρ)_X and μ_water_pure = 1.0 * (μ/ρ)_water.
    """
    materials = ["water", "calcium", "iodine"]
    mu_water_pure = 1.000 * mu_rho_per_mat["water"]   # ρ_water = 1 g/cm^3
    mu_total = sum(vol[i].astype(np.float32) * mu_rho_per_mat[m]
                   for i, m in enumerate(materials))
    return (1000.0 * (mu_total - mu_water_pure) / mu_water_pure).astype(np.float32)


def add_HU_metrics(rec: dict, pred: np.ndarray, gt: np.ndarray) -> dict:
    """Augment metrics dict with HU-equivalent RMSE/MAE at 80 kVp & 140 kVp
    effective energies. Identical to UNet-baseline/scripts/evaluate.py.

    Per-material HU metric:
        rmse_<mat>_HU<E> = rmse_<mat> [g/cm^3] * 1000 * (μ/ρ)_<mat>(E) / (μ/ρ)_water(E)

    Overall HU metric:
        Build virtual mono pred & GT images at E, then RMSE/MAE on them.

    Adds keys when xraydb importable:
        rmse_water_HU80, rmse_calcium_HU80, rmse_iodine_HU80, rmse_HU80, mae_HU80
        rmse_water_HU140, rmse_calcium_HU140, rmse_iodine_HU140, rmse_HU140, mae_HU140
    """
    if not _ensure_mu_rho_cache():
        print("[eval] WARN: xraydb not installed — skipping HU-unit metrics. "
              "Install with `pip install xraydb` (no retrain needed).")
        return rec

    materials = ["water", "calcium", "iodine"]
    for tag, mu_rho in _MU_RHO_CACHE.items():
        mu_w = mu_rho["water"]
        # Per-material: linear scaling
        for m in materials:
            factor = 1000.0 * mu_rho[m] / mu_w  # HU per (g/cm^3) of pure mat
            for metric in ("rmse", "mae"):
                k = f"{metric}_{m}"
                if k in rec:
                    rec[f"{k}_{tag}"] = float(rec[k] * factor)

        # Overall: virtual mono image then RMSE/MAE
        hu_pred = _to_virtual_mono_HU(pred, mu_rho)
        hu_gt = _to_virtual_mono_HU(gt, mu_rho)
        diff = hu_pred - hu_gt
        rec[f"rmse_{tag}"] = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))
        rec[f"mae_{tag}"] = float(np.mean(np.abs(diff.astype(np.float64))))
    return rec


def add_volume_fraction_metrics(rec: dict, pred: np.ndarray,
                                gt: np.ndarray) -> dict:
    """Augment a mass-density evaluate_all() result dict with volume-fraction
    versions of its linearly-scaling metrics (RMSE / MAE / edge_l1 / TV).
    Identical to UNet-baseline/scripts/evaluate.py.

    Scale-invariant metrics (PSNR, SSIM, FSIM, Dice, LPIPS) are unchanged
    by dividing each channel by a constant — no _vf aliases needed.

    pred / gt: (3, D, H, W) float arrays in g/cm^3, channel order
    (water, calcium, iodine).
    """
    from src.metrics import compute_edge_l1, compute_tv_3d  # local import

    materials = ["water", "calcium", "iodine"]
    rhos = np.array([MATERIAL_RHO_G_PER_CM3[m] for m in materials],
                    dtype=np.float32)

    # Per-material RMSE/MAE: just scale (1/rho is the conversion factor).
    for metric in ("rmse", "mae"):
        for m, rho in zip(materials, rhos):
            k = f"{metric}_{m}"
            if k in rec:
                rec[f"{k}_vf"] = float(rec[k] / rho)

    # Overall RMSE_vf — derive from per-material RMSEs (equal voxel counts):
    #     rmse_overall_vf = sqrt(mean((rmse_per_mat / rho)^2))
    if all(f"rmse_{m}" in rec for m in materials):
        rmse_sq_vf_mean = sum(
            (rec[f"rmse_{m}"] / rho) ** 2 for m, rho in zip(materials, rhos)
        ) / len(materials)
        rec["rmse_vf"] = float(rmse_sq_vf_mean ** 0.5)
    # Overall MAE_vf — linear, just average per-material MAE_vf.
    if all(f"mae_{m}" in rec for m in materials):
        rec["mae_vf"] = float(
            sum(rec[f"mae_{m}"] / rho for m, rho in zip(materials, rhos))
            / len(materials)
        )

    # Overall edge_l1 and TV: re-compute on VF-scaled arrays.
    rho_bcast = rhos[:, None, None, None]
    pred_vf = (pred / rho_bcast).astype(np.float32)
    gt_vf = (gt / rho_bcast).astype(np.float32)
    rec["edge_l1_vf"] = compute_edge_l1(pred_vf, gt_vf)
    rec["tv_pred_vf"] = compute_tv_3d(pred_vf)
    rec["tv_gt_vf"] = compute_tv_3d(gt_vf)
    return rec


# Thin re-export wrappers — full implementation lives in src.viz so all three
# scripts (evaluate, baseline_lsq, baseline_xue2017) share one source of truth.
from src.viz import (   # noqa: E402
    save_lineprofile_pngs,
    save_raw_predictions,
    save_slice_previews as _viz_save_slice_previews,
)


def save_slice_previews(pred: np.ndarray, gt: np.ndarray, inp,
                        phantom: str, out_dir: Path,
                        slices: Sequence[int],
                        body_mask_eps: float = 1e-2) -> None:
    """Backward-compat wrapper: accepts the legacy `inp` arg (unused) and
    delegates to src.viz.save_slice_previews with the GECCU-net method label
    and 'both' mask target.

    Voxels outside the body (GT material sum < body_mask_eps) are zeroed
    BEFORE imshow so air-region prediction noise doesn't dominate the image.
    The mask only affects the saved PNG; pred / gt arrays and metrics computed
    elsewhere are unchanged.

    pred / gt: (3, D, H, W) in MASS DENSITY (g/cm^3), channel order
    (water, calcium, iodine). inp: legacy positional arg (not displayed,
    accepted for backward compat).
    """
    del inp  # unused; kept in signature for backward compat with quick_preview
    _viz_save_slice_previews(pred, gt, phantom, out_dir, slices,
                             method_label="GECCU-net",
                             mask_target="both",
                             body_mask_eps=body_mask_eps)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", required=True, type=Path,
                        help="Path to results/<exp_name>/")
    parser.add_argument("--checkpoint", type=str, default="best_model.pth",
                        choices=["best_model.pth", "last_model.pth"])
    parser.add_argument("--lpips-eval-net", type=str, default="alex",
                        choices=["alex", "vgg", "squeeze", "none"],
                        help="LPIPS backbone for eval (pick a DIFFERENT net "
                             "than the training loss)")
    parser.add_argument("--stride-factor", type=float, default=0.5,
                        help="Inference stride = patch * factor. "
                             "0.5 = 50%% overlap (default, smooths patch "
                             "boundaries via Gaussian importance map). "
                             "1.0 = no overlap (legacy, visible patch grid).")
    parser.add_argument("--which", type=str, default="test",
                        choices=["test", "val"],
                        help="Which phantom list from data.real to evaluate")
    parser.add_argument("--save-predictions", type=str, default="light",
                        choices=["none", "light", "full"],
                        help="What to save per phantom: "
                             "'none'=metrics only, "
                             "'light'=preview PNGs only (default, ~30MB/phantom), "
                             "'full'=preview PNGs + 3 .raw volumes (~2.4GB/phantom)")
    parser.add_argument("--preview-slices", type=int, nargs="+",
                        default=[100, 200, 300, 400, 500, 600, 700],
                        help="z indices to render as preview PNGs")
    parser.add_argument("--lineprofile-config", type=str,
                        default="configs/lineprofiles.yaml",
                        help="YAML file with line profile definitions. "
                             "Set to '' to disable line profile extraction.")
    args = parser.parse_args()

    cfg_path = args.exp_dir / "config_used.yaml"
    if not cfg_path.exists():
        print(f"[eval] ERROR: {cfg_path} not found")
        return 1
    cfg = load_config(cfg_path)
    device = get_device(cfg["training"].get("resolved_device", None) or None)
    print(f"[eval] exp={cfg['exp_name']}  device={device}")
    print(f"[eval] units=mass_density (g/cm^3); vol-fraction + HU metrics "
          f"derived at eval time. display_vmax={_MATERIAL_VMAX}")

    # --- load model ---
    model = build_model(cfg).to(device)
    ckpt_path = args.exp_dir / "checkpoints" / args.checkpoint
    load_checkpoint(ckpt_path, model, map_location=device)
    model.eval()

    # --- inference settings ---
    patch_size = tuple(cfg["data"]["patch_size"])
    stride = tuple(max(1, int(p * args.stride_factor)) for p in patch_size)
    print(f"[eval] which={args.which}  patch={patch_size}  stride={stride}")

    # LPIPS eval backbone (must differ from training)
    lpips_eval_net = None if args.lpips_eval_net == "none" else args.lpips_eval_net
    train_perc = cfg["loss"]["perc_type"]
    if lpips_eval_net is not None:
        # auto-swap if user accidentally picked same backbone as training
        if train_perc == "lpips_alex" and lpips_eval_net == "alex":
            lpips_eval_net = "vgg"
            print("[eval] swapping LPIPS eval to 'vgg' (training used alex)")
        elif train_perc == "lpips_vgg" and lpips_eval_net == "vgg":
            lpips_eval_net = "alex"
            print("[eval] swapping LPIPS eval to 'alex' (training used vgg)")
        elif train_perc == "lpips_squeeze" and lpips_eval_net == "squeeze":
            lpips_eval_net = "alex"
            print("[eval] swapping LPIPS eval to 'alex' (training used squeeze)")

    # --- line profile config ---
    line_cfgs: List[Dict[str, object]] = []
    if args.lineprofile_config:
        lp_path = Path(args.lineprofile_config)
        if lp_path.exists():
            lp_yaml = load_config(lp_path)
            line_cfgs = list(lp_yaml.get("lineprofiles", []))
            print(f"[eval] line profiles loaded ({len(line_cfgs)}) from {lp_path}")
        else:
            print(f"[eval] WARN line profile config not found: {lp_path}")

    # --- inference + metrics ---
    per_vol_log = args.exp_dir / "logs" / f"eval_per_volume_{args.which}.jsonl"
    per_vol_log.unlink(missing_ok=True)

    preview_dir = args.exp_dir / "preview"
    raw_pred_dir = args.exp_dir / "predictions"
    save_mode = args.save_predictions
    vol_tag = cfg.get("data", {}).get("real", {}).get("vol_tag", "512x512x800")

    all_records: List[Dict[str, float]] = []
    for i, (phantom, vin, vgt) in enumerate(load_eval_volumes(cfg["data"], which=args.which)):
        print(f"[eval] volume {i+1} ({phantom})  input={vin.shape}")
        pred = sliding_window_inference(model, vin, patch_size=patch_size,
                                        stride=stride, device=str(device))

        # Primary metrics in MASS DENSITY (g/cm^3) units — this is what the
        # model trains/predicts in. Then we derive vol-fraction and HU
        # metrics from the same pred/gt arrays. Identical layout to UNet.
        rec = evaluate_all(pred, vgt, lpips_eval_net=lpips_eval_net,
                           lpips_eval_device=str(device),
                           lineprofile_configs=line_cfgs or None,
                           body_mask="auto")
        # Add volume-fraction versions of linearly-scaling metrics (suffix _vf)
        rec = add_volume_fraction_metrics(rec, pred, vgt)
        # Add HU-equivalent metrics at 80kVp & 140kVp effective energies
        # (suffix _HU80, _HU140). Skipped silently if xraydb not installed.
        rec = add_HU_metrics(rec, pred, vgt)

        rec["volume_idx"] = i
        rec["phantom"] = phantom
        append_jsonl(per_vol_log, rec)
        all_records.append(rec)
        print("   " + "  ".join(
            f"{k}={v:.4f}" for k, v in rec.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ))

        # ---- Save predictions/previews per save_mode ----
        if save_mode in ("light", "full"):
            try:
                save_slice_previews(pred, vgt, vin, phantom, preview_dir,
                                    slices=args.preview_slices)
                print(f"   preview PNGs → {preview_dir}/{phantom}_z*.png")
            except Exception as e:
                print(f"   [preview] WARN failed for {phantom}: {e}")
            if line_cfgs:
                try:
                    save_lineprofile_pngs(rec, line_cfgs, phantom, preview_dir)
                    print(f"   line profile PNGs → {preview_dir}/{phantom}_lp_*.png")
                except Exception as e:
                    print(f"   [lineprofile] WARN failed for {phantom}: {e}")
        if save_mode == "full":
            try:
                save_raw_predictions(pred, phantom, raw_pred_dir, vol_tag=vol_tag)
                print(f"   .raw predictions → {raw_pred_dir}/{phantom}_*_pred_*.raw")
            except Exception as e:
                print(f"   [save .raw] WARN failed for {phantom}: {e}")

    # --- aggregate ---
    agg = aggregate([{k: v for k, v in r.items()
                      if k not in ("volume_idx", "phantom")}
                     for r in all_records])

    out = {
        "exp_name": cfg["exp_name"],
        "perc_type": cfg["loss"]["perc_type"],
        "alpha_z": cfg["model"]["alpha_z"],
        "beta_xy": cfg["model"]["beta_xy"],
        "checkpoint": args.checkpoint,
        "which": args.which,
        "num_volumes": len(all_records),
        "phantoms": [r["phantom"] for r in all_records],
        "metrics": agg,
    }
    out_path = args.exp_dir / f"metrics_{args.which}.json"
    dump_json(out_path, out)
    print(f"\n[eval] saved aggregated metrics to {out_path}")

    # Pretty print
    print("\n  Aggregate (mean ± std over volumes):")
    for k, stats in agg.items():
        print(f"    {k:<20s} = {stats['mean']:.6f} ± {stats['std']:.6f}  (n={stats['n']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())

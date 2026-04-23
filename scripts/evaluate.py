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
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (  # noqa: E402
    build_datasets_from_config,
    sliding_window_inference,
    load_volumes_from_globs,
    create_synthetic_volumes,
)
from src.metrics import evaluate_all  # noqa: E402
from src.models import GECCUNet3D     # noqa: E402
from src.utils import (               # noqa: E402
    append_jsonl, dump_json, get_device, load_checkpoint, load_config,
)


def build_model(cfg: dict) -> GECCUNet3D:
    m = cfg["model"]
    data = cfg["data"]
    return GECCUNet3D(
        in_channels=data["num_energy_bins"],
        out_channels=data["num_materials"],
        encoder_channels=tuple(m["encoder_channels"]),
        decoder_channels=tuple(m["decoder_channels"]),
        search_window_size=m["search_window_size"],
        num_neighbors=m["num_neighbors"],
        ecc_hidden_dim=m["ecc_hidden_dim"],
        alpha_z=m["alpha_z"],
        beta_xy=m["beta_xy"],
    )


def load_val_volumes(data_cfg: dict):
    """Get val (input, gt) volume pairs.

    Mirrors logic in datasets.build_datasets_from_config but returns full
    volumes (not patches), so we can do sliding-window inference.
    """
    has_real = all(k in data_cfg for k in
                   ("val_input_glob", "val_target_glob"))
    if has_real:
        return load_volumes_from_globs(
            data_cfg["val_input_glob"], data_cfg["val_target_glob"]
        )
    syn = data_cfg.get("synthetic", {})
    if not syn.get("enabled", False):
        raise RuntimeError("No val globs and synthetic disabled.")
    n_val = syn.get("num_val_volumes", 1)
    vol_size = tuple(syn.get("vol_size", (3, 32, 64, 64)))
    num_materials = data_cfg.get("num_materials", 3)
    print("[eval] using SYNTHETIC val data")
    return create_synthetic_volumes(n_val, vol_size=vol_size,
                                    num_materials=num_materials, seed=1)


def aggregate(per_volume: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Return {metric: {mean, std, n}} over volumes, ignoring NaN."""
    agg: Dict[str, Dict[str, float]] = {}
    if not per_volume:
        return agg
    keys = set()
    for rec in per_volume:
        keys |= set(rec.keys())
    for k in sorted(keys):
        vals = np.array([rec.get(k, np.nan) for rec in per_volume],
                        dtype=np.float64)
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
                             "Smaller = more overlap = smoother, slower.")
    args = parser.parse_args()

    cfg_path = args.exp_dir / "config_used.yaml"
    if not cfg_path.exists():
        print(f"[eval] ERROR: {cfg_path} not found")
        return 1
    cfg = load_config(cfg_path)
    device = get_device(cfg["training"].get("resolved_device", None) or None)
    print(f"[eval] exp={cfg['exp_name']}  device={device}")

    # --- load model ---
    model = build_model(cfg).to(device)
    ckpt_path = args.exp_dir / "checkpoints" / args.checkpoint
    load_checkpoint(ckpt_path, model, map_location=device)
    model.eval()

    # --- load val volumes ---
    val_in, val_gt = load_val_volumes(cfg["data"])
    patch_size = tuple(cfg["data"]["patch_size"])
    stride = tuple(max(1, int(p * args.stride_factor)) for p in patch_size)
    print(f"[eval] {len(val_in)} val volumes  patch={patch_size}  stride={stride}")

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

    # --- inference + metrics ---
    per_vol_log = args.exp_dir / "logs" / "eval_per_volume.jsonl"
    per_vol_log.unlink(missing_ok=True)

    all_records: List[Dict[str, float]] = []
    for i, (vin, vgt) in enumerate(zip(val_in, val_gt)):
        print(f"[eval] volume {i+1}/{len(val_in)}  input={vin.shape}")
        pred = sliding_window_inference(model, vin, patch_size=patch_size,
                                        stride=stride, device=str(device))
        rec = evaluate_all(pred, vgt, lpips_eval_net=lpips_eval_net,
                           lpips_eval_device=str(device))
        rec["volume_idx"] = i
        append_jsonl(per_vol_log, rec)
        all_records.append(rec)
        print("   " + "  ".join(
            f"{k}={v:.4f}" for k, v in rec.items()
            if isinstance(v, float) and not (isinstance(v, bool))
        ))

    # --- aggregate ---
    agg = aggregate([{k: v for k, v in r.items() if k != "volume_idx"}
                     for r in all_records])

    out = {
        "exp_name": cfg["exp_name"],
        "perc_type": cfg["loss"]["perc_type"],
        "alpha_z": cfg["model"]["alpha_z"],
        "beta_xy": cfg["model"]["beta_xy"],
        "checkpoint": args.checkpoint,
        "num_val_volumes": len(val_in),
        "metrics": agg,
    }
    out_path = args.exp_dir / "metrics.json"
    dump_json(out_path, out)
    print(f"\n[eval] saved aggregated metrics to {out_path}")

    # Pretty print
    print("\n  Aggregate (mean ± std over volumes):")
    for k, stats in agg.items():
        print(f"    {k:<20s} = {stats['mean']:.6f} ± {stats['std']:.6f}  (n={stats['n']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())

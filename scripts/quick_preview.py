#!/usr/bin/env python3
"""Quick single-phantom preview for verifying inference fixes.

Runs sliding_window_inference on ONE phantom (no metrics, no aggregation)
and saves preview PNG(s) at specified z slice(s). Used to visually verify
the Tier 1 patch-stitching fix without re-running full evaluate (~7h/round).

Usage:
    # Default: female_pt142 from round04, z=400
    python scripts/quick_preview.py \
        --exp-dir results/5.3_sweep02_newlambda/round04 \
        --phantom female_pt142

    # Multiple slices
    python scripts/quick_preview.py \
        --exp-dir results/5.3_sweep02_newlambda/round04 \
        --phantom female_pt142 \
        --z-slices 200 400 600

Output: <exp-dir>/preview_quickfix/<phantom>_z<NNN>_clean.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import sliding_window_inference, load_real_volume   # noqa: E402
from src.utils import get_device, load_checkpoint, load_config          # noqa: E402
from scripts.evaluate import build_model, save_slice_previews          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True, type=Path,
                    help="results/<exp_name>/round0X/")
    ap.add_argument("--phantom", required=True,
                    help="e.g. female_pt142")
    ap.add_argument("--checkpoint", default="best_model.pth",
                    choices=["best_model.pth", "last_model.pth"])
    ap.add_argument("--z-slices", type=int, nargs="+", default=[400],
                    help="z indices to render (default: 400)")
    ap.add_argument("--stride-factor", type=float, default=0.5,
                    help="stride = patch * factor (default 0.5 = 50%% overlap)")
    ap.add_argument("--out-subdir", default="preview_quickfix",
                    help="Subdir under exp-dir for output PNGs "
                         "(default: preview_quickfix, keeps original preview/ intact)")
    ap.add_argument("--no-gaussian", action="store_true",
                    help="Disable Gaussian importance map (use box weighting). "
                         "For A/B comparison.")
    ap.add_argument("--data-root", default=None,
                    help="Override data.real.data_root from config_used.yaml "
                         "(use when phantom storage path has moved)")
    args = ap.parse_args()

    cfg_path = args.exp_dir / "config_used.yaml"
    if not cfg_path.exists():
        print(f"ERROR: {cfg_path} not found")
        return 1
    cfg = load_config(cfg_path)
    device = get_device(cfg["training"].get("resolved_device", None) or None)
    print(f"[quick_preview] device={device}  phantom={args.phantom}  z={args.z_slices}")

    # --- model ---
    model = build_model(cfg).to(device)
    ckpt = args.exp_dir / "checkpoints" / args.checkpoint
    load_checkpoint(ckpt, model, map_location=device)
    model.eval()
    print(f"[quick_preview] loaded {ckpt.name}")

    # --- load ONE phantom ---
    real_cfg = cfg["data"]["real"]
    data_root = args.data_root or real_cfg["data_root"]
    vol_shape = tuple(real_cfg.get("vol_shape", (800, 512, 512)))
    vol_tag = real_cfg.get("vol_tag", "512x512x800")
    if args.data_root:
        print(f"[quick_preview] data_root overridden: {data_root}")
    print(f"[quick_preview] loading {args.phantom} from {data_root} "
          f"(mass-density units, paper Fig 3 vmax)...")
    t0 = time.time()
    # Always load in MASS DENSITY (matches UNet baseline + paper convention).
    # Vol-fraction reporting is derived at eval time, no need to convert here.
    vin, vgt = load_real_volume(data_root, args.phantom,
                                vol_shape=vol_shape, vol_tag=vol_tag,
                                into_ram=True,
                                use_volume_fraction=False)
    print(f"   loaded in {time.time()-t0:.1f}s  in={vin.shape}  gt={vgt.shape}")

    # --- inference ---
    patch_size = tuple(cfg["data"]["patch_size"])
    stride = tuple(max(1, int(p * args.stride_factor)) for p in patch_size)
    print(f"[quick_preview] patch={patch_size}  stride={stride}  "
          f"gaussian={'OFF' if args.no_gaussian else 'ON'}")
    t0 = time.time()
    pred = sliding_window_inference(model, vin, patch_size=patch_size,
                                    stride=stride, device=str(device),
                                    gaussian_weight=not args.no_gaussian)
    print(f"   inference done in {time.time()-t0:.1f}s  out={pred.shape}")

    # --- save preview PNGs ---
    out_dir = args.exp_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_slice_previews(pred, vgt, vin, args.phantom, out_dir,
                        slices=args.z_slices)
    print(f"[quick_preview] PNG(s) saved to {out_dir}/")
    for z in args.z_slices:
        print(f"   {out_dir}/{args.phantom}_z{z:03d}_clean.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())

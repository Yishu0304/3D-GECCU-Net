#!/usr/bin/env python3
"""
Export per-voxel adaptive attention maps from a trained CSA-GECU-Net.

For each LNFA stage that uses adaptive attention, this script:
  1. Captures the per-voxel softmax weights over the N candidate neighbors
     (cached in `NonLocalFeatureExtractor.last_attention` during eval).
  2. Computes a z-bias score per voxel:
         z_bias = sum_i(w_i * |dz_mm_i|) / sum_i(w_i * |dxy_mm_i|)
     >1 means the voxel attends preferentially to z-axis neighbors (vessel-like
     thin axial structures); ~0 means xy-only (liver-like, isotropic).
  3. Saves the raw attention tensor, the z-bias score volume, and overlay
     PNGs (anatomy underlay + z-bias colormap) for paper Figure F.

This script runs ONE forward pass on a single patch (no sliding window) by
default. For full-volume coverage use --full-volume which tiles the volume
and aggregates z-bias on-the-fly.

Usage:
    python scripts/export_attention.py \
        --exp-dir results/5.3_sweep02_t2t3_mac/round03_pilot \
        --phantom male_pt145 \
        --center-z 400

    # Coronal viz of a vessel-rich z-range:
    python scripts/export_attention.py \
        --exp-dir results/<exp> --phantom male_pt145 \
        --center-z 380 --center-y 220 --center-x 256
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

# Make `src` importable when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402

from src.datasets import load_real_volume                        # noqa: E402
from src.models import NonLocalFeatureExtractor                  # noqa: E402
from src.utils import get_device, load_checkpoint, load_config   # noqa: E402
from scripts.evaluate import build_model                         # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_adaptive_lnfa(model: torch.nn.Module
                       ) -> List[Tuple[str, NonLocalFeatureExtractor]]:
    """Return [(qualified_name, module), ...] for every adaptive LNFA stage."""
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, NonLocalFeatureExtractor) and \
                mod.attention_head is not None:
            out.append((name, mod))
    return out


def compute_zbias_score(attn: np.ndarray, offsets: np.ndarray,
                        voxel_pitch: Tuple[float, float, float],
                        eps: float = 1e-6) -> np.ndarray:
    """attn: (N, D, H, W) softmax weights.
    offsets: (N, 3) integer (dz, dy, dx).
    voxel_pitch: (z_mm, y_mm, x_mm) per voxel.

    Returns z-bias score (D, H, W):
        z_bias = E_w[|dz_mm|] / max(E_w[|dxy_mm|], eps)
    """
    z_p, y_p, x_p = voxel_pitch
    dz_mm = offsets[:, 0].astype(np.float32) * z_p
    dy_mm = offsets[:, 1].astype(np.float32) * y_p
    dx_mm = offsets[:, 2].astype(np.float32) * x_p
    abs_dz = np.abs(dz_mm)                              # (N,)
    abs_dxy = np.sqrt(dy_mm ** 2 + dx_mm ** 2)          # (N,)
    num = (attn * abs_dz[:, None, None, None]).sum(axis=0)
    den = (attn * abs_dxy[:, None, None, None]).sum(axis=0)
    return num / np.maximum(den, eps)


def render_zbias_overlay(anatomy: np.ndarray, zbias: np.ndarray,
                         out_png: Path, title: str) -> None:
    """Side-by-side: anatomy (gray) | z-bias score (viridis) | overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Anatomy underlay (z=mid)
    axes[0].imshow(anatomy, cmap="gray")
    axes[0].set_title("Anatomy (80 kVp input)")
    axes[0].axis("off")

    # z-bias score
    im = axes[1].imshow(zbias, cmap="coolwarm",
                        vmin=0.0, vmax=max(2.0, float(np.percentile(zbias, 99))))
    axes[1].set_title(title + "\nz-bias score")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Overlay
    axes[2].imshow(anatomy, cmap="gray")
    axes[2].imshow(zbias, cmap="coolwarm", alpha=0.55,
                   vmin=0.0, vmax=max(2.0, float(np.percentile(zbias, 99))))
    axes[2].set_title("Overlay (z-bias on anatomy)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def upsample_to(volume: np.ndarray, target_shape: Tuple[int, int, int]
                ) -> np.ndarray:
    """Nearest-neighbor upsample (D, H, W) volume to target_shape. Used to
    align deeper-stage attention maps (which live at downsampled resolution
    after MaxPool2d) back to the original patch resolution for visualization."""
    src_d, src_h, src_w = volume.shape
    tgt_d, tgt_h, tgt_w = target_shape
    if (src_d, src_h, src_w) == (tgt_d, tgt_h, tgt_w):
        return volume
    # Build index grids (nearest neighbor)
    z_idx = np.linspace(0, src_d - 1, tgt_d).round().astype(np.int64)
    y_idx = np.linspace(0, src_h - 1, tgt_h).round().astype(np.int64)
    x_idx = np.linspace(0, src_w - 1, tgt_w).round().astype(np.int64)
    return volume[z_idx][:, y_idx][:, :, x_idx]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True, type=Path,
                    help="results/<exp_name>/round0X/")
    ap.add_argument("--phantom", required=True, help="e.g. male_pt145")
    ap.add_argument("--checkpoint", default="best_model.pth",
                    choices=["best_model.pth", "last_model.pth"])
    ap.add_argument("--center-z", type=int, default=None,
                    help="Z-center of the patch to inspect (default: vol_D / 2)")
    ap.add_argument("--center-y", type=int, default=None,
                    help="Y-center of the patch (default: vol_H / 2)")
    ap.add_argument("--center-x", type=int, default=None,
                    help="X-center of the patch (default: vol_W / 2)")
    ap.add_argument("--out-subdir", default="attention_export",
                    help="Subdir under exp-dir for outputs")
    ap.add_argument("--data-root", default=None,
                    help="Override data.real.data_root from config_used.yaml")
    ap.add_argument("--save-attention", action="store_true",
                    help="Also save the full per-stage attention tensor "
                         "(N, D, H, W) as .npy. Large files; skip by default.")
    args = ap.parse_args()

    # ---- config + model ----
    cfg_path = args.exp_dir / "config_used.yaml"
    if not cfg_path.exists():
        print(f"ERROR: {cfg_path} not found", file=sys.stderr)
        return 1
    cfg = load_config(cfg_path)
    if not cfg["model"].get("adaptive_attention", False):
        print("ERROR: this exp was trained with adaptive_attention=false; "
              "nothing to export.", file=sys.stderr)
        return 1

    device = get_device(cfg["training"].get("resolved_device", None) or None)
    print(f"[export_attention] device={device}  phantom={args.phantom}")

    model = build_model(cfg).to(device)
    ckpt = args.exp_dir / "checkpoints" / args.checkpoint
    load_checkpoint(ckpt, model, map_location=device)
    model.eval()
    print(f"[export_attention] loaded {ckpt.name}")

    lnfa_modules = find_adaptive_lnfa(model)
    if not lnfa_modules:
        print("ERROR: no NonLocalFeatureExtractor with adaptive_attention "
              "found in the loaded model.", file=sys.stderr)
        return 1
    print(f"[export_attention] found {len(lnfa_modules)} adaptive LNFA stages:")
    for name, mod in lnfa_modules:
        print(f"    - {name}: in_channels={mod.in_channels}, "
              f"N={mod.actual_N}, voxel_pitch={mod.voxel_pitch}")

    # ---- load phantom ----
    real_cfg = cfg["data"]["real"]
    data_root = args.data_root or real_cfg["data_root"]
    vol_shape = tuple(real_cfg.get("vol_shape", (800, 512, 512)))
    vol_tag = real_cfg.get("vol_tag", "512x512x800")
    print(f"[export_attention] loading {args.phantom} from {data_root}...")
    t0 = time.time()
    vin, _vgt = load_real_volume(data_root, args.phantom,
                                 vol_shape=vol_shape, vol_tag=vol_tag,
                                 into_ram=True, use_volume_fraction=False)
    print(f"   loaded in {time.time()-t0:.1f}s  in={vin.shape}")
    # vin: (M, D, H, W) numpy float32

    # ---- extract one patch ----
    patch_size = tuple(cfg["data"]["patch_size"])
    pd, ph, pw = patch_size
    cz = args.center_z if args.center_z is not None else vin.shape[1] // 2
    cy = args.center_y if args.center_y is not None else vin.shape[2] // 2
    cx = args.center_x if args.center_x is not None else vin.shape[3] // 2
    z0 = max(0, min(vin.shape[1] - pd, cz - pd // 2))
    y0 = max(0, min(vin.shape[2] - ph, cy - ph // 2))
    x0 = max(0, min(vin.shape[3] - pw, cx - pw // 2))
    patch_in = vin[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
    print(f"[export_attention] patch corner=(z={z0}, y={y0}, x={x0}), "
          f"size={patch_in.shape}")

    # ---- forward (eval mode caches last_attention) ----
    x = torch.from_numpy(patch_in).unsqueeze(0).float().to(device)  # (1, M, D, H, W)
    t0 = time.time()
    with torch.no_grad():
        _ = model(x)
    print(f"   forward done in {time.time()-t0:.1f}s")

    # ---- export per-stage attention + z-bias ----
    out_dir = args.exp_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Anatomy underlay: 80 kVp input, axial slice at patch z-mid
    anatomy_axial = patch_in[0, pd // 2]                   # (H, W)
    anatomy_coronal = patch_in[0, :, ph // 2, :]            # (D, W)

    summary_panels: List[Tuple[str, np.ndarray, np.ndarray]] = []

    for name, mod in lnfa_modules:
        attn_t = mod.last_attention                          # (1, N, d, h, w)
        if attn_t is None:
            print(f"   ! {name}: no cached attention (was the forward in train mode?)")
            continue
        attn = attn_t.squeeze(0).cpu().numpy().astype(np.float32)  # (N, d, h, w)
        offsets = mod.offsets_tensor.cpu().numpy()                  # (N, 3)
        voxel_pitch = mod.voxel_pitch

        zbias = compute_zbias_score(attn, offsets, voxel_pitch)     # (d, h, w)
        print(f"   {name}: attn shape={attn.shape}, "
              f"z-bias mean={zbias.mean():.3f} median={np.median(zbias):.3f} "
              f"p95={np.percentile(zbias, 95):.3f}")

        safe_name = name.replace(".", "_")
        np.save(out_dir / f"{args.phantom}_zbias_{safe_name}.npy", zbias)
        if args.save_attention:
            np.save(out_dir / f"{args.phantom}_attn_{safe_name}.npy", attn)

        # Upsample z-bias back to patch resolution for visualization
        zbias_up = upsample_to(zbias, (pd, ph, pw))
        # Axial PNG (z=mid)
        render_zbias_overlay(
            anatomy_axial, zbias_up[pd // 2],
            out_dir / f"{args.phantom}_zbias_{safe_name}_axial.png",
            title=f"{name} (axial z={z0 + pd // 2})",
        )
        # Coronal PNG (y=mid)
        render_zbias_overlay(
            anatomy_coronal, zbias_up[:, ph // 2, :],
            out_dir / f"{args.phantom}_zbias_{safe_name}_coronal.png",
            title=f"{name} (coronal y={y0 + ph // 2})",
        )

        summary_panels.append((name, anatomy_axial, zbias_up[pd // 2]))

    # ---- multi-stage summary panel ----
    if summary_panels:
        n_stages = len(summary_panels)
        fig, axes = plt.subplots(1, n_stages, figsize=(5 * n_stages, 5),
                                 squeeze=False)
        for i, (name, anat, zb) in enumerate(summary_panels):
            ax = axes[0, i]
            ax.imshow(anat, cmap="gray")
            ax.imshow(zb, cmap="coolwarm", alpha=0.55,
                      vmin=0.0,
                      vmax=max(2.0, float(np.percentile(zb, 99))))
            ax.set_title(f"{name}\n(z-bias overlay)")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{args.phantom}_summary.png",
                    dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[export_attention] summary -> "
              f"{out_dir}/{args.phantom}_summary.png")

    print(f"[export_attention] done. Outputs in {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

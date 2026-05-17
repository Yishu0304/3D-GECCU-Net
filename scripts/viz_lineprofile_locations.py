#!/usr/bin/env python3
"""Draw line-profile sample locations on top of phantom GT slices.

Standalone helper — does NOT depend on or affect training/eval code paths.
Loads GT for one phantom, renders the axial slice at z=400 with the three
xy lines overlaid + a sagittal slice showing the z-line.

Usage:
    python scripts/viz_lineprofile_locations.py \
        --phantom male_pt145 \
        --data-root /media/molloi-lab/1TB/yishu/phantoms_local \
        --lineprofile-config configs/lineprofiles.yaml \
        --out results/viz/lineprofile_locations_male_pt145.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import (   # noqa: E402
    MATERIAL_NAMES as _MATERIAL_NAMES,
    PER_MATERIAL_VMAX as _MATERIAL_VMAX,
    DEFAULT_VOL_SHAPE, DEFAULT_VOL_TAG,
)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_gt_only(data_root: Path, phantom: str,
                 vol_shape=DEFAULT_VOL_SHAPE,
                 vol_tag: str = DEFAULT_VOL_TAG,
                 gt_subdir: str = "material_decomp_gt_iodine") -> np.ndarray:
    """Load 3-channel GT (water, calcium, iodine) from raw files. No torch
    dependency — works on the Mac SMB mount as well as the server local disk.
    Returns (3, D, H, W) float32.
    """
    materials = _MATERIAL_NAMES
    out = np.empty((3, *vol_shape), dtype=np.float32)
    for ci, mat in enumerate(materials):
        # Try direct path first, then GT subdir convention
        candidates = [
            data_root / f"{phantom}_{mat}_{vol_tag}.raw",
            data_root / gt_subdir / f"{phantom}_{mat}_{vol_tag}.raw",
            data_root / "material_decomp_gt_iodine" / f"{phantom}_{mat}_{vol_tag}.raw",
            data_root / "material_decomp_gt_v2_full" / f"{phantom}_{mat}_{vol_tag}.raw",
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"Could not find {mat} GT for {phantom}; tried:\n  "
                + "\n  ".join(str(p) for p in candidates))
        arr = np.fromfile(path, dtype=np.float32)
        if arr.size != int(np.prod(vol_shape)):
            raise ValueError(f"{path} size {arr.size} != expected {np.prod(vol_shape)}")
        out[ci] = arr.reshape(vol_shape)
    return out


_LINE_COLOR = {
    "xy_through_organs": "deepskyblue",
    "xy_through_aorta": "lime",
    "xy_through_bone": "red",
    "z_through_liver": "magenta",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phantom", required=True)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--vol-shape", type=int, nargs=3, default=(800, 512, 512))
    ap.add_argument("--vol-tag", default="512x512x800")
    ap.add_argument("--lineprofile-config", default="configs/lineprofiles.yaml")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    cfgs = yaml.safe_load(Path(args.lineprofile_config).read_text())["lineprofiles"]

    print(f"[viz] loading GT for {args.phantom}...")
    gt = load_gt_only(args.data_root, args.phantom,
                      vol_shape=tuple(args.vol_shape), vol_tag=args.vol_tag)
    print(f"[viz] GT shape: {gt.shape}")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Layout: 2x2.
    # (0,0) z=400 axial water  + 3 xy lines (organs, aorta, bone)
    # (0,1) z=400 axial calcium + bone line highlighted
    # (1,0) z=400 axial iodine + aorta line highlighted
    # (1,1) sagittal at x=256 (water) showing z line at y=280, z∈[200,700]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))

    # Axial slice z=400
    z_ax = 400
    for (panel_idx, mat_idx) in [((0,0), 0), ((0,1), 1), ((1,0), 2)]:
        ax = axes[panel_idx]
        vmax = _MATERIAL_VMAX[mat_idx]
        ax.imshow(gt[mat_idx, z_ax], cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(f"{_MATERIAL_NAMES[mat_idx]} GT — z={z_ax} (vmax={vmax:g})",
                     fontsize=12)
        ax.axis("on")

        # Overlay xy lines that lie on z=400
        for c in cfgs:
            if c["direction"] != "x":
                continue
            if c.get("z") != z_ax:
                continue
            color = _LINE_COLOR.get(c["name"], "yellow")
            y = c["y"]
            x0, x1 = c["x_range"]
            # Highlight the line that targets THIS material more strongly
            lw = 3.0 if c["material"] == _MATERIAL_NAMES[mat_idx] else 1.4
            alpha = 1.0 if c["material"] == _MATERIAL_NAMES[mat_idx] else 0.55
            ax.plot([x0, x1], [y, y], color=color, lw=lw, alpha=alpha,
                    label=f"{c['name']} (y={y}, x∈[{x0},{x1}], target={c['material']})")
            ax.plot(x0, y, marker="|", color=color, markersize=10)
            ax.plot(x1, y, marker="|", color=color, markersize=10)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=8, framealpha=0.9)

    # Sagittal water slice (y-z plane) at x=256
    z_cfg = next((c for c in cfgs if c["direction"] == "z"), None)
    if z_cfg is not None:
        x_sag = z_cfg["x"]
        y_z = z_cfg["y"]
        z0, z1 = z_cfg["z_range"]
        # gt shape: (3, D, H, W). Sagittal = pick W=x_sag → shape (D, H)
        sag = gt[0, :, :, x_sag]    # water
        ax = axes[1, 1]
        # Display with z (D) on horizontal axis, y (H) vertical
        ax.imshow(sag.T, cmap="gray", vmin=0, vmax=_MATERIAL_VMAX[0],
                  origin="lower", aspect="auto")
        ax.set_title(f"water GT — sagittal slice at x={x_sag}\n"
                     f"(horizontal=z, vertical=y)", fontsize=12)
        ax.set_xlabel("z (slice index)")
        ax.set_ylabel("y")
        # Draw z line: at y=y_z, from z=z0 to z=z1
        color = _LINE_COLOR[z_cfg["name"]]
        ax.plot([z0, z1], [y_z, y_z], color=color, lw=3.0,
                label=f"z_through_liver  (y={y_z}, x={x_sag}, z∈[{z0},{z1}])")
        ax.plot(z0, y_z, marker="|", color=color, markersize=12)
        ax.plot(z1, y_z, marker="|", color=color, markersize=12)
        # Mark z=400 (where the axial slices were taken) for cross-reference
        ax.axvline(z_ax, color="white", ls="--", lw=0.8, alpha=0.5,
                   label=f"z={z_ax} (axial slices in left panels)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20), fontsize=8)

    plt.suptitle(f"Line profile sample locations — {args.phantom}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

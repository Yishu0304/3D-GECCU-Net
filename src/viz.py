"""Shared visualization helpers used by evaluate.py and baseline_*.py.

Consolidates three sets of plotting routines that previously had near-identical
copies in scripts/{evaluate, baseline_lsq, baseline_xue2017}.py:

  - save_raw_predictions: dump 3-channel prediction as .raw files
  - save_lineprofile_pngs: 1D pred-vs-GT line plot with paper-vmax reference
  - save_slice_previews:  paper-style 2x3 (clean) + 3x3 (witherr) PNGs

The `method_label` and `pred_color` knobs let each caller (GECCU-net, LSQ,
Xue) keep its own legend / row label.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from src.constants import (
    MATERIAL_NAMES,
    PER_MATERIAL_VMAX,
    DEFAULT_VOL_TAG,
)


# ---------------------------------------------------------------------------
# Save raw .float32 predictions (3 files, matches GT naming convention)
# ---------------------------------------------------------------------------
def save_raw_predictions(pred: np.ndarray, phantom: str, out_dir: Path,
                         vol_tag: str = DEFAULT_VOL_TAG) -> None:
    """pred: (3, D, H, W) float32, channel order (water, calcium, iodine)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(MATERIAL_NAMES):
        path = out_dir / f"{phantom}_{name}_pred_{vol_tag}.raw"
        pred[i].astype(np.float32).tofile(path)


# ---------------------------------------------------------------------------
# 1D line profiles (pred vs GT)
# ---------------------------------------------------------------------------
def save_lineprofile_pngs(per_phantom_metrics: Dict[str, object],
                          line_cfgs: Sequence[Dict[str, object]],
                          phantom: str,
                          out_dir: Path,
                          *,
                          method_label: str = "GECCU-net",
                          pred_color: str = "tab:purple") -> None:
    """For each entry in `line_cfgs`, write `<phantom>_lp_<name>.png` containing
    a 1D line plot of pred and GT with paper-display-vmax reference.

    Source data: `per_phantom_metrics["lp_<name>"]` (pred) and
    `per_phantom_metrics["lp_<name>_gt"]` (GT), both 1D sequences.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in line_cfgs:
        name = cfg.get("name")
        if not name:
            continue
        pred_arr = per_phantom_metrics.get(f"lp_{name}")
        gt_arr = per_phantom_metrics.get(f"lp_{name}_gt")
        if pred_arr is None or gt_arr is None:
            continue
        pred_arr, gt_arr = list(pred_arr), list(gt_arr)
        if not pred_arr:
            continue
        x = list(range(len(pred_arr)))
        material = cfg.get("material", "?")
        direction = cfg.get("direction", "?")
        try:
            paper_vmax = PER_MATERIAL_VMAX[MATERIAL_NAMES.index(material)]
        except ValueError:
            paper_vmax = None
        data_max = max(max(pred_arr), max(gt_arr), 0.0)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, gt_arr, color="black", lw=1.8, label="Ground Truth")
        ax.plot(x, pred_arr, color=pred_color, lw=1.4, label=method_label)
        if paper_vmax is not None and 0 < paper_vmax < data_max:
            ax.axhline(paper_vmax, color="gray", ls="--", lw=0.8, alpha=0.6,
                       label=f"Paper display vmax ({paper_vmax:g})")
        ax.set_xlabel(f"Voxel along {direction}-axis")
        ax.set_ylabel(f"{material} concentration (g/cm$^3$)")
        ax.set_title(f"{phantom} — {name}")
        if data_max > 0:
            ax.set_ylim(0, data_max * 1.10)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        plt.savefig(out_dir / f"{phantom}_lp_{name}.png",
                    dpi=100, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# 2x3 / 3x3 slice preview PNGs (paper Fig 3 layout)
# ---------------------------------------------------------------------------
def save_slice_previews(pred: np.ndarray,
                        gt: np.ndarray,
                        phantom: str,
                        out_dir: Path,
                        slices: Sequence[int],
                        *,
                        method_label: str = "GECCU-net",
                        mask_target: str = "both",
                        body_mask_eps: float = 1e-2) -> None:
    """Save paper-style 2x3 clean + 3x3 witherr PNGs per requested z slice.

    Args:
        pred / gt:      (3, D, H, W) MASS DENSITY (g/cm^3), channel order
                        (water, calcium, iodine).
        slices:         z indices to render.
        method_label:   left-column row label of the prediction row (e.g.
                        'GECCU-net', 'LSQ-volconv', 'Xue 2017').
        mask_target:    'both' -> mask BOTH gt and pred display by GT body
                                  mask. Matches evaluate.py's behavior.
                        'pred' -> mask only pred display (LSQ-style; GT shown
                                  raw, which looks ~identical in air because
                                  GT values are ~0 there).
                        'none' -> no masking.
        body_mask_eps:  threshold for `(gt.sum(0) > eps)` body mask.
    """
    if mask_target not in ("both", "pred", "none"):
        raise ValueError(f"mask_target must be 'both' | 'pred' | 'none', got {mask_target!r}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = pred.shape[1]
    valid_z = [z for z in slices if 0 <= z < D]
    if not valid_z:
        return

    for z in valid_z:
        mask_2d: Optional[np.ndarray] = None
        if mask_target != "none":
            mask_2d = (gt[:, z].sum(axis=0) > body_mask_eps).astype(np.float32)

        def _disp_gt(arr: np.ndarray) -> np.ndarray:
            return arr * mask_2d if mask_target == "both" and mask_2d is not None else arr

        def _disp_pred(arr: np.ndarray) -> np.ndarray:
            if mask_target == "both" and mask_2d is not None:
                return arr * mask_2d
            if mask_target == "pred" and mask_2d is not None:
                return np.where(mask_2d > 0, arr, 0.0)
            return arr

        # ---- clean: 2x3 (GT row + Pred row) ----
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for i, name in enumerate(MATERIAL_NAMES):
            vmax = PER_MATERIAL_VMAX[i]
            axes[0, i].imshow(_disp_gt(gt[i, z]), cmap="gray", vmin=0, vmax=vmax)
            axes[0, i].set_title(f"{name} GT  (vmax={vmax:g})", fontsize=11)
            axes[1, i].imshow(_disp_pred(pred[i, z]), cmap="gray", vmin=0, vmax=vmax)
            axes[1, i].set_title(f"{name} Pred", fontsize=11)
        for ax in axes.ravel():
            ax.axis("off")
        axes[0, 0].text(-0.05, 0.5, "Ground Truth",
                        transform=axes[0, 0].transAxes,
                        rotation=90, va="center", ha="right",
                        fontsize=12, fontweight="bold")
        axes[1, 0].text(-0.05, 0.5, method_label,
                        transform=axes[1, 0].transAxes,
                        rotation=90, va="center", ha="right",
                        fontsize=12, fontweight="bold")
        plt.suptitle(f"{phantom}  z={z}", fontsize=13)
        plt.tight_layout()
        plt.savefig(out_dir / f"{phantom}_z{z:03d}_clean.png",
                    dpi=100, bbox_inches="tight")
        plt.close(fig)

        # ---- witherr: 3x3 (GT + Pred + |Pred-GT|) ----
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))
        for i, name in enumerate(MATERIAL_NAMES):
            vmax = PER_MATERIAL_VMAX[i]
            gt_disp = _disp_gt(gt[i, z])
            pred_disp = _disp_pred(pred[i, z])
            axes[0, i].imshow(gt_disp, cmap="gray", vmin=0, vmax=vmax)
            axes[0, i].set_title(f"{name} GT  (vmax={vmax:g})", fontsize=11)
            axes[1, i].imshow(pred_disp, cmap="gray", vmin=0, vmax=vmax)
            axes[1, i].set_title(f"{name} Pred", fontsize=11)
            err_abs = np.abs(pred_disp - gt_disp)
            im = axes[2, i].imshow(err_abs, cmap="gray", vmin=0, vmax=vmax)
            axes[2, i].set_title("|Pred − GT|", fontsize=11)
            plt.colorbar(im, ax=axes[2, i], fraction=0.046, pad=0.04)
        for ax in axes.ravel():
            ax.axis("off")
        axes[0, 0].text(-0.05, 0.5, "Ground Truth",
                        transform=axes[0, 0].transAxes,
                        rotation=90, va="center", ha="right",
                        fontsize=12, fontweight="bold")
        axes[1, 0].text(-0.05, 0.5, method_label,
                        transform=axes[1, 0].transAxes,
                        rotation=90, va="center", ha="right",
                        fontsize=12, fontweight="bold")
        axes[2, 0].text(-0.05, 0.5, "|Error|",
                        transform=axes[2, 0].transAxes,
                        rotation=90, va="center", ha="right",
                        fontsize=12, fontweight="bold")
        plt.suptitle(f"{phantom}  z={z}  (with error)", fontsize=13)
        plt.tight_layout()
        plt.savefig(out_dir / f"{phantom}_z{z:03d}_witherr.png",
                    dpi=100, bbox_inches="tight")
        plt.close(fig)

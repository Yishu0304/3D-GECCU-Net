#!/usr/bin/env python3
"""
Re-render line profile PNGs from existing per_volume.jsonl files.

Use case: when scripts/evaluate.py's line-profile y-axis was set to paper's
display vmax (3e-4 for iodine), peaks in the actual data (which can reach
1e-2 in our XCAT aorta data) got clipped. This script reads the line profile
1D arrays already saved in per_volume.jsonl and redraws PNGs with the
ACTUAL data max as the y-limit.

Safe to run while training/eval is still going — it only reads .jsonl and
writes .png; no code or model state is touched.

Usage:
    # redraw a single experiment dir
    python scripts/redraw_line_profiles.py --exp-dir results/sweep05_betaxy_05

    # redraw all completed sweep dirs
    python scripts/redraw_line_profiles.py --all-sweeps
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path) -> dict:
    """Inlined to avoid pulling src.utils (which imports torch)."""
    with open(path, "r") as f:
        return yaml.safe_load(f)

# Same constants as scripts/evaluate.py
_MATERIAL_NAMES = ("water", "calcium", "iodine")
_MATERIAL_VMAX = (1.2, 0.13, 3e-4)        # paper Fig 3 caption (display window)


def render_one_lineprofile(pred_arr: Sequence[float], gt_arr: Sequence[float],
                            phantom: str, name: str, material: str,
                            direction: str, out_dir: Path) -> None:
    """Render a single line profile PNG.

    Same logic as scripts/evaluate.py:save_lineprofile_pngs (post-fix):
        y-axis = 0 .. actual data max * 1.10
        paper display vmax shown as faint horizontal reference if below peak
    """
    if not pred_arr or not gt_arr:
        return
    if len(pred_arr) == 0:
        return

    x = list(range(len(pred_arr)))
    try:
        paper_vmax = _MATERIAL_VMAX[_MATERIAL_NAMES.index(material)]
    except ValueError:
        paper_vmax = None

    data_max = max(max(pred_arr), max(gt_arr), 0.0)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, gt_arr, color="black", lw=1.8, label="Ground Truth")
    ax.plot(x, pred_arr, color="tab:purple", lw=1.4, label="GECCU-net")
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


def redraw_exp(exp_dir: Path, lp_config_path: Path) -> int:
    """Redraw line profile PNGs for one experiment dir.

    Returns count of PNGs (re)written.
    """
    per_vol = exp_dir / "logs" / "eval_per_volume_test.jsonl"
    if not per_vol.is_file():
        print(f"  [skip] {exp_dir.name}: per_volume.jsonl not found")
        return 0

    if not lp_config_path.is_file():
        print(f"  [skip] {exp_dir.name}: line profile config not found "
              f"({lp_config_path})")
        return 0
    lp_yaml = load_config(lp_config_path)
    line_cfgs: List[Dict[str, object]] = list(lp_yaml.get("lineprofiles", []))
    if not line_cfgs:
        print(f"  [skip] {exp_dir.name}: no lineprofiles in config")
        return 0

    preview_dir = exp_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Read all per-phantom records
    rows: List[dict] = []
    with open(per_vol) as f:
        for line in f:
            rows.append(json.loads(line))

    n_written = 0
    for rec in rows:
        phantom = rec.get("phantom", "?")
        for lc in line_cfgs:
            name = lc.get("name")
            if not name:
                continue
            pred_arr = rec.get(f"lp_{name}")
            gt_arr = rec.get(f"lp_{name}_gt")
            if pred_arr is None or gt_arr is None:
                continue
            material = lc.get("material", "?")
            direction = lc.get("direction", "?")
            render_one_lineprofile(
                list(pred_arr), list(gt_arr),
                phantom=phantom, name=name, material=material,
                direction=direction, out_dir=preview_dir,
            )
            n_written += 1
    print(f"  [ok]   {exp_dir.name}: rewrote {n_written} line profile PNGs "
          f"({len(rows)} phantom × {len(line_cfgs)} lines)")
    return n_written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, default=None,
                        help="Single experiment dir (e.g. results/sweep05_betaxy_05).")
    parser.add_argument("--all-sweeps", action="store_true",
                        help="Process all results/sweep0* dirs.")
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--lineprofile-config", type=Path,
                        default=PROJECT_ROOT / "configs/lineprofiles.yaml")
    args = parser.parse_args()

    if not args.exp_dir and not args.all_sweeps:
        parser.error("specify --exp-dir or --all-sweeps")

    if args.exp_dir:
        targets = [args.exp_dir]
    else:
        targets = sorted(args.results_root.glob("sweep0*"))
        if not targets:
            print(f"[redraw] no sweep dirs under {args.results_root}")
            return 1

    total = 0
    print(f"[redraw] line profile config = {args.lineprofile_config}")
    print(f"[redraw] targets ({len(targets)}):")
    for d in targets:
        n = redraw_exp(d, args.lineprofile_config)
        total += n
    print(f"\n[redraw] DONE. {total} PNG files (re)written across {len(targets)} dirs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

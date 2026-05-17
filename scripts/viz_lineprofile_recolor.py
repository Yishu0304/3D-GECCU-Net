#!/usr/bin/env python3
"""Re-render line profile PNGs with colors matched to location-overlay figure.

Reads lp_<name> / lp_<name>_gt arrays already saved in eval_per_volume_test.jsonl
(no inference needed) and replots with each line's prediction color matching
the color used in viz_lineprofile_locations.py.

Usage:
    python scripts/viz_lineprofile_recolor.py \
        --jsonl results/5.3_sweep02_newlambda/round03/logs/eval_per_volume_test.jsonl \
        --phantom male_pt167 \
        --lineprofile-config configs/lineprofiles.yaml \
        --out-dir results/viz/male_pt167_recolored \
        --method-label GECCU-net
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import MATERIAL_NAMES, PER_MATERIAL_VMAX  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# Same colors as scripts/viz_lineprofile_locations.py overlay
_LINE_COLOR = {
    "xy_through_organs": "deepskyblue",
    "xy_through_aorta":  "lime",
    "xy_through_bone":   "red",
    "z_through_liver":   "magenta",
}

_MATERIAL_VMAX = dict(zip(MATERIAL_NAMES, PER_MATERIAL_VMAX))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, type=Path)
    ap.add_argument("--phantom", required=True)
    ap.add_argument("--lineprofile-config", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--method-label", default="GECCU-net")
    args = ap.parse_args()

    # Find phantom record
    rec = None
    for line in open(args.jsonl):
        r = json.loads(line)
        ph = r.get("phantom") or f"vol{int(r.get('volume_idx', 0))}"
        if ph == args.phantom:
            rec = r
            break
    if rec is None:
        print(f"ERROR: phantom {args.phantom} not found in {args.jsonl}")
        return 1

    cfgs = yaml.safe_load(args.lineprofile_config.read_text())["lineprofiles"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    for cfg in cfgs:
        name = cfg["name"]
        material = cfg.get("material", "?")
        direction = cfg.get("direction", "?")
        pred_arr = rec.get(f"lp_{name}")
        gt_arr = rec.get(f"lp_{name}_gt")
        if pred_arr is None or gt_arr is None:
            print(f"  skip {name} (missing lp data)")
            continue
        pred_arr = list(pred_arr); gt_arr = list(gt_arr)
        if not pred_arr:
            continue

        x = list(range(len(pred_arr)))
        color = _LINE_COLOR.get(name, "tab:purple")
        paper_vmax = _MATERIAL_VMAX.get(material)
        data_max = max(max(pred_arr), max(gt_arr), 0.0)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, gt_arr, color="black", lw=1.8, label="Ground Truth")
        ax.plot(x, pred_arr, color=color, lw=1.6, label=args.method_label)
        if paper_vmax is not None and 0 < paper_vmax < data_max:
            ax.axhline(paper_vmax, color="gray", ls="--", lw=0.8, alpha=0.6,
                       label=f"Paper display vmax ({paper_vmax:g})")
        ax.set_xlabel(f"Voxel along {direction}-axis")
        ax.set_ylabel(f"{material} concentration (g/cm$^3$)")
        ax.set_title(f"{args.phantom} — {name}")
        if data_max > 0:
            ax.set_ylim(0, data_max * 1.10)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        out_path = args.out_dir / f"{args.phantom}_lp_{name}.png"
        plt.savefig(out_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {out_path}  (color={color})")
        n_written += 1

    print(f"\n✅ wrote {n_written} PNG(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

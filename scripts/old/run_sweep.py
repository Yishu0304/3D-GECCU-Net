#!/usr/bin/env python3
"""
Hyper-parameter sweep dispatcher.

Trains N configs IN PARALLEL on a SHARED train/val/test split (so that any
metric difference between configs is attributable to hyper-parameters, not
to data-split luck). Designed for the user's 6-config sweep over:
    lambda balance + water L2 + iodine reweighting + beta_xy.

Each config runs ONE round (single split, no MCCV averaging). The split is
sampled once via `sample_mccv_rounds(... num_rounds=1, ...)` from the same
sampler used by the production MCCV scheduler, so the resulting test set is
distributionally identical to a single MCCV round.

Outputs:
    results/<config_exp_name>/
        ├── checkpoints/best_model.pth      (via train.py)
        ├── config_used.yaml
        ├── logs/train_log.jsonl            (per-epoch loss breakdown)
        ├── logs/eval_per_volume_test.jsonl (per-phantom test metrics)
        ├── logs/train_eval.stdout.log
        ├── metrics_test.json               (5-phantom mean ± std)
        ├── per_volume.jsonl                (one line per test phantom)
        ├── preview/                        (paper-style PNG previews)
        ├── split_manifest.json             (the shared split, copied here)
        └── summary.json                    (training summary + sweep knobs)

    results/sweep_summary.json              (cross-config comparison table)

Usage:
    CUDA_VISIBLE_DEVICES=2,3,4 \\
    python scripts/run_sweep.py \\
        --configs configs/sweep01_balanced_lambda.yaml \\
                  configs/sweep02_water_l2.yaml \\
                  configs/sweep03_iodine_x10.yaml \\
                  configs/sweep04_iodine_x100.yaml \\
                  configs/sweep05_betaxy_05.yaml \\
                  configs/sweep06_betaxy_15.yaml \\
        --gpus 2 3 4 --slots-per-gpu 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import discover_phantoms                # noqa: E402
from src.utils import dump_json, load_config, save_config  # noqa: E402
from scripts.run_mccv import (                            # noqa: E402
    sample_mccv_rounds, split_train_val,
    launch_round_async, parallel_dispatch,
)


# ---------------------------------------------------------------------------
# Build per-sweep config (apply shared split + write to results dir)
# ---------------------------------------------------------------------------
def build_sweep_config(base_cfg: dict, train_phantoms: List[str],
                       val_phantoms: List[str], test_phantoms: List[str],
                       data_root: str) -> dict:
    cfg = json.loads(json.dumps(base_cfg))   # deep copy
    cfg.setdefault("data", {})
    cfg["data"].setdefault("real", {})
    cfg["data"]["real"]["enabled"] = True
    cfg["data"]["real"]["data_root"] = data_root
    cfg["data"]["real"]["train_phantoms"] = train_phantoms
    cfg["data"]["real"]["val_phantoms"] = val_phantoms
    cfg["data"]["real"]["test_phantoms"] = test_phantoms
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", required=True, type=Path, nargs="+",
                        help="List of sweep config YAMLs (one per run).")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override data.real.data_root in each config.")
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3, 4],
                        help="GPU IDs available for parallel training.")
    parser.add_argument("--slots-per-gpu", type=int, default=2,
                        help="Concurrent procs per GPU (matches "
                             "memory_fraction in config).")
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the shared split sampling. The same "
                             "seed produces the same split as MCCV round 0.")
    parser.add_argument("--test-size", type=int, default=5)
    parser.add_argument("--val-size", type=int, default=5)
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--stride-factor", type=float, default=1.0)
    parser.add_argument("--save-predictions", type=str, default="light",
                        choices=["none", "light", "full"])
    parser.add_argument("--shared-split-tag", type=str, default="sweep_split",
                        help="Subdir under results/ to store the shared "
                             "split manifest (just for documentation).")
    args = parser.parse_args()

    # --- load all configs (validate they exist & parseable) ---
    sweep_cfgs: List[Tuple[Path, dict]] = []
    for cfg_path in args.configs:
        if not cfg_path.is_file():
            print(f"[sweep] ERROR: config not found: {cfg_path}")
            return 1
        sweep_cfgs.append((cfg_path, load_config(cfg_path)))

    # Use first config's data_root (all should match)
    first_cfg = sweep_cfgs[0][1]
    data_root = (str(args.data_root) if args.data_root is not None
                 else first_cfg["data"]["real"]["data_root"])

    # --- discover phantoms ---
    phantoms = discover_phantoms(data_root)
    if len(phantoms) == 0:
        print(f"[sweep] no phantoms found under {data_root}")
        return 1
    print(f"[sweep] {len(phantoms)} phantoms discovered under {data_root}")

    # --- sample ONE shared split (== MCCV round 0 with same seed) ---
    test_rounds = sample_mccv_rounds(
        phantoms, num_rounds=1, test_size=args.test_size,
        max_overlap=args.test_size, seed=args.seed,
    )
    test_phantoms = test_rounds[0]
    train_phantoms, val_phantoms = split_train_val(
        phantoms, test_phantoms, val_size=args.val_size,
        seed=args.seed + 1000,
    )

    # --- record the shared split for reproducibility ---
    shared_dir = args.results_root / args.shared_split_tag
    shared_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": args.seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "test_phantoms": test_phantoms,
        "val_phantoms": val_phantoms,
        "train_phantoms": train_phantoms,
        "num_train": len(train_phantoms),
        "num_val": len(val_phantoms),
        "num_test": len(test_phantoms),
        "configs": [str(p) for p, _ in sweep_cfgs],
    }
    dump_json(shared_dir / "split_manifest.json", manifest)

    print()
    print(f"[sweep] shared split (seed={args.seed}):")
    print(f"  test  ({len(test_phantoms)}): {test_phantoms}")
    print(f"  val   ({len(val_phantoms)}): {val_phantoms}")
    print(f"  train ({len(train_phantoms)})")
    print()

    # --- build per-config result dirs + write per-config configs ---
    runs = []
    for cfg_path, base_cfg in sweep_cfgs:
        run_cfg = build_sweep_config(base_cfg,
                                     train_phantoms, val_phantoms, test_phantoms,
                                     data_root=data_root)
        exp_name = run_cfg["exp_name"]
        result_dir = args.results_root / exp_name
        result_dir.mkdir(parents=True, exist_ok=True)
        # Write the resolved config the train script will load
        resolved_cfg_path = result_dir / "_sweep_config.yaml"
        save_config(run_cfg, resolved_cfg_path)
        # Drop a copy of the manifest in each exp dir
        dump_json(result_dir / "split_manifest.json", manifest)
        runs.append({
            "exp_name": exp_name,
            "cfg_path": resolved_cfg_path,
            "result_dir": result_dir,
        })
        print(f"[sweep] queued: {exp_name}  config={cfg_path.name}")

    # --- build slot pool ---
    gpus = list(args.gpus)
    slots_per_gpu = int(args.slots_per_gpu)
    slot_pool = [(g, s) for g in gpus for s in range(slots_per_gpu)]
    print(f"\n[sweep] PARALLEL: GPUs={gpus}, slots/GPU={slots_per_gpu}, "
          f"total slots={len(slot_pool)}, runs={len(runs)}")

    completed: List[dict] = []

    def _on_complete(idx, run):
        def _cb(round_idx, returncode):
            if returncode != 0:
                print(f"[sweep] {run['exp_name']} FAILED (rc={returncode}); "
                      f"see logs/")
                return
            mtest = run["result_dir"] / "metrics_test.json"
            if not mtest.is_file():
                print(f"[sweep] {run['exp_name']}: metrics_test.json missing")
                return
            metrics = json.loads(mtest.read_text())
            metrics["exp_name"] = run["exp_name"]
            completed.append(metrics)
            print(f"[sweep] OK {run['exp_name']}")
        return _cb

    tasks = []
    for i, run in enumerate(runs):
        log_path = run["result_dir"] / "logs" / "train_eval.stdout.log"

        def make_launch(cfg_path=run["cfg_path"],
                        result_dir=run["result_dir"], log_path=log_path):
            def _launch(gpu_id):
                return launch_round_async(
                    cfg_path=cfg_path, exp_result_dir=result_dir,
                    results_root=args.results_root, gpu_id=gpu_id,
                    stride_factor=args.stride_factor,
                    save_predictions=args.save_predictions,
                    log_path=log_path,
                )
            return _launch

        tasks.append({
            "round_idx": i,
            "launch_fn": make_launch(),
            "on_complete": _on_complete(i, run),
        })

    parallel_dispatch(tasks, slot_pool, poll_interval=args.poll_interval)

    # --- cross-config summary table ---
    if completed:
        print(f"\n{'=' * 80}")
        print(f"  SWEEP SUMMARY  ({len(completed)} / {len(runs)} runs)")
        print(f"{'=' * 80}")
        # pick interesting metrics
        key_metrics = ["rmse", "rmse_water", "rmse_calcium", "rmse_iodine",
                       "ssim", "ssim_water", "ssim_calcium", "ssim_iodine",
                       "fsim", "psnr", "lpips_vgg"]
        header = (f"  {'config':<32s} | "
                  + " | ".join(f"{k:>11s}" for k in key_metrics))
        print(header)
        print("  " + "-" * (len(header) - 2))
        # Sort by rmse_iodine (the interesting target for the sweep)
        completed.sort(
            key=lambda r: r.get("metrics", {})
                           .get("rmse_iodine", {}).get("mean", float("inf"))
        )
        rows = []
        for rec in completed:
            metrics = rec.get("metrics", {})
            row_vals = []
            for k in key_metrics:
                m = metrics.get(k, {})
                v = m.get("mean", float("nan"))
                row_vals.append(f"{v:>11.5f}" if v == v else f"{'nan':>11s}")
            row = f"  {rec['exp_name']:<32s} | " + " | ".join(row_vals)
            print(row)
            rows.append({"exp_name": rec["exp_name"], "metrics": metrics})
        # Save to disk for downstream paper figure scripts
        dump_json(args.results_root / "sweep_summary.json", {
            "shared_split": manifest,
            "results": rows,
        })
        print(f"\n[sweep] saved cross-config table -> {args.results_root}/sweep_summary.json")
    else:
        print("[sweep] no runs completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())

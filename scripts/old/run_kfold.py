#!/usr/bin/env python3
"""
Orchestrate K-fold cross-validation training + evaluation.

Splits all phantoms in --data-root deterministically (seeded shuffle) into
N equal-ish folds. For each fold:
  1. Holds out 1 fold as TEST (~11 phantoms when N=5).
  2. Splits the rest into train + val (val_frac of remainder, default ~10%).
  3. Writes per-fold config to results/kfold/<exp_tag>/fold{i}/config.yaml
  4. Trains via torchrun + train.py
  5. Evaluates on test set via evaluate.py
After all folds: aggregates metrics across folds (mean ± std) into
results/kfold/<exp_tag>/aggregate.json.

Usage:
    python scripts/run_kfold.py --base-config configs/exp3_lpips_alex.yaml \
        --num-folds 5 --gpus 4

The base config must already enable real-phantom mode under data.real and
provide data_root. Phantom lists in the base config are IGNORED — this
script regenerates them per fold.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import discover_phantoms  # noqa: E402
from src.utils import dump_json, load_config, save_config  # noqa: E402


def split_kfold(phantoms: List[str], num_folds: int,
                seed: int) -> List[List[str]]:
    """Deterministic shuffle, then split into N roughly-equal contiguous chunks."""
    rng = np.random.default_rng(seed)
    order = list(phantoms)
    rng.shuffle(order)
    folds: List[List[str]] = [[] for _ in range(num_folds)]
    for i, ph in enumerate(order):
        folds[i % num_folds].append(ph)
    return folds


def split_train_val(remaining: List[str], val_count: int,
                    seed: int) -> tuple[List[str], List[str]]:
    """From the non-test phantoms, carve `val_count` for validation."""
    rng = np.random.default_rng(seed)
    pool = list(remaining)
    rng.shuffle(pool)
    val = pool[:val_count]
    train = pool[val_count:]
    return train, val


def build_fold_config(base_cfg: dict, train_phantoms: List[str],
                      val_phantoms: List[str], test_phantoms: List[str],
                      data_root: str, exp_tag: str, fold_idx: int) -> dict:
    cfg = json.loads(json.dumps(base_cfg))  # deep copy via json
    cfg["exp_name"] = f"{exp_tag}/fold{fold_idx}"
    cfg.setdefault("data", {})
    cfg["data"].setdefault("real", {})
    cfg["data"]["real"]["enabled"] = True
    cfg["data"]["real"]["data_root"] = data_root
    cfg["data"]["real"]["train_phantoms"] = train_phantoms
    cfg["data"]["real"]["val_phantoms"] = val_phantoms
    cfg["data"]["real"]["test_phantoms"] = test_phantoms
    return cfg


def run_subprocess(cmd: List[str], log_path: Path) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
    print(f"[run_kfold] {' '.join(cmd[:2])}... exited {proc.returncode}, log={log_path}")
    return proc.returncode


def aggregate_folds(fold_metrics: List[dict]) -> Dict[str, Dict[str, float]]:
    """Across folds, compute mean ± std of each test-set aggregate metric."""
    keys = set()
    for fm in fold_metrics:
        m = fm.get("metrics", {})
        keys |= set(m.keys())
    agg: Dict[str, Dict[str, float]] = {}
    for k in sorted(keys):
        means = []
        for fm in fold_metrics:
            v = fm.get("metrics", {}).get(k, {}).get("mean")
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                means.append(v)
        if not means:
            agg[k] = {"mean": float("nan"), "std": float("nan"), "num_folds": 0}
        else:
            arr = np.array(means, dtype=np.float64)
            agg[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "num_folds": int(arr.size),
            }
    return agg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path,
                        default=Path("/Volumes/Molloilab/Yishu/BasisSimulator_ge_results"))
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--val-count", type=int, default=4,
                        help="Val phantoms carved out of non-test pool per fold")
    parser.add_argument("--gpus", type=int, default=4,
                        help="Number of GPUs to use (1 = no DDP)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", type=str, default=None,
                        help="Subdir name under results/kfold/. "
                             "Defaults to base config exp_name.")
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--start-fold", type=int, default=0,
                        help="Skip folds before this index (resume support)")
    parser.add_argument("--end-fold", type=int, default=None,
                        help="Stop before this index (exclusive)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training step (reuse existing checkpoints)")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip evaluation step")
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    exp_tag = args.exp_tag or base_cfg["exp_name"]

    phantoms = discover_phantoms(args.data_root)
    if len(phantoms) == 0:
        print(f"[run_kfold] no phantoms found under {args.data_root}")
        return 1
    print(f"[run_kfold] {len(phantoms)} phantoms discovered")

    folds = split_kfold(phantoms, args.num_folds, seed=args.seed)
    print(f"[run_kfold] split into {args.num_folds} folds: "
          f"sizes={[len(f) for f in folds]}")

    kfold_root = args.results_root / "kfold" / exp_tag
    kfold_root.mkdir(parents=True, exist_ok=True)

    end_fold = args.end_fold if args.end_fold is not None else args.num_folds

    fold_metrics: List[dict] = []
    for i in range(args.num_folds):
        if i < args.start_fold or i >= end_fold:
            # still try to read existing metrics for aggregation
            existing = (kfold_root / f"fold{i}" / "metrics_test.json")
            if existing.is_file():
                fold_metrics.append(load_config(existing))
            continue

        test_phantoms = folds[i]
        remaining = [p for j, fold in enumerate(folds) if j != i for p in fold]
        train_phantoms, val_phantoms = split_train_val(
            remaining, val_count=args.val_count, seed=args.seed + i
        )

        fold_dir = kfold_root / f"fold{i}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_cfg = build_fold_config(
            base_cfg, train_phantoms, val_phantoms, test_phantoms,
            data_root=str(args.data_root), exp_tag=exp_tag, fold_idx=i,
        )
        cfg_path = fold_dir / "config.yaml"
        save_config(fold_cfg, cfg_path)

        manifest = {
            "fold_idx": i,
            "test_phantoms": test_phantoms,
            "val_phantoms": val_phantoms,
            "train_phantoms": train_phantoms,
            "num_train": len(train_phantoms),
            "num_val": len(val_phantoms),
            "num_test": len(test_phantoms),
        }
        dump_json(fold_dir / "split_manifest.json", manifest)
        print(f"\n[run_kfold] === fold {i}: "
              f"train={len(train_phantoms)} val={len(val_phantoms)} "
              f"test={len(test_phantoms)} ===")

        results_root = args.results_root
        exp_result_dir = results_root / fold_cfg["exp_name"]

        # ---- TRAIN ----
        if not args.skip_train:
            if args.gpus > 1:
                cmd = [
                    "torchrun", "--standalone",
                    f"--nproc_per_node={args.gpus}",
                    "scripts/train.py",
                    "--config", str(cfg_path),
                    "--results-root", str(results_root),
                ]
            else:
                cmd = [
                    sys.executable, "scripts/train.py",
                    "--config", str(cfg_path),
                    "--results-root", str(results_root),
                ]
            rc = run_subprocess(cmd, fold_dir / "logs" / "train.stdout.log")
            if rc != 0:
                print(f"[run_kfold] train failed for fold {i}, aborting")
                return rc

        # ---- EVAL ----
        if not args.skip_eval:
            cmd = [
                sys.executable, "scripts/evaluate.py",
                "--exp-dir", str(exp_result_dir),
                "--which", "test",
            ]
            rc = run_subprocess(cmd, fold_dir / "logs" / "eval.stdout.log")
            if rc != 0:
                print(f"[run_kfold] eval failed for fold {i}, aborting")
                return rc

        # copy metrics into fold_dir for aggregation (or symlink)
        src_metrics = exp_result_dir / "metrics_test.json"
        if src_metrics.is_file():
            dst = fold_dir / "metrics_test.json"
            dst.write_text(src_metrics.read_text())
            fold_metrics.append(load_config(dst))

    # ---- AGGREGATE ----
    if fold_metrics:
        agg = aggregate_folds(fold_metrics)
        out = {
            "exp_tag": exp_tag,
            "num_folds_completed": len(fold_metrics),
            "aggregate": agg,
        }
        dump_json(kfold_root / "aggregate.json", out)
        print(f"\n[run_kfold] aggregate ({len(fold_metrics)} folds):")
        for k, s in agg.items():
            print(f"  {k:<20s} = {s['mean']:.6f} ± {s['std']:.6f}  (n={s['num_folds']})")
    else:
        print("[run_kfold] no fold metrics collected")
    return 0


if __name__ == "__main__":
    sys.exit(main())

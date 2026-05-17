#!/usr/bin/env python3
"""
Beta-sweep helper for 3D-GECCU-net.

Trains the same model multiple times with different `beta_xy` values to find
the best one. Reuses the parallel slot scheduler from run_mccv.py so several
betas train concurrently across GPUs.

Each beta value:
  - inherits the base config
  - overrides model.beta_xy
  - uses ONE deterministic train/val/test split (the first MCCV round, seed=42)
  - trains for N epochs (default 30) — or via Hyperband schedule if enabled
  - reports best val loss

After the screen finishes, this script:
  - prints a comparison table
  - plots val_loss vs epoch curves to compare.png
  - writes summary.json with the winner

You then update configs/exp3_lpips_alex.yaml's beta_xy to the winner and
launch run_mccv.py for the full 11-round MCCV. With --hyperband, the winner's
final checkpoint already covers the full target epoch count, so the
"continue training" step can `--resume` from it.

Naive usage (all betas to completion):
    CUDA_VISIBLE_DEVICES=2,3,4 \\
    python scripts/screen_beta.py \\
        --base-config configs/exp3_lpips_alex.yaml \\
        --betas 1 4 9 16 25 \\
        --gpus 2 3 4 --slots-per-gpu 2 \\
        --epochs 30

Hyperband usage (early-stop bad betas, ~40% cheaper):
    python scripts/screen_beta.py \\
        --base-config configs/exp3_lpips_alex.yaml \\
        --betas 1 4 9 16 25 \\
        --gpus 2 3 4 --slots-per-gpu 2 \\
        --hyperband \\
        --hyperband-stages 10,20,30 \\
        --hyperband-keep 3,1
    # Stage 1: all 5 betas → 10 epochs
    # Stage 2: top 3 (by best val) resume → 20 epochs
    # Stage 3: top 1 resumes → 30 epochs + eval on test
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import discover_phantoms                          # noqa: E402
from src.utils import dump_json, load_config, save_config           # noqa: E402

# Reuse the slot scheduler we wrote in run_mccv
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("run_mccv",
                                     PROJECT_ROOT / "scripts" / "run_mccv.py")
_mccv = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mccv)
launch_round_async = _mccv.launch_round_async
parallel_dispatch = _mccv.parallel_dispatch
sample_mccv_rounds = _mccv.sample_mccv_rounds
split_train_val = _mccv.split_train_val


# ---------------------------------------------------------------------------
# Hyperband-friendly launcher: train.py only (no eval), supports resume +
# --max-epochs override, appends to log so multi-stage history is preserved.
# ---------------------------------------------------------------------------
def launch_train_async(cfg_path: Path, exp_result_dir: Path,
                       results_root: Path, gpu_id: int,
                       log_path: Path,
                       resume_ckpt: Optional[Path] = None,
                       max_epochs: Optional[int] = None,
                       do_eval: bool = False,
                       stride_factor: float = 1.0,
                       save_predictions: str = "none"):
    """Launch train.py (and optionally evaluate.py) on a single GPU.

    Differences vs run_mccv.launch_round_async:
      - resume_ckpt: pass --resume <path> to train.py
      - max_epochs:  pass --max-epochs <N> to train.py (overrides cfg's num_epochs)
      - do_eval:     only chain evaluate.py when True (final Hyperband stage)
      - log_path:    opened in append mode so multi-stage logs accumulate
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a")

    train_parts = [
        f"{sys.executable} scripts/train.py",
        f"--config {cfg_path}",
        f"--results-root {results_root}",
    ]
    if resume_ckpt is not None:
        train_parts.append(f"--resume {resume_ckpt}")
    if max_epochs is not None:
        train_parts.append(f"--max-epochs {max_epochs}")
    train_cmd = " ".join(train_parts)

    if do_eval:
        eval_cmd = (
            f"{sys.executable} scripts/evaluate.py "
            f"--exp-dir {exp_result_dir} --which test "
            f"--stride-factor {stride_factor} "
            f"--save-predictions {save_predictions}"
        )
        full_cmd = f"{train_cmd} && {eval_cmd}"
    else:
        full_cmd = train_cmd

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_DEVICE_ORDER"] = env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    proc = subprocess.Popen(
        full_cmd, shell=True, env=env,
        stdout=log_file, stderr=subprocess.STDOUT,
    )
    return proc, log_file


def build_beta_config(base_cfg: dict, beta: float, train_phantoms, val_phantoms,
                      test_phantoms, data_root: str, exp_tag: str,
                      epochs: int) -> dict:
    """Clone base config, override beta and shorten training."""
    cfg = json.loads(json.dumps(base_cfg))
    cfg["exp_name"] = f"{exp_tag}/beta_{beta:g}"
    cfg["model"]["beta_xy"] = float(beta)
    cfg["training"]["num_epochs"] = int(epochs)
    cfg["training"]["early_stop_patience"] = 0  # no early stop in screening
    cfg.setdefault("data", {}).setdefault("real", {})
    cfg["data"]["real"]["enabled"] = True
    cfg["data"]["real"]["data_root"] = data_root
    cfg["data"]["real"]["train_phantoms"] = list(train_phantoms)
    cfg["data"]["real"]["val_phantoms"] = list(val_phantoms)
    cfg["data"]["real"]["test_phantoms"] = list(test_phantoms)
    return cfg


def read_train_log(log_path: Path) -> List[dict]:
    """Read a JSONL train log into a list of records."""
    if not log_path.is_file():
        return []
    out = []
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def collect_beta_results(beta: float, exp_dir: Path) -> Dict:
    """Read final val metrics and best-val from a beta run."""
    train_log = read_train_log(exp_dir / "logs" / "train_log.jsonl")
    if not train_log:
        return {"beta": beta, "status": "failed", "best_val": None,
                "val_curve": []}
    # val total per epoch (skip None)
    val_curve = [(r["epoch"], r["val"]["total"])
                 for r in train_log if r.get("val") is not None]
    best_val = min(v for _e, v in val_curve) if val_curve else None
    return {
        "beta": beta,
        "status": "ok",
        "best_val": best_val,
        "epochs_run": len(train_log),
        "val_curve": val_curve,
    }


def plot_compare(results: List[Dict], out_path: Path) -> None:
    """Plot val_loss curves for all betas to a single figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    for r in sorted(results, key=lambda x: x["beta"]):
        if r["status"] != "ok" or not r["val_curve"]:
            continue
        xs = [e for e, _ in r["val_curve"]]
        ys = [v for _, v in r["val_curve"]]
        ax.plot(xs, ys, marker="o", markersize=3,
                label=f"β={r['beta']:g}  best={r['best_val']:.4f}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (total)")
    ax.set_title("β sweep — val loss vs epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _parse_int_csv(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def run_hyperband(args, beta_dirs: Dict[float, Path],
                  beta_configs: Dict[float, Path],
                  beta_exp_dirs: Dict[float, Path],
                  slot_pool: List) -> List[float]:
    """Staged Hyperband / Successive-Halving over the beta sweep.

    Behavior:
      stage 0:  all betas  -> train to stages[0] cumulative epochs
      stage k:  top keeps[k-1]  -> RESUME, train to stages[k] cumulative epochs
      final:    1 survivor; chains evaluate.py on test set

    Returns the surviving betas (in order of best -> worst at the last
    completed stage).
    """
    stages = _parse_int_csv(args.hyperband_stages)
    keeps = _parse_int_csv(args.hyperband_keep)
    if len(keeps) != len(stages) - 1:
        raise ValueError(
            f"--hyperband-keep needs {len(stages) - 1} entries (stages-1), "
            f"got {len(keeps)}"
        )
    if any(k <= 0 for k in keeps) or any(s <= 0 for s in stages):
        raise ValueError("hyperband-stages / -keep must be positive")
    if list(stages) != sorted(stages) or any(
            stages[i] <= stages[i - 1] for i in range(1, len(stages))):
        raise ValueError("hyperband-stages must be strictly increasing")
    if any(keeps[i] >= (keeps[i - 1] if i > 0 else len(args.betas))
           for i in range(len(keeps))):
        raise ValueError("hyperband-keep must strictly decrease")

    print(f"\n[Hyperband] schedule: stages={stages} keep={keeps} "
          f"(start={len(args.betas)} betas)")

    surviving = list(args.betas)
    for stage_idx, target_epochs in enumerate(stages):
        is_final = (stage_idx == len(stages) - 1)
        print(f"\n[Hyperband] === Stage {stage_idx + 1}/{len(stages)} ===")
        print(f"[Hyperband] {len(surviving)} survivors → train to "
              f"epoch {target_epochs}"
              f"{'  (FINAL: chains evaluate.py)' if is_final else ''}")
        print(f"[Hyperband] survivors: {surviving}")

        tasks = []
        for i, beta in enumerate(surviving):
            beta_dir = beta_dirs[beta]
            cfg_path = beta_configs[beta]
            exp_result_dir = beta_exp_dirs[beta]
            log_path = beta_dir / "train_eval.stdout.log"

            resume_ckpt: Optional[Path] = None
            if stage_idx > 0:
                resume_ckpt = exp_result_dir / "checkpoints" / "last_model.pth"
                if not resume_ckpt.is_file():
                    print(f"  [Hyperband] WARN: no checkpoint at {resume_ckpt} "
                          f"for β={beta}, skipping")
                    continue

            def make_launch(cfg_path=cfg_path, exp_result_dir=exp_result_dir,
                            log_path=log_path, resume_ckpt=resume_ckpt,
                            target_epochs=target_epochs, is_final=is_final):
                def _launch(gpu_id):
                    return launch_train_async(
                        cfg_path=cfg_path, exp_result_dir=exp_result_dir,
                        results_root=args.results_root, gpu_id=gpu_id,
                        log_path=log_path,
                        resume_ckpt=resume_ckpt,
                        max_epochs=target_epochs,
                        do_eval=is_final,
                        stride_factor=args.stride_factor,
                        save_predictions=args.save_predictions,
                    )
                return _launch

            def make_complete(beta=beta, stage_idx=stage_idx):
                def _complete(round_idx, returncode):
                    status = "OK" if returncode == 0 else f"FAIL rc={returncode}"
                    print(f"  [Hyperband] β={beta} stage {stage_idx + 1} {status}")
                return _complete

            tasks.append({
                "round_idx": i,
                "launch_fn": make_launch(),
                "on_complete": make_complete(),
            })

        if not tasks:
            print("[Hyperband] no runnable tasks at this stage, aborting")
            return surviving

        parallel_dispatch(tasks, slot_pool, poll_interval=args.poll_interval)

        # Cull (skip after final stage)
        if not is_final:
            n_keep = keeps[stage_idx]
            scored = []
            for beta in surviving:
                rec = collect_beta_results(beta, beta_exp_dirs[beta])
                if rec.get("best_val") is None:
                    print(f"  [Hyperband] β={beta} has no val data → drop")
                    continue
                scored.append((rec["best_val"], beta))
            scored.sort()
            new_surviving = [b for _, b in scored[:n_keep]]
            dropped = [b for _, b in scored[n_keep:]]
            print(f"\n[Hyperband] after stage {stage_idx + 1}: "
                  f"keep top {n_keep} {new_surviving}, drop {dropped}")
            surviving = new_surviving

    return surviving


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override data.real.data_root in base config")
    parser.add_argument("--betas", type=float, nargs="+",
                        default=[1.0, 4.0, 9.0, 16.0, 25.0],
                        help="β values to scan (default 1 4 9 16 25)")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Epochs per β run (default 30). "
                             "Ignored when --hyperband is set.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Same seed used to pick the train/val/test split. "
                             "Identical across betas so they see the same data.")
    parser.add_argument("--test-size", type=int, default=5)
    parser.add_argument("--val-size", type=int, default=5)
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3, 4],
                        help="GPU IDs to use (default 2 3 4)")
    parser.add_argument("--slots-per-gpu", type=int, default=2)
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--exp-tag", type=str, default="screen_beta",
                        help="Subdir under results/ to write into")
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--save-predictions", type=str, default="none",
                        choices=["none", "light", "full"],
                        help="Beta screening usually doesn't need previews — "
                             "default 'none' saves time")
    parser.add_argument("--stride-factor", type=float, default=1.0)
    parser.add_argument("--hyperband", action="store_true",
                        help="Use Hyperband / Successive-Halving schedule. "
                             "Short-trains all betas, culls bad ones, gives "
                             "compute to survivors. Final winner is fully "
                             "trained AND evaluated on test set.")
    parser.add_argument("--hyperband-stages", type=str, default="10,20,30",
                        help="Cumulative epoch count after each stage, "
                             "comma-separated. Default: 10,20,30.")
    parser.add_argument("--hyperband-keep", type=str, default="3,1",
                        help="# survivors AFTER each non-final stage, "
                             "comma-separated. Length must equal "
                             "len(stages)-1. Default: 3,1.")
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    data_root = (str(args.data_root) if args.data_root is not None
                 else base_cfg["data"]["real"]["data_root"])

    phantoms = discover_phantoms(data_root)
    if len(phantoms) == 0:
        print(f"[screen_beta] no phantoms found under {data_root}")
        return 1
    print(f"[screen_beta] {len(phantoms)} phantoms discovered")

    # Use the FIRST round of MCCV split (deterministic) for all betas → fair
    test_rounds = sample_mccv_rounds(
        phantoms, num_rounds=1, test_size=args.test_size,
        max_overlap=args.test_size, seed=args.seed,
    )
    test_phantoms = test_rounds[0]
    train_phantoms, val_phantoms = split_train_val(
        phantoms, test_phantoms, val_size=args.val_size,
        seed=args.seed + 1000,
    )
    print(f"[screen_beta] split: train={len(train_phantoms)} "
          f"val={len(val_phantoms)} test={len(test_phantoms)}")
    print(f"  test phantoms: {test_phantoms}")
    print(f"  val   phantoms: {val_phantoms}")
    print(f"  betas to scan: {args.betas}")
    if args.hyperband:
        print(f"  hyperband stages: {args.hyperband_stages} "
              f"keep: {args.hyperband_keep}")
    else:
        print(f"  epochs: {args.epochs}")

    screen_root = args.results_root / args.exp_tag
    screen_root.mkdir(parents=True, exist_ok=True)

    # Per-beta config num_epochs: in Hyperband mode it must be at least the
    # final stage target (train.py won't run past cfg's num_epochs even if
    # --max-epochs is bigger? Actually it does: max_epochs overrides cfg).
    # We still set num_epochs to a sensible ceiling.
    if args.hyperband:
        max_stage = max(_parse_int_csv(args.hyperband_stages))
        cfg_epochs = max_stage
    else:
        cfg_epochs = args.epochs

    # Build per-beta configs
    beta_dirs: Dict[float, Path] = {}
    beta_configs: Dict[float, Path] = {}
    beta_exp_dirs: Dict[float, Path] = {}
    for beta in args.betas:
        beta_dir = screen_root / f"beta_{beta:g}"
        beta_dir.mkdir(parents=True, exist_ok=True)
        cfg = build_beta_config(
            base_cfg, beta, train_phantoms, val_phantoms, test_phantoms,
            data_root=data_root, exp_tag=args.exp_tag, epochs=cfg_epochs,
        )
        cfg_path = beta_dir / "config.yaml"
        save_config(cfg, cfg_path)
        beta_dirs[beta] = beta_dir
        beta_configs[beta] = cfg_path
        beta_exp_dirs[beta] = args.results_root / cfg["exp_name"]

    # Build slot pool
    slot_pool = [(g, s) for g in args.gpus for s in range(args.slots_per_gpu)]
    print(f"[screen_beta] {len(args.betas)} betas, "
          f"{len(slot_pool)} slots ({slot_pool})")

    if args.hyperband:
        run_hyperband(args, beta_dirs, beta_configs, beta_exp_dirs, slot_pool)
    else:
        # Legacy: train every beta to completion in parallel (no early stop).
        tasks: List[dict] = []
        for i, beta in enumerate(args.betas):
            beta_dir = beta_dirs[beta]
            cfg_path = beta_configs[beta]
            exp_result_dir = beta_exp_dirs[beta]
            log_path = beta_dir / "train_eval.stdout.log"

            def make_launch(cfg_path=cfg_path, exp_result_dir=exp_result_dir,
                            log_path=log_path):
                def _launch(gpu_id):
                    return launch_round_async(
                        cfg_path=cfg_path, exp_result_dir=exp_result_dir,
                        results_root=args.results_root, gpu_id=gpu_id,
                        stride_factor=args.stride_factor,
                        save_predictions=args.save_predictions,
                        log_path=log_path,
                    )
                return _launch

            def make_complete(beta=beta, exp_result_dir=exp_result_dir):
                def _complete(round_idx, returncode):
                    if returncode != 0:
                        print(f"  [screen_beta] β={beta} FAILED rc={returncode}")
                    else:
                        print(f"  [screen_beta] β={beta} done")
                return _complete

            tasks.append({
                "round_idx": i,
                "launch_fn": make_launch(),
                "on_complete": make_complete(),
            })

        parallel_dispatch(tasks, slot_pool, poll_interval=args.poll_interval)

    # Collect & report
    results: List[Dict] = []
    for beta in args.betas:
        rec = collect_beta_results(beta, beta_exp_dirs[beta])
        results.append(rec)

    # Sort by best_val ascending
    valid = [r for r in results if r["status"] == "ok" and r["best_val"] is not None]
    valid.sort(key=lambda r: r["best_val"])

    print("\n" + "=" * 70)
    print(f"  β SWEEP SUMMARY  ({len(valid)}/{len(args.betas)} succeeded)")
    print("=" * 70)
    print(f"  {'rank':<5s} {'β':<8s} {'best val_loss':<15s} {'epochs':<8s}")
    for rank, r in enumerate(valid):
        print(f"  {rank+1:<5d} {r['beta']:<8g} {r['best_val']:<15.5f} {r['epochs_run']:<8d}")
    for r in results:
        if r["status"] != "ok":
            print(f"  -    {r['beta']:<8g} FAILED")

    if valid:
        winner = valid[0]
        print(f"\n  ⭐ WINNER: β = {winner['beta']:g} (val_loss = {winner['best_val']:.5f})")
        print(f"     Update configs/exp3_lpips_alex.yaml: "
              f"  model.beta_xy: {winner['beta']:g}")

    # Plot comparison
    try:
        plot_compare(results, screen_root / "compare.png")
        print(f"\n  comparison plot → {screen_root}/compare.png")
    except Exception as e:
        print(f"\n  [screen_beta] plot failed: {e}")

    # Dump summary
    summary_extra = {}
    if args.hyperband:
        summary_extra = {
            "mode": "hyperband",
            "hyperband_stages": _parse_int_csv(args.hyperband_stages),
            "hyperband_keep": _parse_int_csv(args.hyperband_keep),
        }
    else:
        summary_extra = {"mode": "naive", "epochs": args.epochs}
    dump_json(screen_root / "summary.json", {
        "betas_tested": args.betas,
        "test_phantoms": test_phantoms,
        "val_phantoms": val_phantoms,
        "results": results,
        "winner": valid[0]["beta"] if valid else None,
        "ranking": [r["beta"] for r in valid],
        **summary_extra,
    })
    print(f"  summary → {screen_root}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

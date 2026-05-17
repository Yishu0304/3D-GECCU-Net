#!/usr/bin/env python3
"""
5.3 Sweep round: per-material LPIPS + per-channel perc weights.

Two modes:

1. DRY-RUN (--dry-run-epochs N): runs 4 configs in parallel for only N epochs
   each (no MCCV rounds, all share split #0). Used to measure the actual
   raw value of perc_water/perc_calcium/perc_iodine, then retune lambda_1
   before launching the full MCCV sweep.

2. FULL (default): same Phase 1 + auto Phase 2 structure as run_5_2_sweep.py.
     Phase 1 = 6 parallel jobs:
        5.3_sweep01..03 / round00  (single-round ablations)
        5.3_sweep04   / round00, round01, round02  (MCCV)
     Phase 2 = 5.3_sweep04 / round03 .. round10  (8 more MCCV rounds)

Usage on the GPU server:
    cd ~/3D-GECCU-Net
    tmux new -s sweep53

    # DRY-RUN first (recommended): 4 configs x 5 epochs each ~ 2.5h
    CUDA_VISIBLE_DEVICES=2,3,4 \\
        python scripts/run_5_3_sweep.py --gpus 2 3 4 --slots-per-gpu 2 \\
            --dry-run-epochs 5

    # After analyzing dry-run logs (per-material perc raw values), tune
    # lambda_1 in configs/5.3_sweep0?.yaml, then run full:
    CUDA_VISIBLE_DEVICES=2,3,4 \\
        python scripts/run_5_3_sweep.py --gpus 2 3 4 --slots-per-gpu 2

    # Ctrl-B D to detach.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import discover_phantoms                # noqa: E402
from src.utils import dump_json, load_config, save_config  # noqa: E402
from scripts.run_mccv import (                            # noqa: E402
    sample_mccv_rounds, split_train_val,
    launch_round_async, parallel_dispatch,
    aggregate_all_rounds, _on_round_complete,
)


C1_NAME = "5.3_sweep01"
C2_NAME = "5.3_sweep02"
C3_NAME = "5.3_sweep03"
C4_NAME = "5.3_sweep04"
SINGLE_ROUND_CONFIGS = (C1_NAME, C2_NAME, C3_NAME)
MCCV_CONFIG = C4_NAME
PHASE1_MCCV_ROUNDS = 3   # rounds 00, 01, 02 of C4 in Phase 1


# ---------------------------------------------------------------------------
# Per-round config building
# ---------------------------------------------------------------------------
def build_round_config(base_cfg: dict, train_phantoms: List[str],
                       val_phantoms: List[str], test_phantoms: List[str],
                       data_root: str, exp_tag: str, round_idx: int,
                       max_epochs_override: int = None) -> dict:
    cfg = json.loads(json.dumps(base_cfg))   # deep copy
    cfg["exp_name"] = f"{exp_tag}/round{round_idx:02d}"
    cfg.setdefault("data", {})
    cfg["data"].setdefault("real", {})
    cfg["data"]["real"]["enabled"] = True
    cfg["data"]["real"]["data_root"] = data_root
    cfg["data"]["real"]["train_phantoms"] = train_phantoms
    cfg["data"]["real"]["val_phantoms"] = val_phantoms
    cfg["data"]["real"]["test_phantoms"] = test_phantoms
    if max_epochs_override is not None:
        cfg.setdefault("training", {})
        cfg["training"]["num_epochs"] = int(max_epochs_override)
        # Disable early stop in dry-run (patience=15 won't fire in 5 epochs
        # anyway, but make it explicit so dry-run always runs full N epochs).
        cfg["training"]["early_stop_patience"] = 999
    return cfg


def materialize_round(base_cfg: dict, exp_tag: str, round_idx: int,
                      train_p: List[str], val_p: List[str], test_p: List[str],
                      data_root: str, results_root: Path,
                      max_epochs_override: int = None) -> Dict:
    """Write per-round config + manifest, return dict of paths."""
    cfg = build_round_config(base_cfg, train_p, val_p, test_p,
                             data_root, exp_tag, round_idx,
                             max_epochs_override=max_epochs_override)
    mccv_root = results_root / "mccv" / exp_tag
    round_dir = mccv_root / f"round{round_idx:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = round_dir / "config.yaml"
    save_config(cfg, cfg_path)

    manifest = {
        "round_idx": round_idx,
        "exp_tag": exp_tag,
        "test_phantoms": test_p,
        "val_phantoms": val_p,
        "train_phantoms": train_p,
        "num_train": len(train_p),
        "num_val": len(val_p),
        "num_test": len(test_p),
    }
    dump_json(round_dir / "split_manifest.json", manifest)

    exp_result_dir = results_root / cfg["exp_name"]
    exp_result_dir.mkdir(parents=True, exist_ok=True)

    return {
        "label": f"{exp_tag}/round{round_idx:02d}",
        "exp_tag": exp_tag,
        "round_idx": round_idx,
        "cfg_path": cfg_path,
        "round_dir": round_dir,
        "exp_result_dir": exp_result_dir,
        "mccv_root": mccv_root,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Build dispatcher tasks
# ---------------------------------------------------------------------------
def make_phase_tasks(jobs: List[Dict], args, c4_completed_rounds: List[dict],
                     c4_all_rounds_jsonl: Path) -> List[dict]:
    tasks = []
    for task_idx, job in enumerate(jobs):
        log_path = job["round_dir"] / "logs" / "train_eval.stdout.log"

        def make_launch(cfg_path=job["cfg_path"],
                        exp_result_dir=job["exp_result_dir"],
                        log_path=log_path, label=job["label"]):
            def _launch(gpu_id):
                print(f"  [5.3] launching {label} on GPU {gpu_id}", flush=True)
                return launch_round_async(
                    cfg_path=cfg_path, exp_result_dir=exp_result_dir,
                    results_root=args.results_root, gpu_id=gpu_id,
                    stride_factor=args.stride_factor,
                    save_predictions=args.save_predictions,
                    log_path=log_path,
                )
            return _launch

        def make_complete(job=job):
            def _complete(_idx, returncode):
                if returncode != 0:
                    print(f"[5.3] FAIL {job['label']} (rc={returncode}); "
                          f"see {job['round_dir']}/logs/", flush=True)
                    return
                if job["exp_tag"] == MCCV_CONFIG:
                    _on_round_complete(
                        job["round_idx"], returncode,
                        job["round_dir"], job["exp_result_dir"],
                        job["manifest"], args.num_mccv_rounds,
                        c4_completed_rounds, c4_all_rounds_jsonl,
                    )
                else:
                    src_mtest = job["exp_result_dir"] / "metrics_test.json"
                    if src_mtest.is_file():
                        (job["round_dir"] / "metrics_test.json").write_text(
                            src_mtest.read_text()
                        )
                        print(f"[5.3] OK {job['label']} -> "
                              f"{job['round_dir']}/metrics_test.json", flush=True)
                    else:
                        print(f"[5.3] OK {job['label']} (metrics_test.json missing)",
                              flush=True)
            return _complete

        tasks.append({
            "round_idx": task_idx,
            "launch_fn": make_launch(),
            "on_complete": make_complete(),
        })
    return tasks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c1", type=Path,
                        default=PROJECT_ROOT / "configs/5.3_sweep01.yaml")
    parser.add_argument("--c2", type=Path,
                        default=PROJECT_ROOT / "configs/5.3_sweep02.yaml")
    parser.add_argument("--c3", type=Path,
                        default=PROJECT_ROOT / "configs/5.3_sweep03.yaml")
    parser.add_argument("--c4", type=Path,
                        default=PROJECT_ROOT / "configs/5.3_sweep04.yaml")
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--slots-per-gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-mccv-rounds", type=int, default=11)
    parser.add_argument("--test-size", type=int, default=5)
    parser.add_argument("--val-size", type=int, default=5)
    parser.add_argument("--max-overlap", type=int, default=2)
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--stride-factor", type=float, default=1.0)
    parser.add_argument("--save-predictions", type=str, default="light",
                        choices=["none", "light", "full"])
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--phase-1-only", action="store_true",
                        help="Run only Phase 1 (no auto-chain to Phase 2)")
    parser.add_argument("--phase-2-only", action="store_true",
                        help="Skip Phase 1; resume Phase 2")
    parser.add_argument("--dry-run-epochs", type=int, default=None,
                        help="DRY-RUN MODE: train each of the 4 configs for "
                             "N epochs (no MCCV rounds, no auto-chain). "
                             "Used to measure per-material perc raw values "
                             "and retune lambda_1 before full sweep.")
    args = parser.parse_args()

    # ---- Load all 4 configs ----
    cfgs: Dict[str, dict] = {}
    for name, path in ((C1_NAME, args.c1), (C2_NAME, args.c2),
                       (C3_NAME, args.c3), (C4_NAME, args.c4)):
        if not path.is_file():
            print(f"[5.3] ERROR: config not found: {path}")
            return 1
        cfgs[name] = load_config(path)

    base_cfg = cfgs[C1_NAME]
    data_root = (str(args.data_root) if args.data_root is not None
                 else base_cfg["data"]["real"]["data_root"])

    # ---- Discover phantoms + sample MCCV splits ----
    phantoms = discover_phantoms(data_root)
    if len(phantoms) == 0:
        print(f"[5.3] no phantoms found under {data_root}")
        return 1
    print(f"[5.3] {len(phantoms)} phantoms discovered under {data_root}")

    # In dry-run mode we only need split #0
    n_splits_needed = 1 if args.dry_run_epochs else args.num_mccv_rounds
    test_rounds = sample_mccv_rounds(
        phantoms,
        num_rounds=n_splits_needed,
        test_size=args.test_size,
        max_overlap=args.max_overlap,
        seed=args.seed,
    )
    print(f"\n[5.3] sampled {n_splits_needed} MCCV split(s) (seed={args.seed})")
    for r, ts in enumerate(test_rounds):
        print(f"  round{r:02d}: {ts}")

    splits: List[Tuple[List[str], List[str], List[str]]] = []
    for r in range(n_splits_needed):
        test_p = test_rounds[r]
        train_p, val_p = split_train_val(
            phantoms, test_p, val_size=args.val_size,
            seed=args.seed + 1000 + r,
        )
        splits.append((train_p, val_p, test_p))

    # ---- Slot pool ----
    gpus = list(args.gpus)
    slots_per_gpu = int(args.slots_per_gpu)
    slot_pool = [(g, s) for g in gpus for s in range(slots_per_gpu)]
    print(f"\n[5.3] slot pool: GPUs={gpus}, slots/GPU={slots_per_gpu}, "
          f"total={len(slot_pool)} slots")

    # ──────────────────────────────────────────────────────────────────
    # DRY-RUN MODE: 4 configs x N epochs, no MCCV
    # ──────────────────────────────────────────────────────────────────
    if args.dry_run_epochs:
        print(f"\n{'=' * 72}")
        print(f"  DRY-RUN MODE — 4 configs x {args.dry_run_epochs} epochs each")
        print(f"  (split #0 only, no MCCV, no auto-chain)")
        print(f"{'=' * 72}\n")

        train_p, val_p, test_p = splits[0]
        dry_jobs = []
        for cfg_name in (C1_NAME, C2_NAME, C3_NAME, C4_NAME):
            dry_jobs.append(materialize_round(
                base_cfg=cfgs[cfg_name], exp_tag=cfg_name, round_idx=0,
                train_p=train_p, val_p=val_p, test_p=test_p,
                data_root=data_root, results_root=args.results_root,
                max_epochs_override=args.dry_run_epochs,
            ))

        print(f"[5.3] dry-run queued {len(dry_jobs)} jobs:")
        for job in dry_jobs:
            print(f"  - {job['label']}  (max_epochs={args.dry_run_epochs})")

        # No completed-rounds tracking needed for dry-run
        dry_tasks = make_phase_tasks(
            dry_jobs, args, c4_completed_rounds=[],
            c4_all_rounds_jsonl=Path("/tmp/_unused.jsonl"),
        )
        parallel_dispatch(dry_tasks, slot_pool, poll_interval=args.poll_interval)
        print(f"\n[5.3] DRY-RUN complete.")
        print(f"[5.3] Inspect train_log.jsonl per-material perc values:")
        for name in (C1_NAME, C2_NAME, C3_NAME, C4_NAME):
            print(f"  results/{name}/round00/logs/train_log.jsonl")
        print(f"\n[5.3] Then tune lambda_1 in configs/5.3_sweep0?.yaml and "
              f"re-run without --dry-run-epochs.")
        return 0

    # ──────────────────────────────────────────────────────────────────
    # FULL MODE — same Phase 1 + auto Phase 2 as run_5_2_sweep.py
    # ──────────────────────────────────────────────────────────────────
    c4_mccv_root = args.results_root / "mccv" / MCCV_CONFIG
    c4_mccv_root.mkdir(parents=True, exist_ok=True)
    c4_all_rounds_jsonl = c4_mccv_root / "all_rounds.jsonl"
    c4_completed_rounds: List[dict] = []
    if c4_all_rounds_jsonl.is_file():
        for line in c4_all_rounds_jsonl.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    c4_completed_rounds.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if c4_completed_rounds:
            print(f"[5.3] found {len(c4_completed_rounds)} previously-completed "
                  f"C4 rounds in {c4_all_rounds_jsonl.name}")

    if not args.phase_2_only:
        print(f"\n{'=' * 72}")
        print(f"  PHASE 1 — 6 parallel jobs "
              f"(C1/C2/C3 single-round + C4 rounds 0..{PHASE1_MCCV_ROUNDS - 1})")
        print(f"{'=' * 72}\n")

        phase1_jobs: List[Dict] = []

        train_p, val_p, test_p = splits[0]
        for cfg_name in SINGLE_ROUND_CONFIGS:
            phase1_jobs.append(materialize_round(
                base_cfg=cfgs[cfg_name], exp_tag=cfg_name, round_idx=0,
                train_p=train_p, val_p=val_p, test_p=test_p,
                data_root=data_root, results_root=args.results_root,
            ))

        for r in range(PHASE1_MCCV_ROUNDS):
            train_p, val_p, test_p = splits[r]
            phase1_jobs.append(materialize_round(
                base_cfg=cfgs[MCCV_CONFIG], exp_tag=MCCV_CONFIG, round_idx=r,
                train_p=train_p, val_p=val_p, test_p=test_p,
                data_root=data_root, results_root=args.results_root,
            ))

        print(f"[5.3] Phase 1 queued {len(phase1_jobs)} jobs:")
        for job in phase1_jobs:
            print(f"  - {job['label']}  test={job['manifest']['test_phantoms']}")

        phase1_tasks = make_phase_tasks(
            phase1_jobs, args, c4_completed_rounds, c4_all_rounds_jsonl,
        )
        parallel_dispatch(phase1_tasks, slot_pool,
                          poll_interval=args.poll_interval)
        print(f"\n[5.3] Phase 1 complete.")

    if args.phase_1_only:
        print("[5.3] --phase-1-only set; skipping Phase 2.")
        return 0

    print(f"\n{'=' * 72}")
    print(f"  PHASE 2 — {args.num_mccv_rounds - PHASE1_MCCV_ROUNDS} more "
          f"MCCV rounds of {MCCV_CONFIG}")
    print(f"{'=' * 72}\n")

    phase2_jobs: List[Dict] = []
    for r in range(PHASE1_MCCV_ROUNDS, args.num_mccv_rounds):
        train_p, val_p, test_p = splits[r]
        phase2_jobs.append(materialize_round(
            base_cfg=cfgs[MCCV_CONFIG], exp_tag=MCCV_CONFIG, round_idx=r,
            train_p=train_p, val_p=val_p, test_p=test_p,
            data_root=data_root, results_root=args.results_root,
        ))

    print(f"[5.3] Phase 2 queued {len(phase2_jobs)} jobs:")
    for job in phase2_jobs:
        print(f"  - {job['label']}  test={job['manifest']['test_phantoms']}")

    phase2_tasks = make_phase_tasks(
        phase2_jobs, args, c4_completed_rounds, c4_all_rounds_jsonl,
    )
    parallel_dispatch(phase2_tasks, slot_pool,
                      poll_interval=args.poll_interval)
    print(f"\n[5.3] Phase 2 complete.")

    if c4_completed_rounds:
        agg = aggregate_all_rounds(c4_completed_rounds)
        out = {
            "exp_tag": MCCV_CONFIG,
            "num_rounds_completed": len(c4_completed_rounds),
            "test_size": args.test_size,
            "val_size": args.val_size,
            "max_overlap": args.max_overlap,
            "aggregate": agg,
        }
        dump_json(c4_mccv_root / "aggregate.json", out)
        print(f"\n{'=' * 72}")
        print(f"  FINAL — {MCCV_CONFIG}: {len(c4_completed_rounds)} rounds")
        print(f"{'=' * 72}")
        for k, s in agg.items():
            print(f"  {k:<14s} = {s['mean']:.5f} ± {s['std']:.5f}  "
                  f"(n={s['num_rounds']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

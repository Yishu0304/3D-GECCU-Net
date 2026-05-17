#!/usr/bin/env python3
"""
5.2 Sweep round: re-balanced lambdas + 1 winner with full 11-round MCCV.

Two-phase parallel orchestrator that combines run_sweep.py logic
(many configs / shared split) with run_mccv.py logic (one config /
many MCCV splits) in a single auto-chained schedule.

PHASE 1 — 6 jobs in parallel on the same 6-slot pool:
    5.2_sweep01 / round00   (new lambda only)
    5.2_sweep02 / round00   (new lambda + water L2 a=10)
    5.2_sweep03 / round00   (new lambda + beta_xy=1.5)
    5.2_sweep04 / round00   (combo: water L2 + beta=1.5)  <-- MCCV r0
    5.2_sweep04 / round01   (combo)                        <-- MCCV r1
    5.2_sweep04 / round02   (combo)                        <-- MCCV r2

PHASE 2 — auto-launched after Phase 1 finishes; 8 more jobs of 5.2_sweep04:
    5.2_sweep04 / round03 ... round10                      <-- MCCV r3..r10

Splits are sampled by the same `sample_mccv_rounds(seed=42)` used by
run_mccv.py, so 5.2_sweep01/02/03 (round00) share the IDENTICAL
test/val/train phantoms as 5.2_sweep04/round00.

Output (per round):
    results/<exp_tag>/round<NN>/      train.py outputs (ckpt, train_log, preview)
    results/mccv/<exp_tag>/round<NN>/ config + manifest + mirrored metrics
    results/mccv/5.2_sweep04/all_rounds.jsonl    (Phase 1+2 combined)
    results/mccv/5.2_sweep04/aggregate.json      (final cross-round mean ± std)

Usage on the GPU server:
    cd ~/3D-GECCU-Net  (or wherever the repo lives)
    tmux new -s sweep52
    CUDA_VISIBLE_DEVICES=2,3,4 \\
        python scripts/run_5_2_sweep.py --gpus 2 3 4 --slots-per-gpu 2
    # Ctrl-B D to detach. Re-attach: tmux attach -t sweep52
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


C1_NAME = "5.2_sweep01"
C2_NAME = "5.2_sweep02"
C3_NAME = "5.2_sweep03"
C4_NAME = "5.2_sweep04"
SINGLE_ROUND_CONFIGS = (C1_NAME, C2_NAME, C3_NAME)
MCCV_CONFIG = C4_NAME
PHASE1_MCCV_ROUNDS = 3   # rounds 00, 01, 02 of C4 in Phase 1


# ---------------------------------------------------------------------------
# Per-round config building (same shape as run_mccv.build_round_config)
# ---------------------------------------------------------------------------
def build_round_config(base_cfg: dict, train_phantoms: List[str],
                       val_phantoms: List[str], test_phantoms: List[str],
                       data_root: str, exp_tag: str, round_idx: int) -> dict:
    cfg = json.loads(json.dumps(base_cfg))   # deep copy
    cfg["exp_name"] = f"{exp_tag}/round{round_idx:02d}"
    cfg.setdefault("data", {})
    cfg["data"].setdefault("real", {})
    cfg["data"]["real"]["enabled"] = True
    cfg["data"]["real"]["data_root"] = data_root
    cfg["data"]["real"]["train_phantoms"] = train_phantoms
    cfg["data"]["real"]["val_phantoms"] = val_phantoms
    cfg["data"]["real"]["test_phantoms"] = test_phantoms
    return cfg


def materialize_round(base_cfg: dict, exp_tag: str, round_idx: int,
                      train_p: List[str], val_p: List[str], test_p: List[str],
                      data_root: str, results_root: Path) -> Dict:
    """Write per-round config + manifest, return dict of paths used by launcher."""
    cfg = build_round_config(base_cfg, train_p, val_p, test_p,
                             data_root, exp_tag, round_idx)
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
# Build dispatcher tasks. Uses enumerate-index as task key (parallel_dispatch
# requires unique round_idx for its `running` dict).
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
                print(f"  [5.2] launching {label} on GPU {gpu_id}", flush=True)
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
                    print(f"[5.2] FAIL {job['label']} (rc={returncode}); "
                          f"see {job['round_dir']}/logs/", flush=True)
                    return
                # If this is the C4 (MCCV) config, mirror metrics into
                # round_dir AND append to all_rounds.jsonl + completed list.
                if job["exp_tag"] == MCCV_CONFIG:
                    _on_round_complete(
                        job["round_idx"], returncode,
                        job["round_dir"], job["exp_result_dir"],
                        job["manifest"], args.num_mccv_rounds,
                        c4_completed_rounds, c4_all_rounds_jsonl,
                    )
                else:
                    # Single-round ablation: copy metrics_test.json into round_dir
                    src_mtest = job["exp_result_dir"] / "metrics_test.json"
                    if src_mtest.is_file():
                        (job["round_dir"] / "metrics_test.json").write_text(
                            src_mtest.read_text()
                        )
                        print(f"[5.2] OK {job['label']} -> "
                              f"{job['round_dir']}/metrics_test.json", flush=True)
                    else:
                        print(f"[5.2] OK {job['label']} (metrics_test.json missing)",
                              flush=True)
            return _complete

        tasks.append({
            "round_idx": task_idx,        # unique key for parallel_dispatch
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
                        default=PROJECT_ROOT / "configs/5.2_sweep01.yaml")
    parser.add_argument("--c2", type=Path,
                        default=PROJECT_ROOT / "configs/5.2_sweep02.yaml")
    parser.add_argument("--c3", type=Path,
                        default=PROJECT_ROOT / "configs/5.2_sweep03.yaml")
    parser.add_argument("--c4", type=Path,
                        default=PROJECT_ROOT / "configs/5.2_sweep04.yaml")
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--slots-per-gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42,
                        help="MCCV split sampling seed (matches run_mccv default)")
    parser.add_argument("--num-mccv-rounds", type=int, default=11,
                        help="Total MCCV rounds for C4 across Phase 1+2")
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
                        help="Skip Phase 1; run only Phase 2 (resume support)")
    args = parser.parse_args()

    # ---- Load all 4 configs ----
    cfgs: Dict[str, dict] = {}
    for name, path in ((C1_NAME, args.c1), (C2_NAME, args.c2),
                       (C3_NAME, args.c3), (C4_NAME, args.c4)):
        if not path.is_file():
            print(f"[5.2] ERROR: config not found: {path}")
            return 1
        cfgs[name] = load_config(path)

    base_cfg = cfgs[C1_NAME]
    data_root = (str(args.data_root) if args.data_root is not None
                 else base_cfg["data"]["real"]["data_root"])

    # ---- Discover phantoms + sample 11 MCCV splits ----
    phantoms = discover_phantoms(data_root)
    if len(phantoms) == 0:
        print(f"[5.2] no phantoms found under {data_root}")
        return 1
    print(f"[5.2] {len(phantoms)} phantoms discovered under {data_root}")

    test_rounds = sample_mccv_rounds(
        phantoms,
        num_rounds=args.num_mccv_rounds,
        test_size=args.test_size,
        max_overlap=args.max_overlap,
        seed=args.seed,
    )
    print(f"\n[5.2] sampled {args.num_mccv_rounds} MCCV splits "
          f"(seed={args.seed}, test_size={args.test_size}, "
          f"max_overlap={args.max_overlap}):")
    for r, ts in enumerate(test_rounds):
        print(f"  round{r:02d}: {ts}")
    coverage = {p for ts in test_rounds for p in ts}
    print(f"  coverage: {len(coverage)}/{len(phantoms)} phantoms tested at least once")

    # Pre-compute (train, val, test) per round
    splits: List[Tuple[List[str], List[str], List[str]]] = []
    for r in range(args.num_mccv_rounds):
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
    print(f"\n[5.2] slot pool: GPUs={gpus}, slots/GPU={slots_per_gpu}, "
          f"total={len(slot_pool)} slots")

    # ---- C4 (MCCV) state ----
    c4_mccv_root = args.results_root / "mccv" / MCCV_CONFIG
    c4_mccv_root.mkdir(parents=True, exist_ok=True)
    c4_all_rounds_jsonl = c4_mccv_root / "all_rounds.jsonl"
    c4_completed_rounds: List[dict] = []
    # If resuming, pre-load whatever's already in all_rounds.jsonl
    if c4_all_rounds_jsonl.is_file():
        for line in c4_all_rounds_jsonl.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    c4_completed_rounds.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if c4_completed_rounds:
            print(f"[5.2] found {len(c4_completed_rounds)} previously-completed "
                  f"C4 rounds in {c4_all_rounds_jsonl.name}")

    # ──────────────────────────────────────────────────────────────────
    # PHASE 1 — 6 parallel jobs
    # ──────────────────────────────────────────────────────────────────
    if not args.phase_2_only:
        print(f"\n{'=' * 72}")
        print(f"  PHASE 1 — 6 parallel jobs "
              f"(C1/C2/C3 single-round + C4 rounds 0..{PHASE1_MCCV_ROUNDS - 1})")
        print(f"{'=' * 72}\n")

        phase1_jobs: List[Dict] = []

        # C1, C2, C3 — single round on MCCV split index 0
        train_p, val_p, test_p = splits[0]
        for cfg_name in SINGLE_ROUND_CONFIGS:
            phase1_jobs.append(materialize_round(
                base_cfg=cfgs[cfg_name], exp_tag=cfg_name, round_idx=0,
                train_p=train_p, val_p=val_p, test_p=test_p,
                data_root=data_root, results_root=args.results_root,
            ))

        # C4 — MCCV rounds 0, 1, 2
        for r in range(PHASE1_MCCV_ROUNDS):
            train_p, val_p, test_p = splits[r]
            phase1_jobs.append(materialize_round(
                base_cfg=cfgs[MCCV_CONFIG], exp_tag=MCCV_CONFIG, round_idx=r,
                train_p=train_p, val_p=val_p, test_p=test_p,
                data_root=data_root, results_root=args.results_root,
            ))

        print(f"[5.2] Phase 1 queued {len(phase1_jobs)} jobs:")
        for job in phase1_jobs:
            print(f"  - {job['label']}  test={job['manifest']['test_phantoms']}")

        phase1_tasks = make_phase_tasks(
            phase1_jobs, args, c4_completed_rounds, c4_all_rounds_jsonl,
        )
        parallel_dispatch(phase1_tasks, slot_pool,
                          poll_interval=args.poll_interval)
        print(f"\n[5.2] Phase 1 complete.")

    if args.phase_1_only:
        print("[5.2] --phase-1-only set; skipping Phase 2.")
        return 0

    # ──────────────────────────────────────────────────────────────────
    # PHASE 2 — 8 more C4 rounds (3..10)
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print(f"  PHASE 2 — {args.num_mccv_rounds - PHASE1_MCCV_ROUNDS} more "
          f"MCCV rounds of {MCCV_CONFIG} (rounds {PHASE1_MCCV_ROUNDS}.."
          f"{args.num_mccv_rounds - 1})")
    print(f"{'=' * 72}\n")

    phase2_jobs: List[Dict] = []
    for r in range(PHASE1_MCCV_ROUNDS, args.num_mccv_rounds):
        train_p, val_p, test_p = splits[r]
        phase2_jobs.append(materialize_round(
            base_cfg=cfgs[MCCV_CONFIG], exp_tag=MCCV_CONFIG, round_idx=r,
            train_p=train_p, val_p=val_p, test_p=test_p,
            data_root=data_root, results_root=args.results_root,
        ))

    print(f"[5.2] Phase 2 queued {len(phase2_jobs)} jobs:")
    for job in phase2_jobs:
        print(f"  - {job['label']}  test={job['manifest']['test_phantoms']}")

    phase2_tasks = make_phase_tasks(
        phase2_jobs, args, c4_completed_rounds, c4_all_rounds_jsonl,
    )
    parallel_dispatch(phase2_tasks, slot_pool,
                      poll_interval=args.poll_interval)
    print(f"\n[5.2] Phase 2 complete.")

    # ──────────────────────────────────────────────────────────────────
    # Final aggregate for C4 (11 rounds)
    # ──────────────────────────────────────────────────────────────────
    if c4_completed_rounds:
        agg = aggregate_all_rounds(c4_completed_rounds)
        out = {
            "exp_tag": MCCV_CONFIG,
            "num_rounds_completed": len(c4_completed_rounds),
            "test_size": args.test_size,
            "val_size": args.val_size,
            "max_overlap": args.max_overlap,
            "num_phantoms_tested": len({p for ts in test_rounds for p in ts}),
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

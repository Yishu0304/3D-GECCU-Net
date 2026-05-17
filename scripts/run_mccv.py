#!/usr/bin/env python3
"""
Monte-Carlo Cross-Validation orchestrator for 3D-GECCU-net.

For each round:
  - sample 5 test phantoms with constraints:
      (a) overlap ≤ 2 with EVERY previous round's test set
      (b) greedy preference for phantoms never tested before (improves coverage)
  - sample 5 val phantoms uniformly from the remaining 50
  - the other 45 phantoms are train
  - write per-round config -> torchrun train.py -> evaluate.py
  - print full per-round metrics block + running aggregate after each round

Usage:
    CUDA_VISIBLE_DEVICES=2,3,4 \\
    python scripts/run_mccv.py \\
        --base-config configs/exp3_lpips_alex.yaml \\
        --num-rounds 11 --gpus 3

Output tree:
    results/mccv/<exp_tag>/
      ├── round00/, round01/, ...
      │     ├── config.yaml
      │     ├── split_manifest.json
      │     ├── checkpoints/best_model.pth (via train.py)
      │     ├── logs/train_log.jsonl       (via train.py)
      │     ├── metrics_test.json          (via evaluate.py)
      │     └── per_volume.json            (extracted from per-vol jsonl)
      ├── all_rounds.jsonl                 (one line appended per finished round)
      └── aggregate.json                   (final cross-round mean ± std)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import discover_phantoms                # noqa: E402
from src.utils import dump_json, load_config, save_config  # noqa: E402


# ---------------------------------------------------------------------------
# Sampling: 11-round MCCV with overlap constraint + greedy untested-preference
# ---------------------------------------------------------------------------
def sample_mccv_rounds(phantoms: List[str], num_rounds: int, test_size: int,
                       max_overlap: int, seed: int,
                       max_attempts: int = 5000) -> List[List[str]]:
    """Sample `num_rounds` test sets of size `test_size`.

    Constraints:
      (1) |T_k ∩ T_i| ≤ max_overlap for every i < k
      (2) prefer phantoms with the fewest prior test appearances (greedy)

    Algorithm:
      For each round, build a candidate test set by selecting from the pool
      of phantoms with the smallest "times-tested-so-far" count, breaking ties
      with shuffled randomness. Reject if overlap > max_overlap with any
      previous round; retry up to `max_attempts` times.
    """
    rng = np.random.default_rng(seed)
    N = len(phantoms)
    if test_size > N:
        raise ValueError(f"test_size={test_size} > available phantoms {N}")

    test_count: Dict[str, int] = {p: 0 for p in phantoms}
    rounds: List[List[str]] = []

    for r in range(num_rounds):
        chosen: Optional[List[str]] = None
        for _attempt in range(max_attempts):
            # Greedy: walk through count tiers (0, 1, 2, ...), pull from each
            tiers: Dict[int, List[str]] = {}
            for p, c in test_count.items():
                tiers.setdefault(c, []).append(p)
            for tier in tiers.values():
                rng.shuffle(tier)

            picked: List[str] = []
            for c in sorted(tiers.keys()):
                pool = tiers[c]
                need = test_size - len(picked)
                if need <= 0:
                    break
                picked.extend(pool[:need])

            if len(picked) < test_size:
                # Shouldn't happen — defensive
                continue

            picked_set = set(picked)
            if all(len(picked_set & set(prev)) <= max_overlap for prev in rounds):
                chosen = sorted(picked)
                break

        if chosen is None:
            raise RuntimeError(
                f"Could not satisfy overlap constraint at round {r} "
                f"(max_overlap={max_overlap}). Try larger overlap or fewer rounds."
            )

        rounds.append(chosen)
        for p in chosen:
            test_count[p] += 1

    return rounds


def split_train_val(phantoms: List[str], test_phantoms: Sequence[str],
                    val_size: int, seed: int) -> Tuple[List[str], List[str]]:
    """From all phantoms minus test, carve `val_size` for validation."""
    test_set = set(test_phantoms)
    pool = [p for p in phantoms if p not in test_set]
    rng = np.random.default_rng(seed)
    pool_arr = np.array(pool)
    rng.shuffle(pool_arr)
    val = sorted(pool_arr[:val_size].tolist())
    train = sorted(pool_arr[val_size:].tolist())
    return train, val


# ---------------------------------------------------------------------------
# Config building & subprocess running
# ---------------------------------------------------------------------------
def build_round_config(base_cfg: dict, train_phantoms: List[str],
                       val_phantoms: List[str], test_phantoms: List[str],
                       data_root: str, exp_tag: str, round_idx: int) -> dict:
    cfg = json.loads(json.dumps(base_cfg))  # deep copy
    cfg["exp_name"] = f"{exp_tag}/round{round_idx:02d}"
    cfg.setdefault("data", {})
    cfg["data"].setdefault("real", {})
    cfg["data"]["real"]["enabled"] = True
    cfg["data"]["real"]["data_root"] = data_root
    cfg["data"]["real"]["train_phantoms"] = train_phantoms
    cfg["data"]["real"]["val_phantoms"] = val_phantoms
    cfg["data"]["real"]["test_phantoms"] = test_phantoms
    return cfg


# ---------------------------------------------------------------------------
# Parallel scheduler (single-GPU per round, multi-round concurrent)
# ---------------------------------------------------------------------------
def launch_round_async(cfg_path: Path, exp_result_dir: Path,
                       results_root: Path, gpu_id: int,
                       stride_factor: float, save_predictions: str,
                       log_path: Path):
    """Launch ONE round (train + eval chained via shell &&) on a single GPU.

    Returns (Popen, log_file_handle). Caller closes log_file when proc done.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w")
    train_cmd = (
        f"{sys.executable} scripts/train.py "
        f"--config {cfg_path} --results-root {results_root}"
    )
    eval_cmd = (
        f"{sys.executable} scripts/evaluate.py "
        f"--exp-dir {exp_result_dir} --which test "
        f"--stride-factor {stride_factor} "
        f"--save-predictions {save_predictions}"
    )
    full_cmd = f"{train_cmd} && {eval_cmd}"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_DEVICE_ORDER"] = env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    proc = subprocess.Popen(
        full_cmd, shell=True, env=env,
        stdout=log_file, stderr=subprocess.STDOUT,
    )
    return proc, log_file


def parallel_dispatch(tasks: List[dict], slot_pool: List[Tuple[int, int]],
                      poll_interval: float = 5.0) -> List[dict]:
    """Dispatch a list of `tasks` across `slot_pool` with FIFO slot reuse.

    Each task is a dict with:
      'round_idx'   : int (for logging)
      'launch_fn'   : callable(gpu_id) -> (Popen, log_file)
      'on_complete' : callable(round_idx, returncode) — runs in main thread
                      after the subprocess exits

    Returns a list of completed round records (whatever on_complete appended to).
    """
    free_slots = list(slot_pool)
    pending = list(tasks)
    running: Dict[int, Tuple] = {}  # round_idx -> (proc, log_file, slot, task)
    completed: List[int] = []
    failed: List[int] = []

    print(f"[scheduler] {len(pending)} rounds, "
          f"{len(slot_pool)} slots ({slot_pool})")

    while pending or running:
        # Launch as many as we have slots for
        while pending and free_slots:
            task = pending.pop(0)
            slot = free_slots.pop(0)
            gpu_id, slot_idx = slot
            proc, log_file = task["launch_fn"](gpu_id)
            running[task["round_idx"]] = (proc, log_file, slot, task)
            print(f"  [scheduler] >>> round{task['round_idx']:02d} "
                  f"on GPU {gpu_id} slot {slot_idx}  pid={proc.pid}", flush=True)

        # Poll for completed
        for rid, (proc, log_file, slot, task) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                log_file.close()
                gpu_id, slot_idx = slot
                if rc == 0:
                    completed.append(rid)
                    print(f"  [scheduler] <<< round{rid:02d} OK   "
                          f"(GPU {gpu_id} slot {slot_idx})", flush=True)
                else:
                    failed.append(rid)
                    print(f"  [scheduler] <<< round{rid:02d} FAIL rc={rc} "
                          f"(GPU {gpu_id} slot {slot_idx}) — see log", flush=True)
                # Run completion handler in main thread (handles per-round
                # print + running aggregate update)
                try:
                    task["on_complete"](rid, rc)
                except Exception as e:
                    print(f"  [scheduler] on_complete failed for round{rid:02d}: {e}")
                del running[rid]
                free_slots.append(slot)

        if pending or running:
            time.sleep(poll_interval)

    print(f"[scheduler] done. completed={len(completed)} failed={len(failed)}")
    return completed


def run_subprocess(cmd: List[str], log_path: Path,
                   tee_to_stdout: bool = True) -> int:
    """Run a subprocess, save full output to log_path. If tee_to_stdout,
    also stream a filtered subset to our stdout so the user sees progress."""
    print(f"\n$ {' '.join(cmd)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not tee_to_stdout:
        with open(log_path, "w") as logf:
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
            return proc.returncode

    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            logf.write(line); logf.flush()
            # Filter what we tee to stdout: epoch lines, errors, "[train]" / "[eval]"
            stripped = line.rstrip()
            if any(tag in stripped for tag in
                   ("Epoch", "[train]", "[eval]", "Error", "Traceback",
                    "early stop", "WARN", "best_val", "params total")):
                print(stripped, flush=True)
        proc.wait()
        return proc.returncode


# ---------------------------------------------------------------------------
# Per-round print + running aggregate
# ---------------------------------------------------------------------------
def _fmt_box(title: str, lines: List[str]) -> str:
    width = max(len(title), *(len(l) for l in lines)) + 2
    out = ["╔" + "═" * width + "╗",
           "║ " + title.ljust(width - 1) + "║"]
    out.append("╠" + "═" * width + "╣")
    for l in lines:
        out.append("║ " + l.ljust(width - 1) + "║")
    out.append("╚" + "═" * width + "╝")
    return "\n".join(out)


def print_round_summary(round_idx: int, num_rounds: int,
                        manifest: dict, metrics_path: Path) -> Optional[dict]:
    """Print a nicely-formatted box for this round's results. Returns the loaded
    metrics dict, or None if file missing."""
    if not metrics_path.is_file():
        print(f"  [run_mccv] WARN: {metrics_path} not found, can't summarize")
        return None

    rec = json.loads(metrics_path.read_text())
    metrics = rec.get("metrics", {})
    phantoms = rec.get("phantoms", manifest.get("test_phantoms", []))

    lines = [
        f"test phantoms ({len(phantoms)}): {', '.join(phantoms)}",
        "─" * 60,
        f"  {'metric':<14s} {'mean':>9s} ± {'std':>7s}    n",
    ]
    for k in sorted(metrics.keys()):
        s = metrics[k]
        lines.append(
            f"  {k:<14s} {s['mean']:>9.5f} ± {s['std']:>7.5f}   {s['n']}"
        )
    box = _fmt_box(f"ROUND {round_idx + 1}/{num_rounds} finished", lines)
    print("\n" + box, flush=True)
    return rec


def print_running_aggregate(rounds_so_far: List[dict], num_rounds: int) -> None:
    """Compute & print mean ± std of per-round means across all completed rounds."""
    if not rounds_so_far:
        return
    keys = set()
    for r in rounds_so_far:
        keys |= set(r.get("metrics", {}).keys())
    print(f"\n── after round {len(rounds_so_far)}/{num_rounds}, "
          f"running aggregate (mean ± std of per-round means) ──")
    for k in sorted(keys):
        vals = [r["metrics"][k]["mean"] for r in rounds_so_far
                if k in r.get("metrics", {})
                and np.isfinite(r["metrics"][k]["mean"])]
        if not vals:
            continue
        arr = np.array(vals)
        print(f"  {k:<14s} = {arr.mean():.5f} ± {arr.std(ddof=0):.5f}  (n={arr.size} rounds)")
    print()


def aggregate_all_rounds(rounds: List[dict]) -> Dict[str, Dict[str, float]]:
    keys = set()
    for r in rounds:
        keys |= set(r.get("metrics", {}).keys())
    agg: Dict[str, Dict[str, float]] = {}
    for k in sorted(keys):
        means = [r["metrics"][k]["mean"] for r in rounds
                 if k in r.get("metrics", {})
                 and np.isfinite(r["metrics"][k]["mean"])]
        if not means:
            agg[k] = {"mean": float("nan"), "std": float("nan"), "num_rounds": 0}
        else:
            arr = np.array(means)
            agg[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "num_rounds": int(arr.size),
            }
    return agg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override data.real.data_root in base config.")
    parser.add_argument("--num-rounds", type=int, default=11)
    parser.add_argument("--test-size", type=int, default=5)
    parser.add_argument("--val-size", type=int, default=5)
    parser.add_argument("--max-overlap", type=int, default=2,
                        help="|T_k ∩ T_i| ≤ this for every i < k")
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3, 4],
                        help="parallel mode: list of GPU IDs (e.g. 2 3 4). "
                             "ddp mode: count, e.g. 3. Default [2, 3, 4].")
    parser.add_argument("--mode", type=str, default="parallel",
                        choices=["parallel", "ddp"],
                        help="parallel = many rounds at once on shared GPUs "
                             "(uses memory_fraction from config). "
                             "ddp = one round at a time using all GPUs.")
    parser.add_argument("--slots-per-gpu", type=int, default=2,
                        help="parallel mode: concurrent procs per GPU (default 2)")
    parser.add_argument("--poll-interval", type=float, default=5.0,
                        help="parallel mode: scheduler poll period (sec)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", type=str, default=None,
                        help="Subdir name under results/mccv/. "
                             "Defaults to base config exp_name.")
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--start-round", type=int, default=0,
                        help="Skip rounds before this index (resume support)")
    parser.add_argument("--end-round", type=int, default=None,
                        help="Stop before this index (exclusive)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training step (reuse existing checkpoints)")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip evaluation step")
    parser.add_argument("--stride-factor", type=float, default=1.0,
                        help="Passed to evaluate.py for sliding-window inference")
    parser.add_argument("--save-predictions", type=str, default="light",
                        choices=["none", "light", "full"],
                        help="Per-phantom artifact save level. "
                             "'light' (default): preview PNGs only. "
                             "'full': PNGs + 3 .raw volumes (~12GB/round).")
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    exp_tag = args.exp_tag or base_cfg["exp_name"]
    data_root = (str(args.data_root) if args.data_root is not None
                 else base_cfg["data"]["real"]["data_root"])

    # ---- Phantom discovery ----
    phantoms = discover_phantoms(data_root)
    if len(phantoms) == 0:
        print(f"[run_mccv] no phantoms found under {data_root}")
        return 1
    print(f"[run_mccv] {len(phantoms)} phantoms discovered under {data_root}")

    # ---- MCCV split ----
    test_rounds = sample_mccv_rounds(
        phantoms,
        num_rounds=args.num_rounds,
        test_size=args.test_size,
        max_overlap=args.max_overlap,
        seed=args.seed,
    )

    print(f"\n[run_mccv] sampled {args.num_rounds} test sets "
          f"(size={args.test_size}, max_overlap={args.max_overlap}):")
    coverage: Set[str] = set()
    for r, ts in enumerate(test_rounds):
        coverage |= set(ts)
        print(f"  round {r:02d}: {ts}")
    print(f"  coverage: {len(coverage)}/{len(phantoms)} phantoms tested at least once")
    print()

    mccv_root = args.results_root / "mccv" / exp_tag
    mccv_root.mkdir(parents=True, exist_ok=True)
    all_rounds_jsonl = mccv_root / "all_rounds.jsonl"

    end_round = args.end_round if args.end_round is not None else args.num_rounds

    completed_rounds: List[dict] = []
    # If resuming, pre-load any finished rounds for the running aggregate
    if args.start_round > 0 and all_rounds_jsonl.is_file():
        for line in all_rounds_jsonl.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    completed_rounds.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    # ─── Build all per-round configs first (so parallel mode can launch fast) ───
    rounds_to_run: List[Tuple[int, Path, Path, dict]] = []
    for r in range(args.num_rounds):
        if r < args.start_round or r >= end_round:
            continue
        test_phantoms = test_rounds[r]
        train_phantoms, val_phantoms = split_train_val(
            phantoms, test_phantoms, val_size=args.val_size,
            seed=args.seed + 1000 + r,
        )
        round_dir = mccv_root / f"round{r:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_cfg = build_round_config(
            base_cfg, train_phantoms, val_phantoms, test_phantoms,
            data_root=data_root, exp_tag=exp_tag, round_idx=r,
        )
        cfg_path = round_dir / "config.yaml"
        save_config(round_cfg, cfg_path)
        manifest = {
            "round_idx": r,
            "test_phantoms": test_phantoms,
            "val_phantoms": val_phantoms,
            "train_phantoms": train_phantoms,
            "num_train": len(train_phantoms),
            "num_val": len(val_phantoms),
            "num_test": len(test_phantoms),
        }
        dump_json(round_dir / "split_manifest.json", manifest)
        exp_result_dir = args.results_root / round_cfg["exp_name"]
        rounds_to_run.append((r, cfg_path, exp_result_dir, manifest))

    # ─── Dispatch: parallel or DDP ───
    if args.mode == "parallel":
        _run_parallel(args, rounds_to_run, mccv_root, all_rounds_jsonl,
                      completed_rounds)
    else:
        _run_ddp_serial(args, rounds_to_run, mccv_root, all_rounds_jsonl,
                        completed_rounds)

    # ---- FINAL AGGREGATE ----
    if completed_rounds:
        agg = aggregate_all_rounds(completed_rounds)
        out = {
            "exp_tag": exp_tag,
            "num_rounds_completed": len(completed_rounds),
            "test_size": args.test_size,
            "val_size": args.val_size,
            "max_overlap": args.max_overlap,
            "num_phantoms_tested": len({p for r in test_rounds for p in r}),
            "aggregate": agg,
        }
        dump_json(mccv_root / "aggregate.json", out)
        print(f"\n{'=' * 70}")
        print(f"  FINAL: {len(completed_rounds)} rounds done")
        print(f"{'=' * 70}")
        for k, s in agg.items():
            print(f"  {k:<14s} = {s['mean']:.5f} ± {s['std']:.5f}  (n={s['num_rounds']})")
    else:
        print("[run_mccv] no rounds completed")
    return 0


def _on_round_complete(round_idx: int, returncode: int,
                       round_dir: Path, exp_result_dir: Path,
                       manifest: dict, num_rounds: int,
                       completed_rounds: List[dict],
                       all_rounds_jsonl: Path) -> None:
    """Mirror metrics into round_dir, print summary, append to all_rounds.jsonl."""
    if returncode != 0:
        print(f"[run_mccv] round{round_idx:02d} failed (rc={returncode}); "
              f"check {round_dir}/logs/")
        return

    src_metrics = exp_result_dir / "metrics_test.json"
    local_metrics = round_dir / "metrics_test.json"
    if src_metrics.is_file():
        local_metrics.write_text(src_metrics.read_text())
    src_per_vol = exp_result_dir / "logs" / "eval_per_volume_test.jsonl"
    if src_per_vol.is_file():
        (round_dir / "per_volume.jsonl").write_text(src_per_vol.read_text())
    for sub in ("preview", "predictions"):
        src_sub = exp_result_dir / sub
        dst_sub = round_dir / sub
        if src_sub.is_dir() and not dst_sub.exists():
            try:
                os.symlink(os.path.relpath(src_sub, round_dir), dst_sub)
            except OSError:
                pass

    rec = print_round_summary(round_idx, num_rounds, manifest, local_metrics)
    if rec is not None:
        rec["round_idx"] = round_idx
        with open(all_rounds_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        completed_rounds.append(rec)
        print_running_aggregate(completed_rounds, num_rounds)


def _run_parallel(args, rounds_to_run, mccv_root, all_rounds_jsonl,
                  completed_rounds):
    """Parallel mode: many rounds across (gpu, slot) pool, single-GPU each."""
    gpus = list(args.gpus)
    slots_per_gpu = int(args.slots_per_gpu)
    slot_pool = [(g, s) for g in gpus for s in range(slots_per_gpu)]

    print(f"\n[run_mccv] PARALLEL mode: GPUs={gpus}, slots/GPU={slots_per_gpu}, "
          f"total slots={len(slot_pool)}")

    tasks = []
    for r, cfg_path, exp_result_dir, manifest in rounds_to_run:
        round_dir = mccv_root / f"round{r:02d}"
        log_path = round_dir / "logs" / "train_eval.stdout.log"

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

        def make_complete(r=r, round_dir=round_dir,
                          exp_result_dir=exp_result_dir, manifest=manifest):
            def _complete(round_idx, returncode):
                _on_round_complete(
                    round_idx, returncode, round_dir, exp_result_dir,
                    manifest, args.num_rounds, completed_rounds,
                    all_rounds_jsonl,
                )
            return _complete

        tasks.append({
            "round_idx": r,
            "launch_fn": make_launch(),
            "on_complete": make_complete(),
        })

    parallel_dispatch(tasks, slot_pool, poll_interval=args.poll_interval)


def _run_ddp_serial(args, rounds_to_run, mccv_root, all_rounds_jsonl,
                    completed_rounds):
    """DDP/serial mode: one round at a time, can use multi-GPU DDP via torchrun."""
    n_gpus = args.gpus[0] if isinstance(args.gpus, list) else int(args.gpus)
    print(f"\n[run_mccv] DDP/SERIAL mode: gpus={n_gpus}")

    for r, cfg_path, exp_result_dir, manifest in rounds_to_run:
        round_dir = mccv_root / f"round{r:02d}"

        print(f"\n{'=' * 70}")
        print(f"  ROUND {r + 1}/{args.num_rounds}")
        print(f"  test phantoms: {manifest['test_phantoms']}")
        print(f"{'=' * 70}\n", flush=True)

        # ---- TRAIN ----
        if not args.skip_train:
            if n_gpus > 1:
                cmd = ["torchrun", "--standalone",
                       f"--nproc_per_node={n_gpus}",
                       "scripts/train.py",
                       "--config", str(cfg_path),
                       "--results-root", str(args.results_root)]
            else:
                cmd = [sys.executable, "scripts/train.py",
                       "--config", str(cfg_path),
                       "--results-root", str(args.results_root)]
            rc = run_subprocess(cmd, round_dir / "logs" / "train.stdout.log")
            if rc != 0:
                print(f"[run_mccv] train FAILED for round {r}, aborting")
                return rc

        # ---- EVAL ----
        if not args.skip_eval:
            cmd = [sys.executable, "scripts/evaluate.py",
                   "--exp-dir", str(exp_result_dir),
                   "--which", "test",
                   "--stride-factor", str(args.stride_factor),
                   "--save-predictions", args.save_predictions]
            rc = run_subprocess(cmd, round_dir / "logs" / "eval.stdout.log")
            if rc != 0:
                print(f"[run_mccv] eval FAILED for round {r}, aborting")
                return rc

        _on_round_complete(r, 0, round_dir, exp_result_dir, manifest,
                           args.num_rounds, completed_rounds, all_rounds_jsonl)


if __name__ == "__main__":
    sys.exit(main())

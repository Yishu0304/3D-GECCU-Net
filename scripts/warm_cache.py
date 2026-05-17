#!/usr/bin/env python3
"""
Pre-warm Linux page cache with phantom files.

Sequentially reads all .raw phantom files for the given config (or all phantoms
under the data root). After this completes, np.memmap reads from those files
hit RAM (page cache) instead of going over SMB.

Why this matters:
  When the dataloader does random patch access on SMB-mounted memmap files,
  every cold page triggers a network round-trip (~1-2 sec/batch). After
  warming, all pages are in RAM and reads are sub-ms.

The warming is "polite": Linux page cache is automatically reclaimed when
other processes need RAM, so this does NOT prevent colleagues from using
the machine — it only takes RAM that would otherwise be idle.

Usage:
  # Warm only train+val phantoms from a config (recommended):
  python scripts/warm_cache.py \
      --data-root /home/molloi-lab/.../BasisSimulator_ge_results \
      --config configs/exp3_lpips_alex.yaml

  # Also include test phantoms (extra ~21 GiB):
  python scripts/warm_cache.py \
      --data-root <...> --config <...> --include-test

  # Warm every phantom found under data-root (no config filter):
  python scripts/warm_cache.py --data-root <...>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import discover_phantoms, _phantom_paths   # noqa: E402
from src.utils import load_config                              # noqa: E402


def warm_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> Tuple[float, int]:
    """Sequentially read file in chunks; Linux pulls pages into page cache.

    16 MB chunks are big enough to amortize Python overhead and trigger the
    kernel's large-block readahead, but small enough to never buffer the
    whole file in user space.

    Returns (elapsed_sec, bytes_read).
    """
    t0 = time.time()
    n = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            n += len(chunk)
    return time.time() - t0, n


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-warm Linux page cache with phantom files."
    )
    parser.add_argument("--data-root", required=True, type=Path,
                        help="Root directory containing 80kvp_iodine/, "
                             "140kvp_iodine/, material_decomp_gt_iodine/")
    parser.add_argument("--vol-tag", type=str, default="512x512x800",
                        help="Volume tag in filenames (default: 512x512x800)")
    parser.add_argument("--config", type=Path, default=None,
                        help="If given, warm only train+val phantoms listed "
                             "in this config. Add --include-test for test too.")
    parser.add_argument("--include-test", action="store_true",
                        help="With --config: also warm test phantoms.")
    args = parser.parse_args()

    # ----- decide which phantoms to warm -----
    phantoms: List[str]
    if args.config is not None:
        cfg = load_config(args.config)
        real = cfg["data"]["real"]
        phantoms = list(real.get("train_phantoms", [])) + \
                   list(real.get("val_phantoms", []))
        if args.include_test:
            phantoms += list(real.get("test_phantoms", []))
        phantoms = sorted(set(phantoms))
        if not phantoms:
            print("[warm_cache] config phantom lists empty, "
                  "falling back to discover all phantoms")
            phantoms = discover_phantoms(args.data_root, vol_tag=args.vol_tag)
        else:
            print(f"[warm_cache] using {len(phantoms)} phantoms from "
                  f"{args.config} "
                  f"({'incl test' if args.include_test else 'train+val only'})")
    else:
        phantoms = discover_phantoms(args.data_root, vol_tag=args.vol_tag)
        print(f"[warm_cache] discovered {len(phantoms)} phantoms")

    if not phantoms:
        print("[warm_cache] no phantoms to warm. exiting.")
        return 1

    est_gib = len(phantoms) * 5 * 838 / 1024
    print(f"[warm_cache] {len(phantoms)} phantoms × 5 files "
          f"≈ {est_gib:.1f} GiB total to read")
    print(f"[warm_cache] this is blocking; expect 30~60 min on cold SMB")
    print()
    print(f"  {'#':>3s}  {'phantom':<18s}  {'size':>8s}  {'time':>7s}  "
          f"{'rate':>10s}  {'cum elapsed':>12s}")
    print("  " + "-" * 72)

    overall_t0 = time.time()
    total_bytes = 0
    n_files_ok = 0
    n_files_missing = 0

    for i, ph in enumerate(phantoms):
        paths = _phantom_paths(args.data_root, ph, args.vol_tag)
        ph_t0 = time.time()
        ph_bytes = 0
        for key, p in paths.items():
            if not p.is_file():
                print(f"  [warm_cache] WARN: missing {key} for {ph}: {p}")
                n_files_missing += 1
                continue
            _, n = warm_file(p)
            ph_bytes += n
            n_files_ok += 1
        ph_t = time.time() - ph_t0
        total_bytes += ph_bytes
        mb_s = (ph_bytes / 1024 / 1024) / max(ph_t, 1e-6)
        cum_min = (time.time() - overall_t0) / 60.0
        print(f"  {i + 1:>3d}  {ph:<18s}  "
              f"{ph_bytes / 1024**3:>5.2f}GiB  "
              f"{ph_t:>6.1f}s  "
              f"{mb_s:>6.0f}MB/s  "
              f"{cum_min:>9.1f}m",
              flush=True)

    overall_t = time.time() - overall_t0
    avg_mb_s = (total_bytes / 1024 / 1024) / max(overall_t, 1e-6)
    print()
    print(f"[warm_cache] DONE.")
    print(f"  files read:   {n_files_ok}"
          f"{f' (missing: {n_files_missing})' if n_files_missing else ''}")
    print(f"  total volume: {total_bytes / 1024**3:.1f} GiB")
    print(f"  wall time:    {overall_t / 60:.1f} min")
    print(f"  avg rate:     {avg_mb_s:.0f} MB/s")
    print()
    print("[warm_cache] verify with:  free -h")
    print("[warm_cache] you should see buff/cache grow by ~"
          f"{total_bytes / 1024**3:.0f} GiB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

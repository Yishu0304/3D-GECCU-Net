#!/usr/bin/env python3
"""
Train a 3D GECCU-net experiment.

Single-GPU / CPU usage:
    python scripts/train.py --config configs/exp3_lpips_alex.yaml

Multi-GPU (DDP) usage:
    torchrun --standalone --nproc_per_node=4 scripts/train.py \
        --config configs/exp3_lpips_alex.yaml

Outputs go to:
    results/<exp_name>/
        ├── config_used.yaml         # resolved config
        ├── checkpoints/{best,last}_model.pth
        ├── logs/train_log.jsonl     # one JSON line per epoch (rank 0 only)
        └── summary.json
"""
from __future__ import annotations

import argparse
import datetime
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import PER_MATERIAL_VMAX          # noqa: E402
from src.datasets import build_datasets_from_config  # noqa: E402
from src.losses import HybridLoss3D                   # noqa: E402
from src.models import GECCUNet3D, build_model_from_config   # noqa: E402
from src.utils import (                               # noqa: E402
    append_jsonl, count_parameters, dump_json, get_device,
    load_config, make_result_dir, save_checkpoint, save_config, set_seed,
)


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------
def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def setup_ddp(timeout_hours: float = 2.0) -> torch.device:
    """Initialize the default DDP process group from env vars set by torchrun.

    Returns the local CUDA device this rank should use.

    Long timeout (default 2h, vs PyTorch's 30min default) tolerates SMB-mounted
    data drives where the first patch read on a phantom can be slow while the
    Linux page cache warms up.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("DDP requested but CUDA is not available.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(hours=timeout_hours),
    )
    return torch.device(f"cuda:{local_rank}")


def cleanup_ddp() -> None:
    if is_dist():
        dist.destroy_process_group()


def print_local_gpu_memory(prefix: str = "",
                           device: torch.device | None = None) -> None:
    """Print this rank's GPU memory snapshot. No-op on CPU.

    Useful for:
      - One-time check after model load to confirm allocation is sane
      - Periodic check during training to spot leaks (peak should plateau)
    """
    if not torch.cuda.is_available():
        return
    if device is not None and hasattr(device, "index") and device.index is not None:
        idx = device.index
    else:
        idx = torch.cuda.current_device()
    alloc_gb = torch.cuda.memory_allocated(idx) / 1024 ** 3
    reserved_gb = torch.cuda.memory_reserved(idx) / 1024 ** 3
    peak_gb = torch.cuda.max_memory_allocated(idx) / 1024 ** 3
    total_gb = torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3
    pct = (reserved_gb / total_gb) * 100.0
    print(f"  [rank{get_rank()} cuda:{idx}] {prefix} "
          f"alloc={alloc_gb:.2f}G reserved={reserved_gb:.2f}G "
          f"peak={peak_gb:.2f}G / {total_gb:.1f}G  ({pct:.0f}% used)",
          flush=True)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_model(cfg: dict) -> GECCUNet3D:
    """Thin wrapper for backward compat — see src.models.build_model_from_config."""
    return build_model_from_config(cfg, training=True)


def build_loss(cfg: dict) -> HybridLoss3D:
    lc = cfg["loss"]
    # Default LPIPS vmax = paper mass-density display window. When training
    # in volume fraction, config should override with smaller per-channel
    # vmax so LPIPS sees the right [-1, 1] mapping.
    per_material_vmax = tuple(lc.get("per_material_vmax", PER_MATERIAL_VMAX))
    return HybridLoss3D(
        lambda_0=lc["lambda_0"],
        lambda_1=lc["lambda_1"],
        lambda_2=lc["lambda_2"],
        tv_lambda=lc["tv_lambda"],
        perc_type=lc["perc_type"],
        num_sample_slices=lc.get("num_sample_slices", 8),
        alpha_water_l2=float(lc.get("alpha_water_l2", 0.0)),
        beta_water_tv_l2=float(lc.get("beta_water_tv_l2", 0.0)),
        iodine_weight=float(lc.get("iodine_weight", 1.0)),
        per_material_perc=bool(lc.get("per_material_perc", False)),
        perc_water_weight=float(lc.get("perc_water_weight", 1.0)),
        perc_calcium_weight=float(lc.get("perc_calcium_weight", 1.0)),
        perc_iodine_weight=float(lc.get("perc_iodine_weight", 1.0)),
        per_material_vmax=per_material_vmax,
    )


# ---------------------------------------------------------------------------
# Train / val loop
# ---------------------------------------------------------------------------
def _reduce_metrics(local_totals: dict, local_n: int) -> dict:
    """Average metrics across DDP ranks. No-op on single process."""
    if not is_dist():
        if local_n == 0:
            return local_totals
        return {k: v / local_n for k, v in local_totals.items()}
    # all_reduce sum then divide by total batch count
    keys = sorted(local_totals.keys())
    buf = torch.tensor(
        [local_totals[k] for k in keys] + [float(local_n)],
        dtype=torch.float64,
        device=torch.cuda.current_device(),
    )
    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    total_n = max(1.0, buf[-1].item())
    return {k: buf[i].item() / total_n for i, k in enumerate(keys)}


def run_epoch(model, loader, loss_fn, optimizer, scaler, device,
              train: bool, use_amp: bool,
              amp_dtype: torch.dtype = torch.bfloat16,
              step_log_interval: int = 0,
              step_log_prefix: str = "") -> dict:
    """Run one epoch over `loader`.

    step_log_interval: if > 0 and we're rank 0, print a progress line
        every N batches:  "<prefix> step B/total ... loss=... t=...".
        Useful for sanity-checking long epochs (8.8k steps at bs=1).
    """
    if train:
        model.train()
    else:
        model.eval()
    # Track core 4 + per-material breakdown (L1/TV) + optional per-material perc.
    totals = {
        "total": 0.0, "l1": 0.0, "tv": 0.0, "perceptual": 0.0,
        "l1_water": 0.0, "l1_calcium": 0.0, "l1_iodine": 0.0, "l2_water": 0.0,
        "tv_water": 0.0, "tv_calcium": 0.0, "tv_iodine": 0.0, "l2_grad_water": 0.0,
        "perc_water": 0.0, "perc_calcium": 0.0, "perc_iodine": 0.0,
    }
    n = 0
    total_batches = len(loader)
    t_start = time.time()
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = model(inputs)
                    loss, metrics = loss_fn(outputs, targets)
            else:
                outputs = model(inputs)
                loss, metrics = loss_fn(outputs, targets)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            for k in totals:
                if k in metrics:
                    totals[k] += float(metrics[k])
            n += 1
            if (step_log_interval > 0 and is_main()
                    and (n % step_log_interval == 0 or n == total_batches)):
                elapsed = time.time() - t_start
                rate = n / max(elapsed, 1e-9)
                eta = (total_batches - n) / max(rate, 1e-9)
                print(f"{step_log_prefix} step {n}/{total_batches}  "
                      f"loss={float(metrics['total']):.4f}  "
                      f"{rate:.2f} it/s  "
                      f"elapsed={elapsed/60:.1f}m  ETA={eta/60:.1f}m",
                      flush=True)
    return _reduce_metrics(totals, n)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Optional checkpoint path to resume from")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Override num_epochs from config (for debugging)")
    parser.add_argument("--device", type=str, default=None,
                        choices=["cuda", "mps", "cpu", "auto"],
                        help="Override device. Ignored when DDP is active "
                             "(set by torchrun).")
    parser.add_argument("--exp-name-override", type=str, default=None,
                        help="Override cfg.exp_name (used by run_kfold.py)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    # --- Runtime perf flags ---
    # cudnn.benchmark: auto-tune 3D conv kernels for our fixed patch size.
    # matmul precision 'high': lets fp32 matmul/conv use TF32 on Ampere+.
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    # --- DDP detection ---
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ \
              and int(os.environ["WORLD_SIZE"]) > 1
    if use_ddp:
        device = setup_ddp()
    else:
        dev_cfg = args.device or cfg["training"].get("device", "auto")
        device = get_device(None if dev_cfg == "auto" else dev_cfg)
    cfg["training"]["resolved_device"] = str(device)
    cfg["training"]["world_size"] = get_world_size()

    # --- AMP ---
    # bf16 on RTX 4090 (Ada Lovelace): same Tensor Core throughput as fp16,
    # full fp32 dynamic range -> no GradScaler / no inf-retry overhead.
    use_amp = bool(cfg["training"].get("amp", False)) and device.type == "cuda"
    amp_dtype_name = cfg["training"].get("amp_dtype", "bf16")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[amp_dtype_name]

    # --- Per-process GPU memory cap (for shared-GPU parallel training) ---
    # When set < 1.0, this caps how much of the GPU's memory THIS process can
    # allocate. Useful when running multiple training jobs on the same GPU.
    mem_frac = float(cfg["training"].get("memory_fraction", 1.0))
    if device.type == "cuda" and mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(mem_frac, device.index)
        if is_main():
            total_gb = torch.cuda.get_device_properties(device.index).total_memory / 1024**3
            print(f"[train] GPU memory cap = {mem_frac*100:.0f}% "
                  f"= {total_gb*mem_frac:.1f} GB (out of {total_gb:.1f} GB)")

    # --- result dir (only rank 0) ---
    exp_name = args.exp_name_override or cfg["exp_name"]
    cfg["exp_name"] = exp_name
    if is_main():
        result_dir = make_result_dir(args.results_root, exp_name, overwrite=True)
        save_config(cfg, result_dir / "config_used.yaml")
        log_path = result_dir / "logs" / "train_log.jsonl"
        best_ckpt = result_dir / "checkpoints" / "best_model.pth"
        last_ckpt = result_dir / "checkpoints" / "last_model.pth"
        amp_tag = f"{amp_dtype_name}" if use_amp else "off"
        print(f"[train] exp={exp_name}  device={device}  world={get_world_size()}  amp={amp_tag}")
        print(f"[train] results_dir={result_dir}")
    else:
        result_dir = args.results_root / exp_name
        log_path = result_dir / "logs" / "train_log.jsonl"
        best_ckpt = result_dir / "checkpoints" / "best_model.pth"
        last_ckpt = result_dir / "checkpoints" / "last_model.pth"

    if is_dist():
        dist.barrier()  # wait for rank0 to create dirs

    # --- data ---
    train_ds, val_ds = build_datasets_from_config(cfg["data"])
    bs = cfg["training"]["batch_size"]
    nw = cfg["training"].get("num_workers", 0)
    pin = (device.type == "cuda")

    # Extra DataLoader knobs (only valid when num_workers > 0).
    # persistent_workers: keep workers alive across epochs (don't re-fork)
    #   → avoids re-opening memmap fds + re-importing torch each epoch.
    # prefetch_factor: how many batches each worker buffers ahead of GPU.
    loader_kwargs = {}
    if nw > 0:
        loader_kwargs["persistent_workers"] = bool(
            cfg["training"].get("persistent_workers", False))
        loader_kwargs["prefetch_factor"] = int(
            cfg["training"].get("prefetch_factor", 2))

    if use_ddp:
        train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True)
        val_sampler = DistributedSampler(val_ds, shuffle=False, drop_last=False)
        train_loader = DataLoader(train_ds, batch_size=bs, sampler=train_sampler,
                                  num_workers=nw, pin_memory=pin, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=bs, sampler=val_sampler,
                                num_workers=nw, pin_memory=pin, **loader_kwargs)
    else:
        train_sampler = None
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                  num_workers=nw, pin_memory=pin, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                num_workers=nw, pin_memory=pin, **loader_kwargs)
    if is_main():
        print(f"[train] train samples={len(train_ds)}, val samples={len(val_ds)}, "
              f"batch_size={bs} (per rank), effective={bs * get_world_size()}")

    # --- model ---
    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    if is_main():
        print(f"[train] params total={n_params['total']:,} "
              f"trainable={n_params['trainable']:,}")
    # Safety: per-rank GPU snapshot after model load (catches early imbalance / OOM)
    print_local_gpu_memory(prefix="after model load", device=device)
    if use_ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=False)

    # --- loss ---
    loss_fn = build_loss(cfg).to(device)
    if is_main():
        print(f"[train] perc_type={cfg['loss']['perc_type']} "
              f"lambdas=({cfg['loss']['lambda_0']}, "
              f"{cfg['loss']['lambda_1']}, {cfg['loss']['lambda_2']})")

    # --- optimizer / scheduler / scaler ---
    optimizer = optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"]
    )
    scheduler = optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=cfg["training"].get("lr_decay_gamma", 0.99)
    )
    # Only fp16 needs GradScaler; bf16 has fp32 dynamic range.
    scaler = (torch.amp.GradScaler("cuda")
              if use_amp and amp_dtype == torch.float16 else None)

    # --- resume ---
    start_epoch = 0
    if args.resume is not None:
        from src.utils import load_checkpoint
        underlying = model.module if use_ddp else model
        ckpt = load_checkpoint(args.resume, underlying, optimizer, scheduler, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        if is_main():
            print(f"[train] resumed from epoch {start_epoch}")

    num_epochs = args.max_epochs or cfg["training"]["num_epochs"]
    val_every = cfg["training"].get("val_every", 1)
    patience = int(cfg["training"].get("early_stop_patience", 0))  # 0 disables
    # Mid-epoch progress print every N batches (rank 0 only). 0 disables.
    step_log_interval = int(cfg["training"].get("step_log_interval", 500))

    best_val = float("inf")
    epochs_no_improve = 0
    t0 = time.time()
    last_val_m = None

    for epoch in range(start_epoch, num_epochs):
        if use_ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ep_start = time.time()
        if is_main():
            print(f"[{exp_name}] >>> Epoch {epoch + 1}/{num_epochs} "
                  f"[train] starting...", flush=True)
        train_m = run_epoch(
            model, train_loader, loss_fn, optimizer, scaler,
            device, train=True, use_amp=use_amp, amp_dtype=amp_dtype,
            step_log_interval=step_log_interval,
            step_log_prefix=f"[{exp_name}] ep{epoch + 1}/{num_epochs} train",
        )

        val_m = None
        if (epoch + 1) % val_every == 0:
            if is_main():
                print(f"[{exp_name}] >>> Epoch {epoch + 1}/{num_epochs} "
                      f"[val] starting...", flush=True)
            val_m = run_epoch(
                model, val_loader, loss_fn, optimizer, scaler,
                device, train=False, use_amp=use_amp, amp_dtype=amp_dtype,
                # less noisy on val: only the final-batch summary is useful
                step_log_interval=0,
            )
            improved = val_m["total"] < best_val
            if improved:
                best_val = val_m["total"]
                epochs_no_improve = 0
                if is_main():
                    underlying = model.module if use_ddp else model
                    save_checkpoint(best_ckpt, epoch, underlying, optimizer, scheduler,
                                    extra={"val_loss": best_val,
                                           "perc_type": cfg["loss"]["perc_type"]})
            else:
                epochs_no_improve += 1
            last_val_m = val_m

        scheduler.step()
        if is_main():
            underlying = model.module if use_ddp else model
            save_checkpoint(last_ckpt, epoch, underlying, optimizer, scheduler)

        # Safety: periodic empty_cache + memory snapshot every 10 epochs.
        # empty_cache fights long-run fragmentation; the print exposes leaks.
        if (epoch + 1) % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
            print_local_gpu_memory(prefix=f"after epoch {epoch + 1}", device=device)

        ep_time = time.time() - ep_start
        if is_main():
            rec = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train": train_m,
                "val": val_m,
                "time_s": ep_time,
                "best_val": best_val,
                "epochs_no_improve": epochs_no_improve,
            }
            append_jsonl(log_path, rec)

            # End-of-epoch summary, every epoch (cheap; one line).
            msg = (
                f"[{exp_name}] <<< Epoch {epoch+1:4d}/{num_epochs} done  "
                f"train: total={train_m['total']:.4f} L1={train_m['l1']:.4f} "
                f"Perc={train_m['perceptual']:.4f} TV={train_m['tv']:.4f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  t={ep_time:.1f}s"
            )
            if val_m is not None:
                msg += (
                    f"  val: total={val_m['total']:.4f} "
                    f"(best={best_val:.4f}, no_improve={epochs_no_improve})"
                )
            print(msg, flush=True)
            # Optional per-material breakdown line (fires only if HybridLoss
            # populated the per-material keys).
            if "l1_water" in train_m and train_m["l1_water"] != 0.0:
                pm = (
                    f"   train per-mat:  L1[W={train_m['l1_water']:.4f} "
                    f"Ca={train_m['l1_calcium']:.4f} I={train_m['l1_iodine']:.6f}]  "
                    f"TV[W={train_m['tv_water']:.4f} "
                    f"Ca={train_m['tv_calcium']:.4f} I={train_m['tv_iodine']:.6f}]  "
                    f"L2_W={train_m['l2_water']:.4f}  "
                    f"L2_gradW={train_m['l2_grad_water']:.4f}"
                )
                print(pm, flush=True)
            # Per-material perc breakdown (only when per_material_perc=True)
            if train_m.get("perc_water", 0.0) != 0.0:
                pp = (
                    f"   train per-mat:  Perc[W={train_m['perc_water']:.4f} "
                    f"Ca={train_m['perc_calcium']:.4f} I={train_m['perc_iodine']:.4f}]"
                )
                print(pp, flush=True)

        # --- early stopping ---
        if patience > 0 and epochs_no_improve >= patience:
            if is_main():
                print(f"[train] early stop at epoch {epoch+1} "
                      f"(no improvement for {patience} val rounds)")
            break

    total_time = time.time() - t0
    if is_main():
        summary = {
            "exp_name": exp_name,
            "perc_type": cfg["loss"]["perc_type"],
            "alpha_z": cfg["model"]["alpha_z"],
            "beta_xy": cfg["model"]["beta_xy"],
            # New sweep knobs (recorded for reproducibility)
            "alpha_water_l2": float(cfg["loss"].get("alpha_water_l2", 0.0)),
            "beta_water_tv_l2": float(cfg["loss"].get("beta_water_tv_l2", 0.0)),
            "iodine_weight": float(cfg["loss"].get("iodine_weight", 1.0)),
            "per_material_perc": bool(cfg["loss"].get("per_material_perc", False)),
            "perc_water_weight": float(cfg["loss"].get("perc_water_weight", 1.0)),
            "perc_calcium_weight": float(cfg["loss"].get("perc_calcium_weight", 1.0)),
            "perc_iodine_weight": float(cfg["loss"].get("perc_iodine_weight", 1.0)),
            "lambda_0": float(cfg["loss"]["lambda_0"]),
            "lambda_1": float(cfg["loss"]["lambda_1"]),
            "lambda_2": float(cfg["loss"]["lambda_2"]),
            "search_window_xy": int(cfg["model"].get(
                "search_window_xy", cfg["model"].get("search_window_size", 9))),
            "search_window_z": int(cfg["model"].get("search_window_z", 11)),
            "num_epochs_run": (epoch + 1) - start_epoch if not math.isnan(epoch) else 0,
            "best_val_loss": best_val,
            "total_time_s": total_time,
            "param_total": n_params["total"],
            "param_trainable": n_params["trainable"],
            "world_size": get_world_size(),
            "amp": use_amp,
        }
        dump_json(result_dir / "summary.json", summary)
        print(f"[train] done. best_val={best_val:.6f}  total_time={total_time:.1f}s")

    cleanup_ddp()
    return 0


if __name__ == "__main__":
    sys.exit(main())

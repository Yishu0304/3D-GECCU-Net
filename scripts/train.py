#!/usr/bin/env python3
"""
Train a 3D GECCU-net experiment.

Usage:
    python scripts/train.py --config configs/exp1_vgg19_baseline.yaml

Outputs go to:
    results/<exp_name>/
        ├── config_used.yaml         # resolved config (with device, etc.)
        ├── checkpoints/
        │   ├── best_model.pth
        │   └── last_model.pth
        ├── logs/
        │   └── train_log.jsonl      # one JSON line per epoch
        └── summary.json             # final summary
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_datasets_from_config  # noqa: E402
from src.losses import HybridLoss3D                   # noqa: E402
from src.models import GECCUNet3D                     # noqa: E402
from src.utils import (                               # noqa: E402
    append_jsonl, count_parameters, dump_json, get_device,
    load_config, make_result_dir, save_checkpoint, save_config, set_seed,
)


def build_model(cfg: dict) -> GECCUNet3D:
    m = cfg["model"]
    data = cfg["data"]
    return GECCUNet3D(
        in_channels=data["num_energy_bins"],
        out_channels=data["num_materials"],
        encoder_channels=tuple(m["encoder_channels"]),
        decoder_channels=tuple(m["decoder_channels"]),
        search_window_size=m["search_window_size"],
        num_neighbors=m["num_neighbors"],
        ecc_hidden_dim=m["ecc_hidden_dim"],
        alpha_z=m["alpha_z"],
        beta_xy=m["beta_xy"],
    )


def build_loss(cfg: dict) -> HybridLoss3D:
    lc = cfg["loss"]
    return HybridLoss3D(
        lambda_0=lc["lambda_0"],
        lambda_1=lc["lambda_1"],
        lambda_2=lc["lambda_2"],
        tv_lambda=lc["tv_lambda"],
        perc_type=lc["perc_type"],
        num_sample_slices=lc.get("num_sample_slices", 8),
    )


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()
    totals = {"total": 0.0, "l1": 0.0, "tv": 0.0, "perceptual": 0.0}
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss, metrics = loss_fn(outputs, targets)
            if train:
                loss.backward()
                optimizer.step()
            for k in totals:
                totals[k] += metrics[k]
            n += 1
    if n == 0:
        return totals
    return {k: v / n for k, v in totals.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results-root", type=Path,
                        default=PROJECT_ROOT / "results")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Optional checkpoint path to resume from")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Override num_epochs from config (useful for debugging)")
    parser.add_argument("--device", type=str, default=None,
                        choices=["cuda", "mps", "cpu", "auto"],
                        help="Override device from config. Use 'cpu' on Mac "
                             "(MPS doesn't support Conv3D as of torch 2.2).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    # --- device ---
    dev_cfg = args.device or cfg["training"].get("device", "auto")
    device = get_device(None if dev_cfg == "auto" else dev_cfg)
    cfg["training"]["resolved_device"] = str(device)

    # --- result dir ---
    exp_name = cfg["exp_name"]
    result_dir = make_result_dir(args.results_root, exp_name, overwrite=True)
    save_config(cfg, result_dir / "config_used.yaml")
    log_path = result_dir / "logs" / "train_log.jsonl"
    best_ckpt = result_dir / "checkpoints" / "best_model.pth"
    last_ckpt = result_dir / "checkpoints" / "last_model.pth"

    print(f"[train] exp={exp_name}  device={device}")
    print(f"[train] results_dir={result_dir}")

    # --- data ---
    train_ds, val_ds = build_datasets_from_config(cfg["data"])
    bs = cfg["training"]["batch_size"]
    nw = cfg["training"].get("num_workers", 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=nw, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=nw, pin_memory=(device.type == "cuda"))
    print(f"[train] train patches={len(train_ds)}, val patches={len(val_ds)}")

    # --- model ---
    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    print(f"[train] params total={n_params['total']:,} "
          f"trainable={n_params['trainable']:,}")

    # --- loss ---
    loss_fn = build_loss(cfg).to(device)
    print(f"[train] perc_type={cfg['loss']['perc_type']} "
          f"lambda_0={cfg['loss']['lambda_0']} "
          f"lambda_1={cfg['loss']['lambda_1']} "
          f"lambda_2={cfg['loss']['lambda_2']}")

    # --- optimizer / scheduler ---
    optimizer = optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"]
    )
    scheduler = optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=cfg["training"].get("lr_decay_gamma", 0.99)
    )

    # --- resume ---
    start_epoch = 0
    if args.resume is not None:
        from src.utils import load_checkpoint
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"[train] resumed from epoch {start_epoch}")

    num_epochs = args.max_epochs or cfg["training"]["num_epochs"]
    val_every = cfg["training"].get("val_every", 1)

    best_val = float("inf")
    t0 = time.time()

    for epoch in range(start_epoch, num_epochs):
        ep_start = time.time()
        train_m = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True)

        val_m = None
        if (epoch + 1) % val_every == 0:
            val_m = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
            if val_m["total"] < best_val:
                best_val = val_m["total"]
                save_checkpoint(best_ckpt, epoch, model, optimizer, scheduler,
                                extra={"val_loss": best_val,
                                       "perc_type": cfg["loss"]["perc_type"]})

        scheduler.step()
        save_checkpoint(last_ckpt, epoch, model, optimizer, scheduler)

        ep_time = time.time() - ep_start
        rec = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_m,
            "val": val_m,
            "time_s": ep_time,
        }
        append_jsonl(log_path, rec)

        if (epoch + 1) % 10 == 0 or epoch == 0 or val_m is not None:
            msg = (
                f"[{exp_name}] Epoch {epoch+1:4d}/{num_epochs}  "
                f"train: total={train_m['total']:.4f} L1={train_m['l1']:.4f} "
                f"Perc={train_m['perceptual']:.4f} TV={train_m['tv']:.4f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  t={ep_time:.1f}s"
            )
            if val_m is not None:
                msg += (
                    f"  val: total={val_m['total']:.4f} L1={val_m['l1']:.4f} "
                    f"Perc={val_m['perceptual']:.4f} TV={val_m['tv']:.4f}"
                )
            print(msg)

    total_time = time.time() - t0
    summary = {
        "exp_name": exp_name,
        "perc_type": cfg["loss"]["perc_type"],
        "alpha_z": cfg["model"]["alpha_z"],
        "beta_xy": cfg["model"]["beta_xy"],
        "num_epochs_run": num_epochs - start_epoch,
        "best_val_loss": best_val,
        "total_time_s": total_time,
        "param_total": n_params["total"],
        "param_trainable": n_params["trainable"],
    }
    dump_json(result_dir / "summary.json", summary)
    print(f"[train] done. best_val={best_val:.6f}  total_time={total_time:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

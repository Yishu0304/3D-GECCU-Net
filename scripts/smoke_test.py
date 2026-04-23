#!/usr/bin/env python3
"""
Smoke test for 3D_GECCU_net.

Runs WITHOUT real data. Uses random tensors to verify:
  1. Model builds with both isotropic (1,1) and z-weighted (1,9) distances
  2. Non-local offset selection actually biases toward z-direction
  3. All 4 perceptual loss variants forward and backward correctly
  4. Loss magnitudes (to inform lambda_1 tuning)
  5. One full optimizer step on a tiny model doesn't crash

Run from project root:
    python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

# Make `src` importable when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import HybridLoss3D, PERC_TYPES  # noqa: E402
from src.models import GECCUNet3D, NonLocalFeatureExtractor3D  # noqa: E402
from src.utils import count_parameters, get_device, set_seed  # noqa: E402


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def check_nonlocal_offsets(verbose: bool = True) -> bool:
    """Verify weighted distance actually biases selection toward z-axis."""
    section("1. Non-local offset distribution")
    all_ok = True

    print("\n[a] Isotropic (alpha_z=1, beta_xy=1) — original behavior:")
    nl_iso = NonLocalFeatureExtractor3D(
        in_channels=8, out_channels=8, search_window_size=9, num_neighbors=20,
        alpha_z=1.0, beta_xy=1.0, verbose=True,
    )
    off_iso = nl_iso.offsets_tensor.numpy()
    mean_dz_iso = float(np.abs(off_iso[:, 0]).mean())
    mean_dxy_iso = float(np.abs(off_iso[:, 1:]).mean())

    print("\n[b] Z-weighted (alpha_z=1, beta_xy=9) — new default:")
    nl_new = NonLocalFeatureExtractor3D(
        in_channels=8, out_channels=8, search_window_size=9, num_neighbors=20,
        alpha_z=1.0, beta_xy=9.0, verbose=True,
    )
    off_new = nl_new.offsets_tensor.numpy()
    mean_dz_new = float(np.abs(off_new[:, 0]).mean())
    mean_dxy_new = float(np.abs(off_new[:, 1:]).mean())

    if verbose:
        print("\n    Side-by-side selected offsets (dz, dy, dx):")
        print(f"    {'idx':>3} | {'isotropic':>14s} | {'z-weighted':>14s}")
        print("    " + "-" * 40)
        for i in range(len(off_iso)):
            a = tuple(int(x) for x in off_iso[i])
            b = tuple(int(x) for x in off_new[i])
            print(f"    {i:>3} | {str(a):>14s} | {str(b):>14s}")

    # Expect: z-weighted has clearly larger mean |dz| and clearly smaller mean |dxy|
    if mean_dz_new > mean_dz_iso and mean_dxy_new < mean_dxy_iso:
        print(
            f"\n    ✓ z-weighted shifts selection to z-axis "
            f"(mean|dz|: {mean_dz_iso:.2f} → {mean_dz_new:.2f}; "
            f"mean|dxy|: {mean_dxy_iso:.2f} → {mean_dxy_new:.2f})"
        )
    else:
        print("    ✗ z-weighting did NOT change selection as expected!")
        all_ok = False

    return all_ok


def check_all_losses(device: torch.device) -> bool:
    """Build each perceptual-loss variant, forward+backward, report magnitudes."""
    section("2. All 4+1 perceptual loss variants: forward + backward")
    all_ok = True

    # Small fake volumes in [0, 1]
    B, K, D, H, W = 2, 3, 16, 64, 64
    pred_template = torch.rand(B, K, D, H, W, device=device)
    gt = torch.rand(B, K, D, H, W, device=device)

    rows = []
    for perc_type in PERC_TYPES:
        pred = pred_template.clone().requires_grad_(True)
        try:
            loss_fn = HybridLoss3D(
                lambda_0=1.0, lambda_1=1.0, lambda_2=0.0,  # lambda_1=1 to see raw perc magnitude
                tv_lambda=0.5, perc_type=perc_type, num_sample_slices=4,
            ).to(device)
            total, metrics = loss_fn(pred, gt)
            total.backward()
            grad_ok = pred.grad is not None and torch.isfinite(pred.grad).all()
            rows.append((perc_type, metrics["l1"], metrics["perceptual"],
                         metrics["tv"], "OK" if grad_ok else "NO-GRAD"))
            if not grad_ok:
                all_ok = False
            # Free memory
            del loss_fn, total, metrics
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ✗ {perc_type}: FAILED")
            traceback.print_exc()
            rows.append((perc_type, "-", "-", "-", f"ERROR: {e.__class__.__name__}"))
            all_ok = False

    print(f"\n    {'perc_type':<20s} | {'L1':>8s} | {'Perc':>10s} | {'TV':>8s} | Status")
    print("    " + "-" * 65)
    for row in rows:
        n, l1, pc, tv, st = row
        l1s = f"{l1:.4f}" if isinstance(l1, float) else str(l1)
        pcs = f"{pc:.4f}" if isinstance(pc, float) else str(pc)
        tvs = f"{tv:.4f}" if isinstance(tv, float) else str(tv)
        print(f"    {n:<20s} | {l1s:>8s} | {pcs:>10s} | {tvs:>8s} | {st}")

    print("\n    NOTE: Perc magnitude above is RAW (lambda_1=1). To balance with")
    print("          L1 in final training, set lambda_1 so (lambda_1 × Perc) is")
    print("          roughly 0.1~1x of (lambda_0 × L1).")

    return all_ok


def check_full_model_step(device: torch.device) -> bool:
    """Build the full GECCU net (tiny), do one optimizer step."""
    section("3. Tiny full GECCU-net: forward + backward + optimizer step")
    all_ok = True

    try:
        model = GECCUNet3D(
            in_channels=3, out_channels=3,
            encoder_channels=[8, 16, 32, 64, 128],  # tiny, for smoke test
            decoder_channels=[64, 32, 16, 8],
            search_window_size=7, num_neighbors=10, ecc_hidden_dim=16,
            alpha_z=1.0, beta_xy=9.0,
        ).to(device)
        n_params = count_parameters(model)
        print(f"  Tiny model params: total={n_params['total']:,}, "
              f"trainable={n_params['trainable']:,}")

        loss_fn = HybridLoss3D(
            lambda_0=1.0, lambda_1=0.01, lambda_2=0.13,
            tv_lambda=0.5, perc_type="vgg19_naive", num_sample_slices=4,
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=1e-4)

        x = torch.rand(1, 3, 16, 32, 32, device=device)
        y = torch.rand(1, 3, 16, 32, 32, device=device)

        model.train()
        optimizer.zero_grad()
        out = model(x)
        assert out.shape == y.shape, f"shape mismatch: {out.shape} vs {y.shape}"
        total, metrics = loss_fn(out, y)
        total.backward()

        # Check all trainable params got finite grads
        n_with_grad = 0
        n_bad_grad = 0
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                n_with_grad += 1
                if not torch.isfinite(p.grad).all():
                    n_bad_grad += 1
        optimizer.step()

        print(f"  ✓ forward: out shape {tuple(out.shape)}")
        print(f"  ✓ backward: {n_with_grad} params have grads, "
              f"{n_bad_grad} have non-finite grads")
        print(f"  ✓ optimizer.step() OK")
        print(f"  loss magnitudes: total={metrics['total']:.4f}, "
              f"L1={metrics['l1']:.4f}, Perc={metrics['perceptual']:.4f}, "
              f"TV={metrics['tv']:.4f}")

        if n_bad_grad > 0:
            all_ok = False

        del model, loss_fn, optimizer, x, y, out
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        traceback.print_exc()
        all_ok = False

    return all_ok


def main() -> int:
    set_seed(42)
    # Force CPU for the smoke test: it's small and Apple MPS has known bugs with
    # some 5D tensor ops (`aten::mean.dim` with axis > 3). Real training can use
    # CUDA/MPS once kernels cover 5D — configs expose device='auto' for that.
    device = torch.device("cpu")
    print(f"Using device: {device}  (smoke test forced to CPU)")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    ok1 = check_nonlocal_offsets()
    ok2 = check_all_losses(device)
    ok3 = check_full_model_step(device)

    section("SUMMARY")
    print(f"  [1] Non-local z-bias:         {'✓ PASS' if ok1 else '✗ FAIL'}")
    print(f"  [2] All perceptual variants:  {'✓ PASS' if ok2 else '✗ FAIL'}")
    print(f"  [3] Full model one-step:      {'✓ PASS' if ok3 else '✗ FAIL'}")

    if ok1 and ok2 and ok3:
        print("\n  All smoke tests PASSED — ready for data.")
        return 0
    print("\n  Some smoke tests FAILED — see output above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

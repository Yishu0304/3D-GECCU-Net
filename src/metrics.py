"""
Evaluation metrics for 3D material decomposition.

All metric functions accept numpy arrays in shape (k, D, H, W) for a single
volume or (B, k, D, H, W) for a batch. They return a float (or dict of floats
per material channel).

Exports:
    compute_rmse / compute_mae          -- numerical accuracy
    compute_psnr                         -- overall image quality
    compute_ssim_3d                      -- structural similarity (slice-averaged)
    compute_lpips_eval                   -- perceptual similarity (paper's metric)
    compute_edge_l1                      -- gradient-domain L1 (edge preservation)
    compute_tv_3d                        -- noise indicator
    evaluate_all                         -- computes all metrics and returns dict
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn


def _as_volume(x: np.ndarray) -> np.ndarray:
    """Drop batch dim if present. Returns (k, D, H, W)."""
    if x.ndim == 5:
        if x.shape[0] != 1:
            raise ValueError(
                f"Expected batch=1 or (k,D,H,W); got shape {x.shape}. "
                f"Call per-sample if you have batch > 1."
            )
        return x[0]
    if x.ndim == 4:
        return x
    raise ValueError(f"Unexpected shape {x.shape}; want (k,D,H,W) or (1,k,D,H,W)")


# ---------------------------------------------------------------------------
# Numerical accuracy
# ---------------------------------------------------------------------------
def compute_rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    """RMSE over all voxels of all materials."""
    pred = _as_volume(pred).astype(np.float64)
    gt = _as_volume(gt).astype(np.float64)
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """MAE over all voxels of all materials."""
    pred = _as_volume(pred).astype(np.float64)
    gt = _as_volume(gt).astype(np.float64)
    return float(np.mean(np.abs(pred - gt)))


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------
def compute_psnr(pred: np.ndarray, gt: np.ndarray,
                 data_range: Optional[float] = None) -> float:
    """PSNR in dB.

    data_range defaults to gt.max() - gt.min().
    """
    pred = _as_volume(pred).astype(np.float64)
    gt = _as_volume(gt).astype(np.float64)
    mse = float(np.mean((pred - gt) ** 2))
    if mse <= 0:
        return float("inf")
    if data_range is None:
        data_range = float(gt.max() - gt.min())
        if data_range <= 0:
            data_range = 1.0
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


# ---------------------------------------------------------------------------
# SSIM (slice-averaged, per-material)
# ---------------------------------------------------------------------------
def compute_ssim_3d(pred: np.ndarray, gt: np.ndarray,
                    data_range: Optional[float] = None) -> float:
    """Average SSIM across axial slices (z-slices) and material channels."""
    pred = _as_volume(pred).astype(np.float64)
    gt = _as_volume(gt).astype(np.float64)
    k, D, H, W = pred.shape
    if data_range is None:
        data_range = float(gt.max() - gt.min())
        if data_range <= 0:
            data_range = 1.0
    vals = []
    for ki in range(k):
        for di in range(D):
            p = pred[ki, di]
            g = gt[ki, di]
            # skimage needs at least 7x7 window by default (win_size=7)
            if min(p.shape) < 7:
                continue
            vals.append(ssim_fn(p, g, data_range=data_range))
    if not vals:
        return float("nan")
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# LPIPS (eval-time perceptual similarity)
# ---------------------------------------------------------------------------
def compute_lpips_eval(pred: np.ndarray, gt: np.ndarray,
                       net: str = "alex",
                       num_slices: int = 16,
                       device: str = "cpu") -> float:
    """Slice-averaged LPIPS (Zhang et al. 2018) as an evaluation metric.

    IMPORTANT: Use a BACKBONE DIFFERENT from the one used as training loss
    to avoid self-referential bias. E.g., if training used lpips_alex,
    evaluate with net='vgg', and vice versa.

    Expects pred/gt in approximately [0, 1].
    """
    import torch
    import lpips

    lpips_fn = lpips.LPIPS(net=net, verbose=False).to(device)
    lpips_fn.eval()
    for p in lpips_fn.parameters():
        p.requires_grad = False

    pred = _as_volume(pred).astype(np.float32)
    gt = _as_volume(gt).astype(np.float32)
    k, D, H, W = pred.shape

    # Use all z-slices up to num_slices
    slice_indices = np.linspace(0, D - 1, min(D, num_slices)).astype(int)

    def to_3ch_signed(x: np.ndarray) -> "torch.Tensor":
        # x: (k, H, W)
        t = torch.from_numpy(x).to(device)
        if k == 1:
            t = t.repeat(3, 1, 1)
        elif k == 2:
            t = torch.cat([t, t[:1]], dim=0)
        elif k > 3:
            t = t[:3]
        t = t.clamp(0.0, 1.0) * 2.0 - 1.0
        return t.unsqueeze(0)  # (1, 3, H, W)

    total = 0.0
    n = 0
    with torch.no_grad():
        for d_idx in slice_indices:
            p = to_3ch_signed(pred[:, d_idx])
            g = to_3ch_signed(gt[:, d_idx])
            d = lpips_fn(p, g).item()
            total += d
            n += 1
    return float(total / max(n, 1))


# ---------------------------------------------------------------------------
# Gradient-domain L1 (edge preservation)
# ---------------------------------------------------------------------------
def compute_edge_l1(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean absolute difference of gradient magnitudes.

    Lower means better edge preservation.
    """
    pred = _as_volume(pred).astype(np.float64)
    gt = _as_volume(gt).astype(np.float64)

    def grad_mag(v: np.ndarray) -> np.ndarray:
        # v: (k, D, H, W) -> (k, D, H, W)
        gz = np.zeros_like(v)
        gy = np.zeros_like(v)
        gx = np.zeros_like(v)
        gz[:, 1:] = v[:, 1:] - v[:, :-1]
        gy[:, :, 1:] = v[:, :, 1:] - v[:, :, :-1]
        gx[:, :, :, 1:] = v[:, :, :, 1:] - v[:, :, :, :-1]
        return np.sqrt(gz ** 2 + gy ** 2 + gx ** 2 + 1e-12)

    gp = grad_mag(pred)
    gg = grad_mag(gt)
    return float(np.mean(np.abs(gp - gg)))


# ---------------------------------------------------------------------------
# TV (noise indicator)
# ---------------------------------------------------------------------------
def compute_tv_3d(v: np.ndarray) -> float:
    """Total variation (mean absolute gradient) of a single volume.

    Compare pred TV with gt TV: if pred TV is too small, output is over-smoothed.
    """
    v = _as_volume(v).astype(np.float64)
    dz = np.abs(v[:, 1:] - v[:, :-1]).mean()
    dy = np.abs(v[:, :, 1:] - v[:, :, :-1]).mean()
    dx = np.abs(v[:, :, :, 1:] - v[:, :, :, :-1]).mean()
    return float(dz + dy + dx)


# ---------------------------------------------------------------------------
# Convenience: compute everything
# ---------------------------------------------------------------------------
def evaluate_all(pred: np.ndarray, gt: np.ndarray, *,
                 lpips_eval_net: Optional[str] = "alex",
                 lpips_eval_device: str = "cpu") -> Dict[str, float]:
    """Compute all metrics. Set lpips_eval_net=None to skip LPIPS-eval."""
    metrics = {
        "rmse": compute_rmse(pred, gt),
        "mae": compute_mae(pred, gt),
        "psnr": compute_psnr(pred, gt),
        "ssim": compute_ssim_3d(pred, gt),
        "edge_l1": compute_edge_l1(pred, gt),
        "tv_pred": compute_tv_3d(pred),
        "tv_gt": compute_tv_3d(gt),
    }
    if lpips_eval_net is not None:
        try:
            metrics[f"lpips_{lpips_eval_net}"] = compute_lpips_eval(
                pred, gt, net=lpips_eval_net, device=lpips_eval_device
            )
        except Exception as e:
            metrics[f"lpips_{lpips_eval_net}"] = float("nan")
            print(f"[metrics] LPIPS eval failed: {e}")
    return metrics

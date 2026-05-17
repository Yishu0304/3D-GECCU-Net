"""
Loss functions for 2D-backbone GECCU-net (paper-faithful).

Paper formula (Shi et al. MBEC 2024):
    L_hybrid = lambda_0 * L_1 + lambda_1 * L_perceptual + lambda_2 * L_TV

Our implementation extends it with:
  - Per-material L1 / TV (so each channel contributes meaningfully despite
    very different value ranges: water ~1.2, calcium ~0.13, iodine ~3e-4).
  - `iodine_weight` multiplier on the iodine channel's L1 and TV (sweep knob
    for boosting the under-represented iodine signal).
  - Additive water L2 inside L1 (sweep knob for stabilizing the soft-tissue
    channel which has the largest residual variance).
  - Per-material vmax normalization for LPIPS input (each channel spans the
    full [-1, 1] range, so AlexNet sees real iodine signal).

Loss formula:
    L1_total = L1(W) + L1(Ca) + iodine_weight * L1(I) + alpha_water_l2 * L2(W)
    TV_total = TV(W) + TV(Ca) + iodine_weight * TV(I)
    L = lambda_0 * L1_total + lambda_1 * L_perceptual + lambda_2 * TV_total

Channel order is (water=0, calcium=1, iodine=2).

Exports:
    TVLoss2D               -- 2D Total Variation (paper's TV; no z term)
    PerceptualLoss3D       -- naive VGG-19 feature MSE (paper-original baseline)
    LPIPSLoss3D            -- Zhang et al. 2018 LPIPS, slice-based
    HybridLoss3D           -- new paper-faithful hybrid loss with sweep knobs
    HybridLoss2D           -- alias for HybridLoss3D
    TVLoss3D               -- alias for TVLoss2D (backward compat)

All perceptual losses are slice-based: we sample up to N axial slices from
the 3D volume and apply the 2D perceptual metric per slice, then average.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.constants import (
    CH_WATER,
    CH_CALCIUM,
    CH_IODINE,
    PER_MATERIAL_VMAX as _PER_MATERIAL_VMAX,
)


# ---------------------------------------------------------------------------
# 2D TV Loss (paper-faithful; no z term)
# ---------------------------------------------------------------------------
class TVLoss2D(nn.Module):
    """2D Total Variation loss.

    TV(I) = mean(|dI/dy| + |dI/dx|)   (paper Eq. 5)
    Combines TV of prediction and TV of residual, balanced by lambda_tv.

    Accepts (B, C, D, H, W) input (treats D as part of batch).
    """

    def __init__(self, lambda_tv: float = 0.5):
        super().__init__()
        self.lambda_tv = lambda_tv

    @staticmethod
    def _tv(x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W) — treat D as batch; TV is in-plane only
        diff_h = torch.abs(x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).mean()
        diff_w = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).mean()
        return diff_h + diff_w

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        tv_pred = self._tv(pred)
        tv_residual = self._tv(pred - gt)
        return self.lambda_tv * tv_pred + (1 - self.lambda_tv) * tv_residual


# ---------------------------------------------------------------------------
# Helpers for per-material loss components
# ---------------------------------------------------------------------------
def _l1_channel(pred: torch.Tensor, gt: torch.Tensor, c: int) -> torch.Tensor:
    """Per-channel L1: mean |pred - gt| over (B, D, H, W) for channel c."""
    return (pred[:, c] - gt[:, c]).abs().mean()


def _l2_channel(pred: torch.Tensor, gt: torch.Tensor, c: int) -> torch.Tensor:
    """Per-channel L2 (squared mean): mean (pred - gt)^2."""
    return ((pred[:, c] - gt[:, c]) ** 2).mean()


def _tv_pred_residual_l2(pred_c: torch.Tensor, gt_c: torch.Tensor
                         ) -> torch.Tensor:
    """L2 of TV-residual for a single channel.

    Computes mean[(d_y(pred-gt))^2 + (d_x(pred-gt))^2].
    Used as the additive "water grad-L2" penalty inside TV_total.
    """
    res = pred_c - gt_c                     # (B, D, H, W)
    dy = res[:, :, 1:, :] - res[:, :, :-1, :]
    dx = res[:, :, :, 1:] - res[:, :, :, :-1]
    return (dy.pow(2).mean() + dx.pow(2).mean())


# ---------------------------------------------------------------------------
# Baseline: naive VGG-19 feature MSE (paper-original perceptual loss)
# ---------------------------------------------------------------------------
class PerceptualLoss3D(nn.Module):
    """Slice-based naive VGG-19 feature MSE (paper-original, no calibration).

    Matches paper Eq. 6: features at VGG-19 layers 1, 3, 7, 15 with
    element-wise MSE, no L2-normalization, no learned per-channel weights.

    For 3-channel material input, no per-material vmax normalization is
    applied here (raw values fed directly to VGG, matching paper's "dataset
    standardization" pipeline upstream — currently we don't standardize).
    """

    def __init__(self, num_sample_slices: int = 8):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.slice1 = nn.Sequential(*[vgg[i] for i in range(2)])
        self.slice2 = nn.Sequential(*[vgg[i] for i in range(2, 4)])
        self.slice3 = nn.Sequential(*[vgg[i] for i in range(4, 8)])
        self.slice4 = nn.Sequential(*[vgg[i] for i in range(8, 16)])

        for p in self.parameters():
            p.requires_grad = False
        self.num_sample_slices = num_sample_slices

    def _extract(self, x: torch.Tensor):
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        return [h1, h2, h3, h4]

    @staticmethod
    def _prepare(x: torch.Tensor) -> torch.Tensor:
        """Make slice into 3-channel 2D tensor suitable for VGG."""
        C = x.shape[1]
        if C == 1:
            x = x.repeat(1, 3, 1, 1)
        elif C == 2:
            x = torch.cat([x, x[:, :1]], dim=1)
        elif C > 3:
            x = x[:, :3]
        return x

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, _k, D, _H, _W = pred.shape
        num_slices = min(D, self.num_sample_slices)
        slice_indices = torch.linspace(0, D - 1, num_slices).long()

        total = pred.new_zeros(())
        for s_idx in slice_indices:
            ps = self._prepare(pred[:, :, s_idx, :, :])
            gs = self._prepare(gt[:, :, s_idx, :, :])
            pf = self._extract(ps)
            gf = self._extract(gs)
            for p, g in zip(pf, gf):
                _B, c, h, w = p.shape[0], p.shape[1], p.shape[2], p.shape[3]
                total = total + F.mse_loss(p, g) / (c * h * w)

        return total / num_slices


# ---------------------------------------------------------------------------
# LPIPS (Zhang et al. 2018), slice-based, with per-material vmax normalization
# ---------------------------------------------------------------------------
class LPIPSLoss3D(nn.Module):
    """Slice-based LPIPS loss for 3D volumes.

    Uses the `lpips` package (pip install lpips). LPIPS expects input in
    [-1, 1]; for 3-material input (water, calcium, iodine), each channel is
    normalized independently by its paper-specified display vmax so all
    three materials span the full [-1, 1] range. Without this, iodine
    (vmax=3e-4) would collapse to ~constant -1 and AlexNet would see no
    iodine signal.

    Args:
        net: backbone - 'vgg', 'alex', or 'squeeze'
        use_calibration: True -> full LPIPS with learned linear weights w
                         False -> off-the-shelf deep feature distance (no w)
        num_sample_slices: max axial slices to sample per volume
        per_material_vmax: per-channel vmax used to normalize material maps
            into [-1, 1]. Default = paper's display-window values
            (water=1.2, calcium=0.13, iodine=3e-4).
    """

    VALID_NETS = {"vgg", "alex", "squeeze"}

    def __init__(self, net: str = "alex", use_calibration: bool = True,
                 num_sample_slices: int = 8,
                 per_material_vmax: Tuple[float, float, float] = _PER_MATERIAL_VMAX):
        super().__init__()
        if net not in self.VALID_NETS:
            raise ValueError(f"net must be one of {self.VALID_NETS}, got {net!r}")

        import lpips  # imported here so module only needed when class is used
        self.lpips_fn = lpips.LPIPS(net=net, lpips=use_calibration, verbose=False)
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.net = net
        self.use_calibration = use_calibration
        self.num_sample_slices = num_sample_slices
        # register vmax as buffer so it follows .to(device)
        vmax = torch.tensor(per_material_vmax, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("vmax", vmax)

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) for one slice
        C = x.shape[1]
        if C == 3 and self.vmax.shape[1] == 3:
            # Per-material vmax normalization (paper-aligned for material maps)
            x = (x / self.vmax).clamp(0.0, 1.0) * 2.0 - 1.0
            return x

        # Fallback: pad to 3 channels and clamp to [-1, 1]
        if C == 1:
            x = x.repeat(1, 3, 1, 1)
        elif C == 2:
            zero = torch.zeros_like(x[:, :1])
            x = torch.cat([x, zero], dim=1)
        elif C > 3:
            x = x[:, :3]
        x = x.clamp(0.0, 1.0) * 2.0 - 1.0
        return x

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, _k, D, _H, _W = pred.shape
        num_slices = min(D, self.num_sample_slices)
        slice_indices = torch.linspace(0, D - 1, num_slices).long()

        total = pred.new_zeros(())
        for s_idx in slice_indices:
            ps = self._prepare(pred[:, :, s_idx, :, :])
            gs = self._prepare(gt[:, :, s_idx, :, :])
            d = self.lpips_fn(ps, gs).mean()
            total = total + d
        return total / num_slices


# ---------------------------------------------------------------------------
# Per-material LPIPS (one LPIPS call per material, single channel replicated)
# ---------------------------------------------------------------------------
class PerMaterialLPIPSLoss3D(nn.Module):
    """LPIPS computed independently for each material channel.

    Each material is treated as a single-channel grayscale image, normalized
    by its own paper-vmax, then replicated to 3 channels for AlexNet input.
    The 3 materials are batched into a single LPIPS call per slice (saves
    GPU launch overhead) and split back per material.

    Returns a dict of per-material LPIPS values via forward; HybridLoss3D
    combines them with per-material perc weights.

    Compute cost: ~3x of combined LPIPSLoss3D (same FLOPs, batched).
    """

    VALID_NETS = {"vgg", "alex", "squeeze"}

    def __init__(self, net: str = "alex", use_calibration: bool = True,
                 num_sample_slices: int = 8,
                 per_material_vmax: Tuple[float, float, float] = _PER_MATERIAL_VMAX):
        super().__init__()
        if net not in self.VALID_NETS:
            raise ValueError(f"net must be one of {self.VALID_NETS}, got {net!r}")

        import lpips
        self.lpips_fn = lpips.LPIPS(net=net, lpips=use_calibration, verbose=False)
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.net = net
        self.use_calibration = use_calibration
        self.num_sample_slices = num_sample_slices
        vmax = torch.tensor(per_material_vmax, dtype=torch.float32).view(-1)
        self.register_buffer("vmax", vmax)   # shape (k,)

    def _prepare_one_channel(self, x_chan: torch.Tensor, vmax: torch.Tensor
                             ) -> torch.Tensor:
        """x_chan: (B, 1, H, W). Normalize then replicate single channel to RGB."""
        x = (x_chan / vmax).clamp(0.0, 1.0) * 2.0 - 1.0
        return x.repeat(1, 3, 1, 1)

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> list[torch.Tensor]:
        """Returns list of length k (per-material LPIPS scalars)."""
        B, k, D, _H, _W = pred.shape
        num_slices = min(D, self.num_sample_slices)
        slice_indices = torch.linspace(0, D - 1, num_slices).long()

        per_mat = [pred.new_zeros(()) for _ in range(k)]

        for s_idx in slice_indices:
            # Batch all materials into one LPIPS call: (k*B, 3, H, W)
            p_slices, g_slices = [], []
            for ch in range(k):
                p_slices.append(self._prepare_one_channel(
                    pred[:, ch:ch + 1, s_idx, :, :], self.vmax[ch]))
                g_slices.append(self._prepare_one_channel(
                    gt[:, ch:ch + 1, s_idx, :, :], self.vmax[ch]))
            ps_batched = torch.cat(p_slices, dim=0)
            gs_batched = torch.cat(g_slices, dim=0)
            d_all = self.lpips_fn(ps_batched, gs_batched)   # (k*B, 1, 1, 1)
            d_flat = d_all.view(k, B, -1).mean(dim=(1, 2))  # (k,)
            for ch in range(k):
                per_mat[ch] = per_mat[ch] + d_flat[ch]

        return [v / num_slices for v in per_mat]


# ---------------------------------------------------------------------------
# Hybrid loss factory
# ---------------------------------------------------------------------------
PERC_TYPES = (
    "vgg19_naive",
    "lpips_vgg",
    "lpips_alex",
    "lpips_squeeze",
    "lpips_vgg_nocal",
)


def build_perceptual_loss(perc_type: str, num_sample_slices: int = 8,
                          per_material_vmax: Tuple[float, float, float] = _PER_MATERIAL_VMAX
                          ) -> nn.Module:
    """Factory for perceptual loss modules.

    `per_material_vmax` controls per-channel normalization for LPIPS input
    (each channel mapped to [-1, 1] using its own vmax). Default is paper's
    mass-density display window (water=1.2, calcium=0.13, iodine=3e-4).
    For volume-fraction training, pass (1.0, 0.041, 6.1e-5) instead.
    """
    if perc_type == "vgg19_naive":
        return PerceptualLoss3D(num_sample_slices=num_sample_slices)
    if perc_type == "lpips_vgg":
        return LPIPSLoss3D(net="vgg", use_calibration=True,
                           num_sample_slices=num_sample_slices,
                           per_material_vmax=per_material_vmax)
    if perc_type == "lpips_alex":
        return LPIPSLoss3D(net="alex", use_calibration=True,
                           num_sample_slices=num_sample_slices,
                           per_material_vmax=per_material_vmax)
    if perc_type == "lpips_squeeze":
        return LPIPSLoss3D(net="squeeze", use_calibration=True,
                           num_sample_slices=num_sample_slices,
                           per_material_vmax=per_material_vmax)
    if perc_type == "lpips_vgg_nocal":
        return LPIPSLoss3D(net="vgg", use_calibration=False,
                           num_sample_slices=num_sample_slices,
                           per_material_vmax=per_material_vmax)
    raise ValueError(
        f"Unknown perc_type {perc_type!r}. Must be one of {PERC_TYPES}"
    )


# ---------------------------------------------------------------------------
# Hybrid loss (per-material L1/TV + water L2 + iodine reweighting)
# ---------------------------------------------------------------------------
class HybridLoss3D(nn.Module):
    """Per-material hybrid loss with sweep knobs.

        L1_total = L1(W) + L1(Ca) + iodine_weight * L1(I) + alpha_water_l2 * L2(W)
        TV_total = TV(W) + TV(Ca) + iodine_weight * TV(I)
        L = lambda_0 * L1_total + lambda_1 * Perceptual + lambda_2 * TV_total

    Channel order: (water=0, calcium=1, iodine=2).

    The TV term per material uses the paper's blended form:
        TV_M = lam * TV(pred_M) + (1-lam) * TV(pred_M - gt_M)
    where lam = `tv_lambda` (default 0.5, paper).

    Sweep knobs:
        alpha_water_l2: coefficient on the additive L2(water) inside L1_total.
        iodine_weight: multiplier on the iodine channel's L1 and TV terms.
    """

    def __init__(
        self,
        lambda_0: float = 1.0,
        lambda_1: float = 0.0025,
        lambda_2: float = 0.13,
        tv_lambda: float = 0.5,
        perc_type: str = "lpips_alex",
        num_sample_slices: int = 8,
        alpha_water_l2: float = 0.0,
        beta_water_tv_l2: float = 0.0,
        iodine_weight: float = 1.0,
        per_material_perc: bool = False,
        perc_water_weight: float = 1.0,
        perc_calcium_weight: float = 1.0,
        perc_iodine_weight: float = 1.0,
        per_material_vmax: Tuple[float, float, float] = _PER_MATERIAL_VMAX,
    ):
        super().__init__()
        self.lambda_0 = float(lambda_0)
        self.lambda_1 = float(lambda_1)
        self.lambda_2 = float(lambda_2)
        self.tv_lambda = float(tv_lambda)
        self.alpha_water_l2 = float(alpha_water_l2)
        self.beta_water_tv_l2 = float(beta_water_tv_l2)
        self.iodine_weight = float(iodine_weight)
        self.perc_type = perc_type
        self.per_material_perc = bool(per_material_perc)
        self.perc_water_weight = float(perc_water_weight)
        self.perc_calcium_weight = float(perc_calcium_weight)
        self.perc_iodine_weight = float(perc_iodine_weight)

        self.tv_loss = TVLoss2D(self.tv_lambda)
        # Per-material LPIPS only valid for LPIPS-family backbones (uses
        # per-channel vmax normalization). Falls back to combined for VGG-19
        # naive (which has no vmax normalization).
        per_material_vmax = tuple(float(v) for v in per_material_vmax)
        if self.per_material_perc:
            if perc_type == "vgg19_naive":
                raise ValueError(
                    "per_material_perc=True requires an LPIPS perc_type "
                    "(lpips_alex / lpips_vgg / lpips_squeeze)"
                )
            net = perc_type.split("_", 1)[1]   # 'alex' / 'vgg' / 'squeeze'
            use_cal = perc_type != "lpips_vgg_nocal"
            self.perceptual_loss = PerMaterialLPIPSLoss3D(
                net=net, use_calibration=use_cal,
                num_sample_slices=num_sample_slices,
                per_material_vmax=per_material_vmax,
            )
        else:
            self.perceptual_loss = build_perceptual_loss(
                perc_type, num_sample_slices,
                per_material_vmax=per_material_vmax,
            )

    def _per_channel_tv(self, pred_c: torch.Tensor, gt_c: torch.Tensor
                        ) -> torch.Tensor:
        """TV for a single channel. pred_c, gt_c: (B, 1, D, H, W) sub-tensors."""
        return self.tv_loss(pred_c, gt_c)

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, dict]:
        # ---- Per-material L1 ----
        l1_w  = _l1_channel(pred, gt, CH_WATER)
        l1_ca = _l1_channel(pred, gt, CH_CALCIUM)
        l1_i_raw = _l1_channel(pred, gt, CH_IODINE)
        l1_i = self.iodine_weight * l1_i_raw

        # Additive water L2 (sweep knob)
        l2_w = _l2_channel(pred, gt, CH_WATER)
        L1_total = l1_w + l1_ca + l1_i + self.alpha_water_l2 * l2_w

        # ---- Per-material TV ----
        tv_w  = self._per_channel_tv(pred[:, CH_WATER:CH_WATER + 1],
                                     gt[:, CH_WATER:CH_WATER + 1])
        tv_ca = self._per_channel_tv(pred[:, CH_CALCIUM:CH_CALCIUM + 1],
                                     gt[:, CH_CALCIUM:CH_CALCIUM + 1])
        tv_i_raw = self._per_channel_tv(pred[:, CH_IODINE:CH_IODINE + 1],
                                        gt[:, CH_IODINE:CH_IODINE + 1])
        tv_i = self.iodine_weight * tv_i_raw

        # Additive water-TV-residual L2 (sweep knob)
        l2_grad_w = _tv_pred_residual_l2(pred[:, CH_WATER],
                                         gt[:, CH_WATER])
        TV_total = tv_w + tv_ca + tv_i + self.beta_water_tv_l2 * l2_grad_w

        # ---- Perceptual ----
        perc_per_material_raw = None  # (perc_w, perc_ca, perc_i) when split
        if self.per_material_perc:
            perc_list = self.perceptual_loss(pred, gt)   # [perc_w, perc_ca, perc_i]
            perc_w_raw, perc_ca_raw, perc_i_raw = perc_list
            perc = (self.perc_water_weight * perc_w_raw
                    + self.perc_calcium_weight * perc_ca_raw
                    + self.perc_iodine_weight * perc_i_raw)
            perc_per_material_raw = (perc_w_raw, perc_ca_raw, perc_i_raw)
        else:
            perc = self.perceptual_loss(pred, gt)

        # ---- Total ----
        total = (self.lambda_0 * L1_total
                 + self.lambda_1 * perc
                 + self.lambda_2 * TV_total)

        # Detailed metrics dict for monitoring (back-compat keys preserved:
        # `total`, `l1`, `tv`, `perceptual`).
        metrics = {
            "total": total.item(),
            "l1": L1_total.item(),
            "tv": TV_total.item(),
            "perceptual": perc.item(),       # = weighted sum if per_material_perc
            # per-material breakdown (L1 / TV)
            "l1_water": l1_w.item(),
            "l1_calcium": l1_ca.item(),
            "l1_iodine": l1_i_raw.item(),       # un-weighted (raw L1 on iodine)
            "l2_water": l2_w.item(),
            "tv_water": tv_w.item(),
            "tv_calcium": tv_ca.item(),
            "tv_iodine": tv_i_raw.item(),       # un-weighted
            "l2_grad_water": l2_grad_w.item(),
        }
        # per-material perc breakdown (only present when per_material_perc=True)
        if perc_per_material_raw is not None:
            pw, pca, pi = perc_per_material_raw
            metrics["perc_water"] = pw.item()
            metrics["perc_calcium"] = pca.item()
            metrics["perc_iodine"] = pi.item()
        return total, metrics


# Aliases for backward compat
HybridLoss2D = HybridLoss3D
TVLoss3D = TVLoss2D

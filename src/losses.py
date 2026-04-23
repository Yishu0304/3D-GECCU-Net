"""
Loss functions for 3D GECCU-net.

Exports:
    TVLoss3D               -- 3D Total Variation
    PerceptualLoss3D       -- naive VGG-19 feature MSE (baseline, original notebook)
    LPIPSLoss3D            -- Zhang et al. 2018 LPIPS, slice-based
    HybridLoss3D           -- lambda_0*L1 + lambda_1*Perc + lambda_2*TV with switch

HybridLoss3D selects the perceptual variant via `perc_type`:
    'vgg19_naive'    -- PerceptualLoss3D (baseline)
    'lpips_vgg'      -- LPIPS with VGG-16 backbone + learned calibration
    'lpips_alex'     -- LPIPS with AlexNet backbone + learned calibration (paper's best)
    'lpips_squeeze'  -- LPIPS with SqueezeNet backbone + learned calibration
    'lpips_vgg_nocal'-- LPIPS backbone w/o calibration (off-the-shelf, optional)

All perceptual losses are slice-based: we sample up to 8 axial slices from the
3D volume and apply the 2D perceptual metric per slice, then average.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ---------------------------------------------------------------------------
# TV Loss
# ---------------------------------------------------------------------------
class TVLoss3D(nn.Module):
    """3D Total Variation loss.

    TV(I) = mean(|dI/dz| + |dI/dy| + |dI/dx|)
    Combines TV of prediction and TV of residual, balanced by lambda_tv.
    """

    def __init__(self, lambda_tv: float = 0.5):
        super().__init__()
        self.lambda_tv = lambda_tv

    @staticmethod
    def _tv(x: torch.Tensor) -> torch.Tensor:
        diff_d = torch.abs(x[:, :, 1:, :, :] - x[:, :, :-1, :, :]).mean()
        diff_h = torch.abs(x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).mean()
        diff_w = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).mean()
        return diff_d + diff_h + diff_w

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        tv_pred = self._tv(pred)
        tv_residual = self._tv(pred - gt)
        return self.lambda_tv * tv_pred + (1 - self.lambda_tv) * tv_residual


# ---------------------------------------------------------------------------
# Baseline: naive VGG-19 feature MSE (original notebook behavior)
# ---------------------------------------------------------------------------
class PerceptualLoss3D(nn.Module):
    """Slice-based naive VGG-19 feature MSE (baseline, no calibration).

    This matches the ORIGINAL notebook behavior — VGG features at layers
    1, 3, 7, 15 with element-wise MSE, no L2-normalization, no learned
    per-channel weights. Corresponds to the paper's "off-the-shelf" regime
    without the LPIPS linear calibration.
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
                _B, h, w, d_feat = p.shape[0], p.shape[1], p.shape[2], p.shape[3]
                total = total + F.mse_loss(p, g) / (h * w * d_feat)

        return total / num_slices


# ---------------------------------------------------------------------------
# LPIPS (Zhang et al. 2018), slice-based
# ---------------------------------------------------------------------------
class LPIPSLoss3D(nn.Module):
    """Slice-based LPIPS loss for 3D volumes.

    Uses the `lpips` package (pip install lpips). Input is expected in [0, 1]
    (pred/gt that come out of a sigmoid or clamped volume); this module
    converts to [-1, 1] internally which is what LPIPS expects.

    Args:
        net: backbone - 'vgg', 'alex', or 'squeeze'
        use_calibration: True -> full LPIPS with learned linear weights w
                         False -> off-the-shelf deep feature distance (no w)
        num_sample_slices: max axial slices to sample per volume
        input_range: 'unit' ([0,1]) or 'signed' ([-1,1])
                     If your prediction can be outside [0,1], set to 'unit'
                     and this module will clamp defensively.
    """

    VALID_NETS = {"vgg", "alex", "squeeze"}

    def __init__(self, net: str = "alex", use_calibration: bool = True,
                 num_sample_slices: int = 8, input_range: str = "unit"):
        super().__init__()
        if net not in self.VALID_NETS:
            raise ValueError(f"net must be one of {self.VALID_NETS}, got {net!r}")
        if input_range not in ("unit", "signed"):
            raise ValueError("input_range must be 'unit' or 'signed'")

        import lpips  # imported here so module only needed when class is used
        self.lpips_fn = lpips.LPIPS(net=net, lpips=use_calibration, verbose=False)
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.net = net
        self.use_calibration = use_calibration
        self.num_sample_slices = num_sample_slices
        self.input_range = input_range

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        if C == 1:
            x = x.repeat(1, 3, 1, 1)
        elif C == 2:
            zero = torch.zeros_like(x[:, :1])
            x = torch.cat([x, zero], dim=1)
        elif C > 3:
            x = x[:, :3]

        if self.input_range == "unit":
            x = x.clamp(0.0, 1.0) * 2.0 - 1.0
        # 'signed' is already in [-1, 1]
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
# Hybrid loss with perceptual switch
# ---------------------------------------------------------------------------
PERC_TYPES = (
    "vgg19_naive",
    "lpips_vgg",
    "lpips_alex",
    "lpips_squeeze",
    "lpips_vgg_nocal",
)


def build_perceptual_loss(perc_type: str, num_sample_slices: int = 8) -> nn.Module:
    """Factory for perceptual loss modules."""
    if perc_type == "vgg19_naive":
        return PerceptualLoss3D(num_sample_slices=num_sample_slices)
    if perc_type == "lpips_vgg":
        return LPIPSLoss3D(net="vgg", use_calibration=True,
                           num_sample_slices=num_sample_slices)
    if perc_type == "lpips_alex":
        return LPIPSLoss3D(net="alex", use_calibration=True,
                           num_sample_slices=num_sample_slices)
    if perc_type == "lpips_squeeze":
        return LPIPSLoss3D(net="squeeze", use_calibration=True,
                           num_sample_slices=num_sample_slices)
    if perc_type == "lpips_vgg_nocal":
        return LPIPSLoss3D(net="vgg", use_calibration=False,
                           num_sample_slices=num_sample_slices)
    raise ValueError(
        f"Unknown perc_type {perc_type!r}. Must be one of {PERC_TYPES}"
    )


class HybridLoss3D(nn.Module):
    """HybridLoss = lambda_0 * L1 + lambda_1 * Perceptual + lambda_2 * TV.

    The perceptual term is selected by `perc_type`. All other terms (L1, TV)
    are identical across experiments so comparisons are fair.
    """

    def __init__(
        self,
        lambda_0: float = 1.0,
        lambda_1: float = 0.01,
        lambda_2: float = 0.13,
        tv_lambda: float = 0.5,
        perc_type: str = "vgg19_naive",
        num_sample_slices: int = 8,
    ):
        super().__init__()
        self.lambda_0 = lambda_0
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.perc_type = perc_type

        self.l1_loss = nn.L1Loss()
        self.tv_loss = TVLoss3D(tv_lambda)
        self.perceptual_loss = build_perceptual_loss(perc_type, num_sample_slices)

    def forward(self, pred: torch.Tensor, gt: torch.Tensor):
        l1 = self.l1_loss(pred, gt)
        tv = self.tv_loss(pred, gt)
        perc = self.perceptual_loss(pred, gt)
        total = self.lambda_0 * l1 + self.lambda_1 * perc + self.lambda_2 * tv
        return total, {
            "total": total.item(),
            "l1": l1.item(),
            "tv": tv.item(),
            "perceptual": perc.item(),
        }

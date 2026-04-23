"""
3D GECCU-net model.

Extracted from 3D_GECCU_net.ipynb and refactored for the engineering project.
Includes the anisotropic weighted non-local distance selection (alpha_z, beta_xy).

Exports:
    EdgeConditionedConv
    NonLocalFeatureExtractor3D
    LNFABlock3D
    ConvBlock3D
    EncoderBlock3D
    DecoderBlock3D
    GECCUNet3D
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Edge-Conditioned Convolution (ECC)
# ---------------------------------------------------------------------------
class EdgeConditionedConv(nn.Module):
    """Edge-Conditioned Convolution for aggregating non-local features.

    For each center voxel, given N non-local neighbor features and their
    Euclidean distances to the center, this module:
      1. Maps each distance through a 3-layer FC network to get dynamic weights
      2. Multiplies each neighbor's feature by its dynamic weight
      3. Averages the weighted features
    """

    def __init__(self, in_channels: int, out_channels: int, hidden_dim: int = 64):
        super().__init__()
        self.edge_fc = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_channels * out_channels),
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, neighbor_features: torch.Tensor,
                edge_distances: torch.Tensor) -> torch.Tensor:
        """
        Args:
            neighbor_features: (B, num_centers, N, C_in)
            edge_distances:    (B, num_centers, N, 1) Euclidean distances
        Returns:
            (B, num_centers, C_out)
        """
        B, num_centers, N, _C_in = neighbor_features.shape
        theta = self.edge_fc(edge_distances)  # (B, num_centers, N, C_in*C_out)
        theta = theta.view(B, num_centers, N, self.in_channels, self.out_channels)

        nf = neighbor_features.unsqueeze(-1)      # (B, num_centers, N, C_in, 1)
        weighted = (theta * nf).sum(dim=-2)       # (B, num_centers, N, C_out)
        aggregated = weighted.mean(dim=2)         # (B, num_centers, C_out)
        aggregated = aggregated + self.bias
        return aggregated


# ---------------------------------------------------------------------------
# Non-Local Feature Extractor with anisotropic weighted distance
# ---------------------------------------------------------------------------
class NonLocalFeatureExtractor3D(nn.Module):
    """3D Non-Local Feature Extractor with deterministic nearest-neighbor selection.

    Ranking uses the ANISOTROPIC WEIGHTED distance
        d_weighted = sqrt(alpha_z * dz**2 + beta_xy * (dy**2 + dx**2))
    so that candidates along the z-axis are preferred over those in the xy-plane.
    The RAW Euclidean distance is stored and fed to ECC as the edge weight, so
    the physical meaning of "distance to center" is preserved.

    Defaults (alpha_z=1.0, beta_xy=9.0) correspond to a 3x xy-penalty.
    Set beta_xy=1.0 to recover the original isotropic behavior.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 search_window_size: int = 9, num_neighbors: int = 20,
                 ecc_hidden_dim: int = 64,
                 alpha_z: float = 1.0, beta_xy: float = 9.0,
                 verbose: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = search_window_size
        self.N = num_neighbors
        self.alpha_z = float(alpha_z)
        self.beta_xy = float(beta_xy)
        self.verbose = verbose

        self.ecc = EdgeConditionedConv(in_channels, out_channels, ecc_hidden_dim)
        self.bn = nn.BatchNorm3d(out_channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)

        self._precompute_offsets()

    def _precompute_offsets(self) -> None:
        half = self.K // 2
        offsets, raw_dists, weighted_dists = [], [], []

        for dz in range(-half, half + 1):
            for dy in range(-half, half + 1):
                for dx in range(-half, half + 1):
                    # Exclude local 3x3x3 neighborhood
                    if abs(dz) <= 1 and abs(dy) <= 1 and abs(dx) <= 1:
                        continue
                    d_raw = math.sqrt(dz ** 2 + dy ** 2 + dx ** 2)
                    d_w = math.sqrt(self.alpha_z * (dz ** 2)
                                    + self.beta_xy * (dy ** 2 + dx ** 2))
                    offsets.append((dz, dy, dx))
                    raw_dists.append(d_raw)
                    weighted_dists.append(d_w)

        # Sort by WEIGHTED distance (biases toward z-axis),
        # but keep RAW distance as the ECC edge weight.
        sorted_idx = np.argsort(weighted_dists)
        N = min(self.N, len(sorted_idx))

        sel_offsets = [offsets[i] for i in sorted_idx[:N]]
        sel_raw = [raw_dists[i] for i in sorted_idx[:N]]
        sel_w = [weighted_dists[i] for i in sorted_idx[:N]]

        self.register_buffer(
            "offsets_tensor",
            torch.tensor(sel_offsets, dtype=torch.long),   # (N, 3)
        )
        self.register_buffer(
            "distances_tensor",
            torch.tensor(sel_raw, dtype=torch.float32),    # (N,)  RAW for ECC
        )
        self.actual_N = N

        if self.verbose:
            offs = np.array(sel_offsets)
            print(
                f"  NonLocal: K={self.K}, N={N}, "
                f"alpha_z={self.alpha_z:.2f}, beta_xy={self.beta_xy:.2f} "
                f"(xy penalty {math.sqrt(self.beta_xy/self.alpha_z):.2f}x); "
                f"mean|dz|={np.abs(offs[:,0]).mean():.2f}, "
                f"mean|dxy|={np.abs(offs[:,1:]).mean():.2f}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        pad = self.K // 2

        # NOTE: we use 'replicate' rather than 'reflect' because after several
        # MaxPool3d(2) stages the spatial dims can shrink below `pad` (K=9 gives
        # pad=4, but the deepest encoder sees e.g. D=2 for patch_size=32).
        # `reflect` requires pad < dim; `replicate` does not and is also a more
        # natural boundary handling for non-local feature gathering.
        x_padded = F.pad(x, (pad, pad, pad, pad, pad, pad), mode="replicate")

        neighbor_features_list = []
        for i in range(self.actual_N):
            dz, dy, dx = self.offsets_tensor[i]
            shifted = x_padded[
                :, :,
                pad + dz: pad + dz + D,
                pad + dy: pad + dy + H,
                pad + dx: pad + dx + W,
            ]
            neighbor_features_list.append(shifted)

        neighbors = torch.stack(neighbor_features_list, dim=-1)       # (B, C, D, H, W, N)
        neighbors = neighbors.permute(0, 2, 3, 4, 5, 1)              # (B, D, H, W, N, C)
        neighbors = neighbors.reshape(B, D * H * W, self.actual_N, C)

        distances = self.distances_tensor.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        distances = distances.expand(B, D * H * W, -1, -1)

        aggregated = self.ecc(neighbors, distances)                  # (B, D*H*W, C_out)
        aggregated = aggregated.permute(0, 2, 1)                     # (B, C_out, D*H*W)
        aggregated = aggregated.view(B, self.out_channels, D, H, W)
        aggregated = self.activation(self.bn(aggregated))
        return aggregated


# ---------------------------------------------------------------------------
# LNFA Block
# ---------------------------------------------------------------------------
class LNFABlock3D(nn.Module):
    """Local and Non-Local Feature Aggregation Block (3D)."""

    def __init__(self, in_channels: int, out_channels: int,
                 search_window_size: int = 9, num_neighbors: int = 20,
                 ecc_hidden_dim: int = 64,
                 alpha_z: float = 1.0, beta_xy: float = 9.0):
        super().__init__()
        self.local_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.nonlocal_ext = NonLocalFeatureExtractor3D(
            in_channels, out_channels, search_window_size,
            num_neighbors, ecc_hidden_dim,
            alpha_z=alpha_z, beta_xy=beta_xy,
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(out_channels * 2, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_feat = self.local_conv(x)
        nonlocal_feat = self.nonlocal_ext(x)
        combined = torch.cat([local_feat, nonlocal_feat], dim=1)
        fused = self.fusion(combined)
        return fused + self.shortcut(x)


# ---------------------------------------------------------------------------
# Conv / Encoder / Decoder
# ---------------------------------------------------------------------------
class ConvBlock3D(nn.Module):
    """N x N x N Conv + BN + LeakyReLU, repeated 3 times."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock3D(nn.Module):
    """3D Encoder Block with 3 parallel multi-scale paths (3x3x3, 5x5x5, 7x7x7)."""

    def __init__(self, in_channels: int, out_channels: int,
                 search_window_size: int = 9, num_neighbors: int = 20,
                 ecc_hidden_dim: int = 64,
                 alpha_z: float = 1.0, beta_xy: float = 9.0):
        super().__init__()
        self.conv_path1 = ConvBlock3D(in_channels, out_channels, kernel_size=3)
        self.conv_path2 = ConvBlock3D(in_channels, out_channels, kernel_size=5)
        self.conv_path3 = ConvBlock3D(in_channels, out_channels, kernel_size=7)

        lnfa_kwargs = dict(
            search_window_size=search_window_size,
            num_neighbors=num_neighbors,
            ecc_hidden_dim=ecc_hidden_dim,
            alpha_z=alpha_z, beta_xy=beta_xy,
        )
        self.lnfa1 = LNFABlock3D(out_channels, out_channels, **lnfa_kwargs)
        self.lnfa2 = LNFABlock3D(out_channels, out_channels, **lnfa_kwargs)
        self.lnfa3 = LNFABlock3D(out_channels, out_channels, **lnfa_kwargs)

        self.fusion = nn.Sequential(
            nn.Conv3d(out_channels * 3, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.lnfa1(self.conv_path1(x))
        p2 = self.lnfa2(self.conv_path2(x))
        p3 = self.lnfa3(self.conv_path3(x))
        combined = torch.cat([p1, p2, p3], dim=1)
        return self.fusion(combined)


class DecoderBlock3D(nn.Module):
    """3D Decoder Block with transposed conv + skip concat + 2x conv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(
            in_channels, in_channels, kernel_size=2, stride=2
        )
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels + skip_channels, out_channels,
                      kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        diff_d = skip.size(2) - x.size(2)
        diff_h = skip.size(3) - x.size(3)
        diff_w = skip.size(4) - x.size(4)
        x = F.pad(
            x,
            [diff_w // 2, diff_w - diff_w // 2,
             diff_h // 2, diff_h - diff_h // 2,
             diff_d // 2, diff_d - diff_d // 2],
        )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Full 3D GECCU-net
# ---------------------------------------------------------------------------
class GECCUNet3D(nn.Module):
    """3D Graph Edge-Conditioned Convolution U-net.

    Input:  (B, m, D, H, W) — m energy bins
    Output: (B, k, D, H, W) — k material maps
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        encoder_channels=(32, 64, 128, 256, 512),
        decoder_channels=(256, 128, 64, 32),
        search_window_size: int = 9,
        num_neighbors: int = 20,
        ecc_hidden_dim: int = 64,
        alpha_z: float = 1.0,
        beta_xy: float = 9.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        encoder_channels = list(encoder_channels)
        decoder_channels = list(decoder_channels)

        # ---- Encoder ----
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for i, ch in enumerate(encoder_channels):
            self.encoders.append(
                EncoderBlock3D(prev_ch, ch, search_window_size,
                               num_neighbors, ecc_hidden_dim,
                               alpha_z=alpha_z, beta_xy=beta_xy)
            )
            if i < len(encoder_channels) - 1:
                self.pools.append(nn.MaxPool3d(kernel_size=2, stride=2))
            prev_ch = ch

        # ---- Decoder ----
        self.decoders = nn.ModuleList()
        prev_ch = encoder_channels[-1]
        for i, ch in enumerate(decoder_channels):
            skip_ch = encoder_channels[-(i + 2)]
            self.decoders.append(DecoderBlock3D(prev_ch, skip_ch, ch))
            prev_ch = ch

        self.final_conv = nn.Conv3d(decoder_channels[-1], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            if i < len(self.encoders) - 1:
                skips.append(x)
                x = self.pools[i](x)
        for i, decoder in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            x = decoder(x, skip)
        return self.final_conv(x)

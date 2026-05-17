"""
2D U-Net backbone + 3D non-local GECCU-net for multi-energy CT material
decomposition.

Paper-faithful (Shi et al. MBEC 2024) with a 3D non-local extension:
- 2D U-Net backbone: each axial slice is processed independently by Conv2d /
  MaxPool2d / ConvTranspose2d (paper original is 2D).
- LNFA block: 2D Conv2d(k=3) for local features + 3D NonLocalFeatureExtractor
  for cross-slice non-local features (extension over paper).
- True multi-scale paths in encoder: kernel sizes 3x3, 5x5, 7x7 (paper).
- Search window: K_xy in-plane (paper's K=9), K_z controls non-local depth
  range (default 11; top-N picked by Euclidean physical distance, so points
  naturally stay close in z).
- Final Conv2d(k=1) -> Softplus to enforce non-negative material concentrations.

Tensor convention: input/output stay (B, C, D, H, W). Internally, 2D conv ops
fold D into the batch dim before applying Conv2d/MaxPool2d/etc.; the LNFA
block consumes 5D tensors directly so non-local can search across slices.

Exports:
    EdgeConditionedConv
    NonLocalFeatureExtractor
    LNFABlock2D
    ConvBlock2D
    EncoderBlock2D
    DecoderBlock2D
    GECCUNet2D
    GECCUNet3D  (alias for backward compat)
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 5D <-> 4D fold helpers
# ---------------------------------------------------------------------------
def _fold_d(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Fold (B, C, D, H, W) -> (B*D, C, H, W) so 2D ops see each slice as one
    batch element. Returns (x_4d, (B, D)) so the inverse can restore shape."""
    B, C, D, H, W = x.shape
    x4 = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
    return x4, (B, D)


def _unfold_d(x4: torch.Tensor, BD: Tuple[int, int]) -> torch.Tensor:
    """Inverse of _fold_d: (B*D, C, H, W) -> (B, C, D, H, W)."""
    B, D = BD
    BD_, C, H, W = x4.shape
    return x4.reshape(B, D, C, H, W).permute(0, 2, 1, 3, 4).contiguous()


# ---------------------------------------------------------------------------
# Edge-Conditioned Convolution (ECC)
# ---------------------------------------------------------------------------
class EdgeConditionedConv(nn.Module):
    """Edge-Conditioned Convolution for aggregating non-local features.

    Separable variant (current default):
      edge_fc maps each scalar distance to a per-channel gate of size C_in
      (NOT C_in * C_out as in the original dense form). Then a static linear
      projection (C_in -> C_out) is applied after averaging across N
      neighbors. This reduces the dynamic-weight tensor by a factor of C_out
      (e.g. 32x at the top encoder, 512x at the deepest), which directly
      cuts HBM traffic.

    For each center voxel:
      1. distance -> per-channel gate g (C_in,)
      2. g * neighbor_feature, then mean over N neighbors
      3. static linear projection -> C_out
    """

    def __init__(self, in_channels: int, out_channels: int, hidden_dim: int = 64):
        super().__init__()
        self.edge_fc = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_channels),
        )
        self.proj = nn.Linear(in_channels, out_channels, bias=False)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, neighbor_features: torch.Tensor,
                edge_distances: torch.Tensor,
                attention_weights: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
        """
        Args:
            neighbor_features: (B, num_centers, N, C_in)
            edge_distances:    (B, num_centers, N, 1) Euclidean distances
            attention_weights: optional (B, num_centers, N, 1) softmax-normalized
                per-voxel weights over the N candidate neighbors. When given,
                the aggregator becomes a weighted SUM (replacing the default
                uniform mean). Used to implement learnable, anatomy-aware soft
                neighbor selection.
        Returns:
            (B, num_centers, C_out)
        """
        gate = self.edge_fc(edge_distances)        # (B, num_centers, N, C_in)
        gated = gate * neighbor_features            # (B, num_centers, N, C_in)
        if attention_weights is None:
            aggregated = gated.mean(dim=2)          # (B, num_centers, C_in)
        else:
            # weighted sum (attention_weights softmax-normalized along N)
            aggregated = (gated * attention_weights).sum(dim=2)
        out = self.proj(aggregated)                 # (B, num_centers, C_out)
        return out + self.bias


# ---------------------------------------------------------------------------
# Adaptive Attention Head: per-voxel soft selection over candidate neighbors
# ---------------------------------------------------------------------------
class AdaptiveAttentionHead(nn.Module):
    """Per-voxel learnable attention over a fixed pool of N candidate neighbors.

    Replaces the static top-N selection (which uses a single global
    (alpha_z, beta_xy) weighting) with an anatomy-aware soft selection: each
    voxel predicts its own softmax weight over the N candidates from its local
    feature, so vessel-like voxels can prefer z-axis neighbors while liver-like
    voxels can stay isotropic.

    Implementation: 2-layer 1x1x1 Conv3D MLP from (B, C_in, D, H, W) -> logits
    (B, N, D, H, W) -> softmax along the N axis. Output is broadcastable into
    the ECC aggregator as (B, num_centers, N, 1).

    The candidate set itself is still precomputed (top-N by isotropic distance)
    so the offset list is deterministic and the heavy gather pattern doesn't
    change between voxels — only the weighting does.
    """

    def __init__(self, in_channels: int, num_neighbors: int,
                 hidden_dim: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_neighbors = int(num_neighbors)
        self.hidden_dim = int(hidden_dim)
        self.predictor = nn.Sequential(
            nn.Conv3d(self.in_channels, self.hidden_dim, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(self.hidden_dim, self.num_neighbors, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_in, D, H, W) -> attention (B, N, D, H, W), softmax over N."""
        logits = self.predictor(x)                  # (B, N, D, H, W)
        return F.softmax(logits, dim=1)


# ---------------------------------------------------------------------------
# 3D Non-Local Feature Extractor (independent K_xy / K_z)
# ---------------------------------------------------------------------------
class NonLocalFeatureExtractor(nn.Module):
    """3D Non-Local Feature Extractor with deterministic nearest-neighbor selection.

    The encoder/decoder is 2D, but this block aggregates non-local features in
    3D voxel space so each output voxel can attend to nearby slices (paper
    extension: paper's non-local is in-plane only).

    Search window:
        - K_xy controls in-plane window size (paper original uses K=9).
        - K_z controls non-local depth range (default 11). Acts only as a
          for-loop bound: top-N is picked by physical-mm Euclidean distance,
          so with voxel_pitch=(0.2, 0.625, 0.625) and isotropic weighting,
          the top-20 naturally fall within z=±4.

    Local exclusion: only the in-plane 3x3 on the SAME slice (dz=0) is
    excluded (paper-faithful). Adjacent-slice voxels (dz=±1, ±2, ...) are
    valid non-local candidates.

    Distance metric (in physical mm):
        d_weighted = sqrt(alpha_z * dz_mm^2 + beta_xy * (dy_mm^2 + dx_mm^2))
    Top-N is picked by d_weighted; raw Euclidean distance is fed to ECC.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 search_window_xy: int = 9, search_window_z: int = 11,
                 num_neighbors: int = 20,
                 ecc_hidden_dim: int = 64,
                 alpha_z: float = 1.0, beta_xy: float = 1.0,
                 voxel_pitch: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 normalize_dist: bool = False,
                 adaptive_attention: bool = False,
                 num_total_neighbors: int = 30,
                 attention_hidden_dim: int = 32,
                 verbose: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K_xy = int(search_window_xy)
        self.K_z = int(search_window_z)
        self.adaptive_attention = bool(adaptive_attention)
        # When adaptive: candidate pool is num_total_neighbors (e.g. 30) and the
        # head learns a per-voxel softmax over them. When static: classic top-N
        # selection with N=num_neighbors (e.g. 20).
        self.N = int(num_total_neighbors) if self.adaptive_attention \
            else int(num_neighbors)
        self.alpha_z = float(alpha_z)
        self.beta_xy = float(beta_xy)
        self.voxel_pitch = tuple(float(p) for p in voxel_pitch)
        self.normalize_dist = bool(normalize_dist)
        self.verbose = verbose

        self.ecc = EdgeConditionedConv(in_channels, out_channels, ecc_hidden_dim)
        self.bn = nn.BatchNorm3d(out_channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)

        if self.adaptive_attention:
            # Adaptive candidate pool: pick top-N by ISOTROPIC raw distance
            # so z and xy axes are both well-represented in the pool.
            # The per-voxel softmax then learns the actual weighting.
            self.attention_head = AdaptiveAttentionHead(
                in_channels=in_channels,
                num_neighbors=self.N,
                hidden_dim=int(attention_hidden_dim),
            )
        else:
            self.attention_head = None
        # Cache of the most recent attention map for export / visualization.
        # Only populated in eval mode to avoid keeping autograd graph alive.
        self.last_attention: Optional[torch.Tensor] = None

        self._precompute_offsets()

    def _precompute_offsets(self) -> None:
        half_xy = self.K_xy // 2
        half_z = self.K_z // 2
        z_p, y_p, x_p = self.voxel_pitch       # physical pitch per axis
        offsets, raw_dists, weighted_dists = [], [], []

        # In adaptive mode: force ISOTROPIC selection (alpha=beta=1) so the
        # candidate pool covers z and xy axes fairly. The per-voxel attention
        # head then learns the actual weighting at runtime.
        if self.adaptive_attention:
            sel_alpha, sel_beta = 1.0, 1.0
        else:
            sel_alpha, sel_beta = self.alpha_z, self.beta_xy

        for dz in range(-half_z, half_z + 1):
            for dy in range(-half_xy, half_xy + 1):
                for dx in range(-half_xy, half_xy + 1):
                    # paper-faithful exclusion: in-plane 3x3 on SAME slice only
                    if dz == 0 and abs(dy) <= 1 and abs(dx) <= 1:
                        continue
                    dz_p = dz * z_p
                    dy_p = dy * y_p
                    dx_p = dx * x_p
                    d_raw = math.sqrt(dz_p ** 2 + dy_p ** 2 + dx_p ** 2)
                    d_w = math.sqrt(sel_alpha * (dz_p ** 2)
                                    + sel_beta * (dy_p ** 2 + dx_p ** 2))
                    offsets.append((dz, dy, dx))   # voxel-index space
                    raw_dists.append(d_raw)
                    weighted_dists.append(d_w)

        # Pick top-N by weighted distance.
        sorted_idx = np.argsort(weighted_dists)
        N = min(self.N, len(sorted_idx))
        sel_offsets = [offsets[i] for i in sorted_idx[:N]]
        sel_raw = np.asarray([raw_dists[i] for i in sorted_idx[:N]],
                             dtype=np.float64)

        if self.normalize_dist:
            denom = sel_raw.max() if sel_raw.max() > 0 else 1.0
            sel_raw_for_ecc = sel_raw / denom
        else:
            sel_raw_for_ecc = sel_raw

        self.register_buffer(
            "offsets_tensor",
            torch.tensor(sel_offsets, dtype=torch.long),   # (N, 3)
        )
        self.register_buffer(
            "distances_tensor",
            torch.tensor(sel_raw_for_ecc, dtype=torch.float32),  # (N,)
        )
        self.actual_N = N

        if self.verbose:
            offs = np.array(sel_offsets)
            mode = "adaptive (per-voxel softmax)" if self.adaptive_attention \
                else f"static (alpha_z={self.alpha_z:.2f}, beta_xy={self.beta_xy:.2f})"
            print(
                f"  NonLocal: K_xy={self.K_xy}, K_z={self.K_z}, N={N}, "
                f"voxel_pitch={self.voxel_pitch}, mode={mode}; "
                f"normalize_dist={self.normalize_dist}; "
                f"mean|dz|={np.abs(offs[:,0]).mean():.2f}, "
                f"max|dz|={np.abs(offs[:,0]).max()}, "
                f"mean|dxy|={np.abs(offs[:,1:]).mean():.2f}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        B, C, D, H, W = x.shape
        pad_xy = self.K_xy // 2
        pad_z = self.K_z // 2

        # 'replicate' padding tolerates spatial dims smaller than the pad
        # size at the deepest encoder stages (after several max-pools).
        x_padded = F.pad(x, (pad_xy, pad_xy, pad_xy, pad_xy, pad_z, pad_z),
                         mode="replicate")

        neighbor_features_list = []
        for i in range(self.actual_N):
            dz, dy, dx = self.offsets_tensor[i]
            shifted = x_padded[
                :, :,
                pad_z + dz: pad_z + dz + D,
                pad_xy + dy: pad_xy + dy + H,
                pad_xy + dx: pad_xy + dx + W,
            ]
            neighbor_features_list.append(shifted)

        neighbors = torch.stack(neighbor_features_list, dim=-1)       # (B, C, D, H, W, N)
        neighbors = neighbors.permute(0, 2, 3, 4, 5, 1)              # (B, D, H, W, N, C)
        neighbors = neighbors.reshape(B, D * H * W, self.actual_N, C)

        distances = self.distances_tensor.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        distances = distances.expand(B, D * H * W, -1, -1)

        # Adaptive per-voxel attention over the N candidate neighbors.
        # Replaces ECC's default uniform mean with a learnable weighted sum.
        attn_weights = None
        if self.attention_head is not None:
            attn = self.attention_head(x)                            # (B, N, D, H, W)
            # (B, N, D, H, W) -> (B, D, H, W, N) -> (B, D*H*W, N, 1)
            attn_weights = attn.permute(0, 2, 3, 4, 1).reshape(
                B, D * H * W, self.actual_N, 1)
            # Cache for offline export / visualization. Skip during training to
            # avoid pinning autograd graph + saving GPU memory.
            if not self.training:
                self.last_attention = attn.detach()
            else:
                self.last_attention = None

        aggregated = self.ecc(neighbors, distances, attn_weights)    # (B, D*H*W, C_out)
        aggregated = aggregated.permute(0, 2, 1)                     # (B, C_out, D*H*W)
        aggregated = aggregated.view(B, self.out_channels, D, H, W)
        aggregated = self.activation(self.bn(aggregated))
        return aggregated


# ---------------------------------------------------------------------------
# LNFA Block: 2D local conv + 3D non-local
# ---------------------------------------------------------------------------
class LNFABlock2D(nn.Module):
    """Local and Non-Local Feature Aggregation Block.

    - Local branch: Conv2d(k=3) on each slice (in-plane 3x3, paper-faithful).
    - Non-local branch: 3D NonLocalFeatureExtractor across the 3D patch.
    - Fused by concatenation + 1x1 conv + residual shortcut.

    Accepts and returns (B, C, D, H, W) tensors.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 search_window_xy: int = 9, search_window_z: int = 11,
                 num_neighbors: int = 20, ecc_hidden_dim: int = 64,
                 alpha_z: float = 1.0, beta_xy: float = 1.0,
                 voxel_pitch: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 normalize_dist: bool = False,
                 adaptive_attention: bool = False,
                 num_total_neighbors: int = 30,
                 attention_hidden_dim: int = 32):
        super().__init__()
        self.local_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.nonlocal_ext = NonLocalFeatureExtractor(
            in_channels, out_channels,
            search_window_xy=search_window_xy,
            search_window_z=search_window_z,
            num_neighbors=num_neighbors,
            ecc_hidden_dim=ecc_hidden_dim,
            alpha_z=alpha_z, beta_xy=beta_xy,
            voxel_pitch=voxel_pitch, normalize_dist=normalize_dist,
            adaptive_attention=adaptive_attention,
            num_total_neighbors=num_total_neighbors,
            attention_hidden_dim=attention_hidden_dim,
        )
        self.fusion_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)
        self.fusion_bn = nn.BatchNorm2d(out_channels)
        self.fusion_act = nn.LeakyReLU(0.1, inplace=True)
        if in_channels == out_channels:
            self.shortcut = None
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # local: 2D conv on each slice
        x4, BD = _fold_d(x)
        local_feat_4d = self.local_conv(x4)
        local_feat = _unfold_d(local_feat_4d, BD)

        # non-local: 3D op on full 5D tensor
        nonlocal_feat = self.nonlocal_ext(x)

        # fusion: cat + 1x1 conv + BN + act, then residual
        combined = torch.cat([local_feat, nonlocal_feat], dim=1)  # 5D
        c4, BD = _fold_d(combined)
        fused4 = self.fusion_act(self.fusion_bn(self.fusion_conv(c4)))
        fused = _unfold_d(fused4, BD)

        if self.shortcut is None:
            return fused + x
        x4, BD = _fold_d(x)
        sc4 = self.shortcut(x4)
        sc = _unfold_d(sc4, BD)
        return fused + sc


# ---------------------------------------------------------------------------
# 2D ConvBlock: 3 stacked Conv2d + BN + LeakyReLU (true large-kernel paths)
# ---------------------------------------------------------------------------
class ConvBlock2D(nn.Module):
    """3 x [Conv2d + BN + LeakyReLU] with a fixed kernel size (3, 5, or 7).

    Paper-faithful: the encoder's three parallel paths use literal k=3, 5, 7
    (not stacked-k=3 + dilation).
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                      padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size,
                      padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size,
                      padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W) -> fold and apply 2D conv per slice
        x4, BD = _fold_d(x)
        out4 = self.block(x4)
        return _unfold_d(out4, BD)


# ---------------------------------------------------------------------------
# 2D EncoderBlock: 3 parallel paths (k=3, 5, 7) each followed by LNFA
# ---------------------------------------------------------------------------
class EncoderBlock2D(nn.Module):
    """2D Encoder Block with 3 parallel multi-scale paths.

    Paper-faithful: kernel sizes 3, 5, 7 (not stacked-k=3 + dilation).
    Each path = ConvBlock2D(k=k) -> LNFABlock2D (optional).

    LNFA can be disabled per-block via use_lnfa. We default to keeping it ON
    only at deeper stages (>= lnfa_min_stage in the parent net) where spatial
    size is small (so the ECC theta tensor is tractable) and where physical
    neighbor distance is genuinely "non-local" (multi-mm).
    """

    def __init__(self, in_channels: int, out_channels: int,
                 search_window_xy: int = 9, search_window_z: int = 11,
                 num_neighbors: int = 20, ecc_hidden_dim: int = 64,
                 alpha_z: float = 1.0, beta_xy: float = 1.0,
                 voxel_pitch: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 normalize_dist: bool = False,
                 adaptive_attention: bool = False,
                 num_total_neighbors: int = 30,
                 attention_hidden_dim: int = 32,
                 use_checkpoint: bool = False,
                 use_lnfa: bool = True):
        super().__init__()
        self.conv_path1 = ConvBlock2D(in_channels, out_channels, kernel_size=3)
        self.conv_path2 = ConvBlock2D(in_channels, out_channels, kernel_size=5)
        self.conv_path3 = ConvBlock2D(in_channels, out_channels, kernel_size=7)

        self.use_lnfa = bool(use_lnfa)
        if self.use_lnfa:
            lnfa_kwargs = dict(
                search_window_xy=search_window_xy,
                search_window_z=search_window_z,
                num_neighbors=num_neighbors,
                ecc_hidden_dim=ecc_hidden_dim,
                alpha_z=alpha_z, beta_xy=beta_xy,
                voxel_pitch=voxel_pitch, normalize_dist=normalize_dist,
                adaptive_attention=adaptive_attention,
                num_total_neighbors=num_total_neighbors,
                attention_hidden_dim=attention_hidden_dim,
            )
            self.lnfa1 = LNFABlock2D(out_channels, out_channels, **lnfa_kwargs)
            self.lnfa2 = LNFABlock2D(out_channels, out_channels, **lnfa_kwargs)
            self.lnfa3 = LNFABlock2D(out_channels, out_channels, **lnfa_kwargs)

        # 1x1 fusion across the 3 parallel paths
        self.fusion_conv = nn.Conv2d(out_channels * 3, out_channels,
                                     kernel_size=1)
        self.fusion_bn = nn.BatchNorm2d(out_channels)
        self.fusion_act = nn.LeakyReLU(0.1, inplace=True)
        self.use_checkpoint = bool(use_checkpoint)

    def _path1(self, x):
        out = self.conv_path1(x)
        return self.lnfa1(out) if self.use_lnfa else out

    def _path2(self, x):
        out = self.conv_path2(x)
        return self.lnfa2(out) if self.use_lnfa else out

    def _path3(self, x):
        out = self.conv_path3(x)
        return self.lnfa3(out) if self.use_lnfa else out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint
            p1 = checkpoint(self._path1, x, use_reentrant=False)
            p2 = checkpoint(self._path2, x, use_reentrant=False)
            p3 = checkpoint(self._path3, x, use_reentrant=False)
        else:
            p1 = self._path1(x)
            p2 = self._path2(x)
            p3 = self._path3(x)
        combined = torch.cat([p1, p2, p3], dim=1)
        c4, BD = _fold_d(combined)
        out4 = self.fusion_act(self.fusion_bn(self.fusion_conv(c4)))
        return _unfold_d(out4, BD)


# ---------------------------------------------------------------------------
# 2D DecoderBlock: bilinear up + 3x3 Conv2d + skip concat + 2x Conv2d
# ---------------------------------------------------------------------------
class DecoderBlock2D(nn.Module):
    """2D Decoder Block: bilinear up + 3x3 conv + skip concat + 2x conv.

    Up-sampling is in-plane only (scale=2 on H, W) using bilinear
    interpolation followed by a 3x3 conv. This replaces the previous
    ConvTranspose2d(k=2, s=2) to remove sub-voxel checkerboard artifacts
    (Odena 2016, "Deconvolution and Checkerboard Artifacts"). The depth D
    is preserved across the decoder; non-local context across slices is
    provided by the encoder's LNFA blocks.

    Note: changes the model's parameter count slightly (3x3 vs 2x2 kernel)
    so existing ConvTranspose2d checkpoints are NOT loadable into this
    block — must train from scratch.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels,
                      kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # x, skip: (B, C, D, H, W). Upsample in-plane (folded), then concat in C.
        x4, BD_x = _fold_d(x)
        x4 = self.upsample(x4)
        x = _unfold_d(x4, BD_x)

        # In-plane size match (handle odd sizes)
        diff_h = skip.size(3) - x.size(3)
        diff_w = skip.size(4) - x.size(4)
        if diff_h != 0 or diff_w != 0:
            x4, BD = _fold_d(x)
            x4 = F.pad(
                x4,
                [diff_w // 2, diff_w - diff_w // 2,
                 diff_h // 2, diff_h - diff_h // 2],
            )
            x = _unfold_d(x4, BD)

        x = torch.cat([x, skip], dim=1)
        x4, BD = _fold_d(x)
        out4 = self.conv(x4)
        return _unfold_d(out4, BD)


# ---------------------------------------------------------------------------
# Pool helper (2D pool applied on each slice)
# ---------------------------------------------------------------------------
class MaxPool2dSlice(nn.Module):
    """nn.MaxPool2d wrapped to accept (B, C, D, H, W). Pools H and W only."""
    def __init__(self, kernel_size: int = 2, stride: int = 2):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x4, BD = _fold_d(x)
        out4 = self.pool(x4)
        return _unfold_d(out4, BD)


# ---------------------------------------------------------------------------
# Full GECCU-net: 2D U-Net backbone + 3D non-local
# ---------------------------------------------------------------------------
class GECCUNet2D(nn.Module):
    """GECCU-net with 2D U-Net backbone + 3D non-local LNFA.

    Input:  (B, m, D, H, W) -- m energy bins
    Output: (B, k, D, H, W) -- k material maps, non-negative (Softplus)

    Encoder: 5 stages. Each stage has 3 parallel paths (k=3, 5, 7) each
    optionally followed by LNFA. Down-sampling is MaxPool2d(2x2) in-plane.
    Decoder: 4 stages, each is ConvTranspose2d(2x2) in-plane + skip-concat +
    2x Conv2d. Final 1x1 conv -> Softplus.

    Notes:
        - The 3D non-local search range in z is bounded by `search_window_z`
          (default 11). With voxel_pitch=(0.2, 0.625, 0.625) and isotropic
          alpha_z=beta_xy=1, the top-N non-local picks naturally fall within
          z=±4, so K_z=11 is a safe upper bound.
        - Final activation is Softplus (smooth, non-negative). This both
          enforces physical non-negativity of material concentrations AND
          keeps gradient alive even when raw output is in the negative
          regime (helps the iodine channel where the L1 signal is small).
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 3,
        encoder_channels=(32, 64, 128, 256, 512),
        decoder_channels=(256, 128, 64, 32),
        search_window_xy: int = 9,
        search_window_z: int = 11,
        num_neighbors: int = 20,
        ecc_hidden_dim: int = 64,
        alpha_z: float = 1.0,
        beta_xy: float = 1.0,
        voxel_pitch: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        normalize_dist: bool = False,
        adaptive_attention: bool = False,
        num_total_neighbors: int = 30,
        attention_hidden_dim: int = 32,
        use_checkpoint: bool = False,
        lnfa_min_stage: int = 2,
        softplus_beta: float = 1.0,
        # legacy alias
        search_window_size: Optional[int] = None,
    ):
        """lnfa_min_stage: smallest encoder index that gets LNFA. Default 2
        skips LNFA on encoder0/1 (largest spatial size, where ECC theta
        tensor is large and physical "non-local" distance is too small to be
        meaningful). Set to 0 to put LNFA on every stage.

        Backward compat: if `search_window_size` is given (old config field
        for the single 3D K), it maps to `search_window_xy`; `search_window_z`
        stays at its default."""
        super().__init__()
        if search_window_size is not None:
            search_window_xy = int(search_window_size)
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
                EncoderBlock2D(prev_ch, ch,
                               search_window_xy=search_window_xy,
                               search_window_z=search_window_z,
                               num_neighbors=num_neighbors,
                               ecc_hidden_dim=ecc_hidden_dim,
                               alpha_z=alpha_z, beta_xy=beta_xy,
                               voxel_pitch=voxel_pitch,
                               normalize_dist=normalize_dist,
                               adaptive_attention=adaptive_attention,
                               num_total_neighbors=num_total_neighbors,
                               attention_hidden_dim=attention_hidden_dim,
                               use_checkpoint=use_checkpoint,
                               use_lnfa=(i >= lnfa_min_stage))
            )
            if i < len(encoder_channels) - 1:
                self.pools.append(MaxPool2dSlice(kernel_size=2, stride=2))
            prev_ch = ch

        # ---- Decoder ----
        self.decoders = nn.ModuleList()
        prev_ch = encoder_channels[-1]
        for i, ch in enumerate(decoder_channels):
            skip_ch = encoder_channels[-(i + 2)]
            self.decoders.append(DecoderBlock2D(prev_ch, skip_ch, ch))
            prev_ch = ch

        # ---- Final 1x1 conv + Softplus (non-negative output) ----
        self.final_conv = nn.Conv2d(decoder_channels[-1], out_channels,
                                    kernel_size=1)
        self.final_act = nn.Softplus(beta=float(softplus_beta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, m, D, H, W)
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            if i < len(self.encoders) - 1:
                skips.append(x)
                x = self.pools[i](x)
        for i, decoder in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            x = decoder(x, skip)
        # Final 1x1 conv + Softplus, applied per-slice
        x4, BD = _fold_d(x)
        x4 = self.final_conv(x4)
        x4 = self.final_act(x4)
        return _unfold_d(x4, BD)


# ---------------------------------------------------------------------------
# Backward-compat alias: existing scripts (train.py, evaluate.py, etc.) import
# `GECCUNet3D`. The class is now 2D-backbone + 3D-non-local under the hood;
# the volume-level (B,C,D,H,W) interface is unchanged.
# ---------------------------------------------------------------------------
GECCUNet3D = GECCUNet2D
LNFABlock3D = LNFABlock2D
ConvBlock3D = ConvBlock2D
EncoderBlock3D = EncoderBlock2D
DecoderBlock3D = DecoderBlock2D
NonLocalFeatureExtractor3D = NonLocalFeatureExtractor


# ---------------------------------------------------------------------------
# Canonical model factory used by train.py / evaluate.py / quick_preview.py.
# Centralised here so the full constructor signature (including adaptive
# attention knobs) cannot drift between train and eval — a divergence would
# silently load a checkpoint into an incompatible state_dict.
# ---------------------------------------------------------------------------
def build_model_from_config(cfg: dict, *, training: bool = True) -> GECCUNet2D:
    """Construct a GECCUNet from a project config dict.

    Args:
        cfg:       Full config (must have top-level `model` and `data` keys).
        training:  If False, force `use_checkpoint=False` (no need to grad-
                   checkpoint in eval; saves memory and avoids confusing
                   re-entrant autograd hooks).
    """
    m = cfg["model"]
    data = cfg["data"]
    # Accept both legacy `search_window_size` and new `search_window_xy`/`_z`.
    sw_xy = int(m.get("search_window_xy", m.get("search_window_size", 9)))
    sw_z = int(m.get("search_window_z", 11))
    use_checkpoint = bool(m.get("use_checkpoint", False)) if training else False
    return GECCUNet2D(
        in_channels=data["num_energy_bins"],
        out_channels=data["num_materials"],
        encoder_channels=tuple(m["encoder_channels"]),
        decoder_channels=tuple(m["decoder_channels"]),
        search_window_xy=sw_xy,
        search_window_z=sw_z,
        num_neighbors=m["num_neighbors"],
        ecc_hidden_dim=m["ecc_hidden_dim"],
        alpha_z=m["alpha_z"],
        beta_xy=m["beta_xy"],
        voxel_pitch=tuple(m.get("voxel_pitch", (1.0, 1.0, 1.0))),
        normalize_dist=bool(m.get("normalize_dist", False)),
        adaptive_attention=bool(m.get("adaptive_attention", False)),
        num_total_neighbors=int(m.get("num_total_neighbors", 30)),
        attention_hidden_dim=int(m.get("attention_hidden_dim", 32)),
        use_checkpoint=use_checkpoint,
        lnfa_min_stage=int(m.get("lnfa_min_stage", 2)),
        softplus_beta=float(m.get("softplus_beta", 1.0)),
    )

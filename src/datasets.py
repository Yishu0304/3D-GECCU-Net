"""
Dataset for 3D multi-energy CT material decomposition.

Supports two modes:
  1. Real data: glob paths to .npy volumes (list of (m,D,H,W) inputs and
     (k,D,H,W) targets)
  2. Synthetic data: random material maps + linear forward model — used for
     smoke tests and initial pipeline validation before CatSim data arrives.

Exports:
    MECT3DDataset
    create_synthetic_volumes
    build_datasets_from_config
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Patch dataset
# ---------------------------------------------------------------------------
class MECT3DDataset(Dataset):
    """Sliding-window patch dataset for 3D multi-energy CT.

    Expects list-of-volumes:
        volumes_in : list of ndarray (m, D, H, W), float32
        volumes_gt : list of ndarray (k, D, H, W), float32
    Builds patches of shape (m, pD, pH, pW) / (k, pD, pH, pW).
    """

    def __init__(self,
                 volumes_in: Sequence[np.ndarray],
                 volumes_gt: Sequence[np.ndarray],
                 patch_size: Tuple[int, int, int] = (32, 64, 64),
                 stride: Tuple[int, int, int] = (16, 32, 32),
                 augment: bool = False):
        if len(volumes_in) != len(volumes_gt):
            raise ValueError(
                f"Mismatched volume counts: {len(volumes_in)} vs {len(volumes_gt)}"
            )
        self.patch_size = tuple(patch_size)
        self.stride = tuple(stride)
        self.augment = augment

        self.input_patches: List[np.ndarray] = []
        self.target_patches: List[np.ndarray] = []

        pD, pH, pW = self.patch_size
        sD, sH, sW = self.stride

        for vol_in, vol_gt in zip(volumes_in, volumes_gt):
            if vol_in.ndim != 4 or vol_gt.ndim != 4:
                raise ValueError(
                    f"Each volume must be (C, D, H, W). Got {vol_in.shape} / {vol_gt.shape}"
                )
            _m, D, H, W = vol_in.shape
            if D < pD or H < pH or W < pW:
                print(
                    f"[MECT3DDataset] WARN: volume {vol_in.shape[1:]} smaller than "
                    f"patch {self.patch_size}; skipping."
                )
                continue
            for z in range(0, D - pD + 1, sD):
                for y in range(0, H - pH + 1, sH):
                    for x in range(0, W - pW + 1, sW):
                        self.input_patches.append(
                            vol_in[:, z:z + pD, y:y + pH, x:x + pW]
                        )
                        self.target_patches.append(
                            vol_gt[:, z:z + pD, y:y + pH, x:x + pW]
                        )
        print(
            f"[MECT3DDataset] built {len(self.input_patches)} patches of "
            f"size {self.patch_size}"
        )

    def __len__(self) -> int:
        return len(self.input_patches)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.from_numpy(self.input_patches[idx].copy()).float()
        tgt = torch.from_numpy(self.target_patches[idx].copy()).float()

        if self.augment:
            if np.random.rand() > 0.5:
                inp = torch.flip(inp, [1]);  tgt = torch.flip(tgt, [1])
            if np.random.rand() > 0.5:
                inp = torch.flip(inp, [2]);  tgt = torch.flip(tgt, [2])
            if np.random.rand() > 0.5:
                inp = torch.flip(inp, [3]);  tgt = torch.flip(tgt, [3])
        return inp, tgt


# ---------------------------------------------------------------------------
# Synthetic data generator (for pipeline validation without real data)
# ---------------------------------------------------------------------------
def create_synthetic_volumes(num_volumes: int,
                             vol_size: Tuple[int, int, int, int] = (3, 32, 64, 64),
                             num_materials: int = 3,
                             noise_sigma: float = 0.01,
                             seed: int = 0) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Create random material maps + linear forward model input.

    y = mu @ rho  (per voxel, m energy bins x k materials)

    Returns (volumes_in, volumes_gt) as two lists of (C,D,H,W) arrays.
    """
    rng = np.random.default_rng(seed)
    m, D, H, W = vol_size
    volumes_in, volumes_gt = [], []
    for _ in range(num_volumes):
        materials = rng.random((num_materials, D, H, W)).astype(np.float32)
        # Normalize along material axis so fractions sum to ~1
        denom = materials.sum(axis=0, keepdims=True) + 1e-8
        materials = materials / denom

        mu = rng.random((m, num_materials)).astype(np.float32)

        input_vol = np.zeros((m, D, H, W), dtype=np.float32)
        for e in range(m):
            for mat in range(num_materials):
                input_vol[e] += mu[e, mat] * materials[mat]

        if noise_sigma > 0:
            input_vol += rng.normal(0, noise_sigma, input_vol.shape).astype(np.float32)

        volumes_in.append(input_vol)
        volumes_gt.append(materials)
    return volumes_in, volumes_gt


# ---------------------------------------------------------------------------
# Glob-based real-data loader
# ---------------------------------------------------------------------------
def load_volumes_from_globs(input_glob: str,
                            target_glob: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load matching input/target .npy files by glob.

    Files are paired by SORTED filename order. Ensure your naming convention
    aligns the two lists (e.g., input_000.npy <-> target_000.npy).
    """
    inputs = sorted(glob.glob(input_glob))
    targets = sorted(glob.glob(target_glob))
    if len(inputs) == 0:
        raise FileNotFoundError(f"No input files matched {input_glob!r}")
    if len(inputs) != len(targets):
        raise ValueError(
            f"{len(inputs)} input files vs {len(targets)} target files "
            f"(globs {input_glob!r} / {target_glob!r})"
        )
    volumes_in = [np.load(p).astype(np.float32) for p in inputs]
    volumes_gt = [np.load(p).astype(np.float32) for p in targets]
    print(f"[load_volumes_from_globs] loaded {len(volumes_in)} volume pairs")
    return volumes_in, volumes_gt


# ---------------------------------------------------------------------------
# Config-driven factory
# ---------------------------------------------------------------------------
def build_datasets_from_config(data_cfg: dict) -> Tuple[MECT3DDataset, MECT3DDataset]:
    """Build (train_dataset, val_dataset) from a config dict.

    Priority:
      1. If real-data globs provided, use them.
      2. Else fall back to `synthetic.enabled: true`.
    """
    patch_size = tuple(data_cfg["patch_size"])
    train_stride = tuple(data_cfg.get("train_stride", patch_size))
    val_stride = tuple(data_cfg.get("val_stride", patch_size))
    augment = bool(data_cfg.get("augment", False))

    has_real = all(k in data_cfg for k in
                   ("train_input_glob", "train_target_glob",
                    "val_input_glob", "val_target_glob"))

    if has_real:
        train_in, train_gt = load_volumes_from_globs(
            data_cfg["train_input_glob"], data_cfg["train_target_glob"]
        )
        val_in, val_gt = load_volumes_from_globs(
            data_cfg["val_input_glob"], data_cfg["val_target_glob"]
        )
    else:
        syn = data_cfg.get("synthetic", {})
        if not syn.get("enabled", False):
            raise RuntimeError(
                "No data_globs and synthetic.enabled=false. Cannot build dataset."
            )
        print("[datasets] using SYNTHETIC data (real-data globs not provided).")
        n_train = syn.get("num_train_volumes", 2)
        n_val = syn.get("num_val_volumes", 1)
        vol_size = tuple(syn.get("vol_size", (3, 32, 64, 64)))
        num_materials = data_cfg.get("num_materials", 3)
        train_in, train_gt = create_synthetic_volumes(
            n_train, vol_size=vol_size, num_materials=num_materials, seed=0
        )
        val_in, val_gt = create_synthetic_volumes(
            n_val, vol_size=vol_size, num_materials=num_materials, seed=1
        )

    train_ds = MECT3DDataset(train_in, train_gt,
                             patch_size=patch_size, stride=train_stride,
                             augment=augment)
    val_ds = MECT3DDataset(val_in, val_gt,
                           patch_size=patch_size, stride=val_stride,
                           augment=False)
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Sliding-window inference helper (useful for evaluate.py)
# ---------------------------------------------------------------------------
def sliding_window_inference(model, volume: np.ndarray,
                             patch_size: Tuple[int, int, int] = (32, 64, 64),
                             stride: Tuple[int, int, int] = (16, 32, 32),
                             device: str = "cpu") -> np.ndarray:
    """Run a trained model on a full volume via overlapping patches.

    Args:
        model: torch.nn.Module with .out_channels attribute, takes (1,m,D,H,W)
        volume: (m, D, H, W) numpy array
    Returns:
        (k, D, H, W) numpy array
    """
    model.eval()
    m, D, H, W = volume.shape
    pD, pH, pW = patch_size
    sD, sH, sW = stride

    pad_d = max(0, pD - D)
    pad_h = max(0, pH - H)
    pad_w = max(0, pW - W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        volume = np.pad(volume, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)),
                        mode="reflect")
        _, D, H, W = volume.shape

    k = int(getattr(model, "out_channels", 3))
    out_sum = np.zeros((k, D, H, W), dtype=np.float64)
    count = np.zeros((1, D, H, W), dtype=np.float64)

    with torch.no_grad():
        for z in range(0, D - pD + 1, sD):
            for y in range(0, H - pH + 1, sH):
                for x in range(0, W - pW + 1, sW):
                    patch = volume[:, z:z + pD, y:y + pH, x:x + pW]
                    t = torch.from_numpy(patch).float().unsqueeze(0).to(device)
                    pred = model(t).squeeze(0).cpu().numpy()
                    out_sum[:, z:z + pD, y:y + pH, x:x + pW] += pred
                    count[:, z:z + pD, y:y + pH, x:x + pW] += 1.0

    count = np.maximum(count, 1.0)
    out = (out_sum / count).astype(np.float32)

    # Unpad
    if pad_d > 0:
        out = out[:, :D - pad_d, :, :]
    if pad_h > 0:
        out = out[:, :, :H - pad_h, :]
    if pad_w > 0:
        out = out[:, :, :, :W - pad_w]
    return out

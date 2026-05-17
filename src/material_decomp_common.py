"""Shared GT-generation helpers used by scripts/material_decomp_gt{,_v2}.py.

The two scripts (3-basis v1, 6-basis v2) used to keep byte-identical copies of
the phantom-loading / downsampling / CT-loading code. Consolidated here so
fixing a bug in one path fixes both.
"""
from __future__ import annotations

import numpy as np
from skimage.transform import resize as sk_resize


def load_full_phantom(path: str, nx: int = 1600, ny: int = 1400,
                      nz_raw: int = 934, target_z: int = 800) -> np.ndarray:
    """Load XCAT phantom .raw, z-center-crop + y-pad. Returns (target_z, nx, nx) uint8.

    NO y-flip on either side — GE_liver.jl does load-flip and save-flip-back
    which cancel, so GT must skip y-flip to stay voxel-aligned with CT.
    """
    print(f"  Loading phantom ({nx}x{ny}x{nz_raw}) ...")
    P = np.fromfile(path, dtype=np.uint8).reshape((nz_raw, ny, nx))

    if nz_raw >= target_z:
        zm = nz_raw // 2
        zh = target_z // 2
        P = P[zm - zh: zm + zh, :, :]
        print(f"  Z-crop kept slices {zm - zh}:{zm + zh} -> {P.shape}")
    else:
        target_z = nz_raw

    pad_half = (nx - ny) // 2
    Ppad = np.zeros((target_z, nx, nx), dtype=np.uint8)
    Ppad[:, pad_half: pad_half + ny, :] = P
    print(f"  Y-pad +{pad_half} on each side -> {Ppad.shape}")
    return Ppad


def downsample_to(arr: np.ndarray, target: int = 512) -> np.ndarray:
    """Area-weighted bilinear downsample of a 2D float array to (target, target).

    Uses skimage.transform.resize with `anti_aliasing=True` (Gaussian prefilter
    matched to the downsample factor) — the right thing for non-integer ratios
    like 1600 / 512 = 3.125.
    """
    return sk_resize(arr.astype(np.float32),
                     (target, target),
                     order=1, mode='constant', cval=0.0,
                     anti_aliasing=True, preserve_range=True).astype(np.float32)


def load_ct_slice(ct_path: str, z_local: int,
                  nz: int = 800, nxy: int = 512) -> np.ndarray:
    """Read one axial slice (y, x) from a Float32 raw CT volume of shape
    (nz, nxy, nxy) in C-order — matches the Julia (nxy, nxy, nz) column-major
    layout produced by GE_liver.jl.
    """
    del nz  # parameter retained for backward-compat; offset uses z_local only
    bytes_per_slice = nxy * nxy * 4    # Float32
    offset = z_local * bytes_per_slice
    with open(ct_path, 'rb') as f:
        f.seek(offset)
        data = np.frombuffer(f.read(bytes_per_slice), dtype=np.float32)
    return data.reshape((nxy, nxy)).copy()

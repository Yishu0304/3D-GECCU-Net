"""
Dataset for 3D multi-energy CT material decomposition.

Three modes:
  1. Real-phantom (memmap): paired (80kvp, 140kvp) inputs + (water, calcium,
     iodine) GT raw volumes. Random patch sampling per epoch — used for the
     production training run.
  2. Real .npy globs (eager): list of (m,D,H,W) / (k,D,H,W) volumes loaded
     into RAM. Kept for back-compat / small datasets.
  3. Synthetic: random material maps + linear forward model — for smoke tests.

Exports:
    MECT3DDataset                     (eager, pre-cut patches)
    MECT3DRandomPatchDataset          (memmap, random patches, real data)
    create_synthetic_volumes
    build_datasets_from_config
    load_real_volume                  (full-volume loader for evaluate.py)
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Mass-density <-> volume-fraction conversion
# ---------------------------------------------------------------------------
# Pure-material reference densities (Liu 2009 / Mendonca 2014 volume-
# conservation constraint) are imported from src.constants as the single
# source of truth. Channel order: (water=0, calcium=1, iodine=2).
from src.constants import (
    PURE_DENSITY,
    DEFAULT_VOL_SHAPE,
    DEFAULT_VOL_TAG,
)


def _random_flip_pair(inp: torch.Tensor, tgt: torch.Tensor,
                      axes: Tuple[int, ...] = (1, 2, 3)) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-axis random flip (p=0.5) applied to both `inp` and `tgt` together.

    Used by both MECT3DDataset and MECT3DRandomPatchDataset to avoid duplicated
    augmentation blocks. Axes default to (1, 2, 3) which are (D, H, W) for the
    typical 4D patch shape (C, D, H, W).
    """
    for ax in axes:
        if np.random.rand() > 0.5:
            inp = torch.flip(inp, [ax])
            tgt = torch.flip(tgt, [ax])
    return inp, tgt


def mass_density_to_vol_fraction(arr: np.ndarray,
                                 pure_density: Tuple[float, float, float] = PURE_DENSITY
                                 ) -> np.ndarray:
    """Convert (k=3, ...) mass-density array to volume fraction in-place-safe.

    f_i = rho_i / rho_i^pure
    """
    out = arr.astype(np.float32, copy=True)
    for c, d in enumerate(pure_density):
        out[c] /= float(d)
    return out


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
            inp, tgt = _random_flip_pair(inp, tgt)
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
# Real-phantom memmap dataset (production training)
# ---------------------------------------------------------------------------
def _phantom_paths(data_root: Path, phantom: str,
                   vol_tag: str = "512x512x800") -> Dict[str, Path]:
    """Standard file layout for BasisSimulator_ge_results."""
    return {
        "kvp80":   data_root / "80kvp_iodine"            / f"{phantom}_{vol_tag}.raw",
        "kvp140":  data_root / "140kvp_iodine"           / f"{phantom}_{vol_tag}.raw",
        "water":   data_root / "material_decomp_gt_iodine" / f"{phantom}_water_{vol_tag}.raw",
        "calcium": data_root / "material_decomp_gt_iodine" / f"{phantom}_calcium_{vol_tag}.raw",
        "iodine":  data_root / "material_decomp_gt_iodine" / f"{phantom}_iodine_{vol_tag}.raw",
    }


def discover_phantoms(data_root: str | Path,
                      vol_tag: str = DEFAULT_VOL_TAG,
                      vol_shape: Tuple[int, int, int] = DEFAULT_VOL_SHAPE,
                      strict_size_check: bool = True) -> List[str]:
    """Return sorted list of phantom IDs that have all 5 raw files present
    AND (when strict_size_check=True) match the expected file size implied
    by vol_shape × float32.

    Phantoms with truncated files (e.g., XCAT z < 800) are skipped with a
    warning so MCCV/screen_beta won't try to train on misaligned input/GT.
    """
    data_root = Path(data_root)
    kvp80_dir = data_root / "80kvp_iodine"
    if not kvp80_dir.is_dir():
        raise FileNotFoundError(f"No such directory: {kvp80_dir}")
    suffix = f"_{vol_tag}.raw"
    candidates = sorted(p.name[:-len(suffix)] for p in kvp80_dir.glob(f"*{suffix}"))
    expected_bytes = 4 * int(np.prod(vol_shape))   # float32 = 4 bytes/voxel

    valid: List[str] = []
    skipped: List[Tuple[str, str]] = []
    for ph in candidates:
        paths = _phantom_paths(data_root, ph, vol_tag)
        if not all(p.is_file() for p in paths.values()):
            missing = [k for k, p in paths.items() if not p.is_file()]
            skipped.append((ph, f"missing files: {missing}"))
            continue
        if strict_size_check:
            sizes = {k: p.stat().st_size for k, p in paths.items()}
            wrong = {k: s for k, s in sizes.items() if s != expected_bytes}
            if wrong:
                skipped.append((ph, f"size mismatch (expected {expected_bytes}): "
                                    + ", ".join(f"{k}={s}" for k, s in wrong.items())))
                continue
        valid.append(ph)

    if skipped:
        print(f"[discover_phantoms] skipped {len(skipped)} phantom(s):")
        for ph, reason in skipped:
            print(f"  - {ph}: {reason}")
    return valid


class MECT3DRandomPatchDataset(Dataset):
    """Random-patch dataset over real .raw phantoms via np.memmap.

    For each epoch, every phantom contributes ``patches_per_volume`` randomly
    located patches. Memory footprint is small because volumes are
    memory-mapped (only accessed pages enter RAM).

    Args:
        phantoms: list of phantom IDs (e.g. ['female_pt106', ...])
        data_root: path to BasisSimulator_ge_results/
        patch_size: (pD, pH, pW)
        patches_per_volume: how many random patches per phantom per epoch
        augment: random flips along each axis (training only)
        deterministic: if True, patch positions are derived from idx
            (used for val so each epoch sees same locations)
        vol_shape: (D, H, W) of raw volumes — defaults to (800, 512, 512)
        vol_tag: filename suffix that encodes vol shape, e.g. "512x512x800"
    """

    def __init__(self,
                 phantoms: Sequence[str],
                 data_root: str | Path,
                 patch_size: Tuple[int, int, int] = (32, 64, 64),
                 patches_per_volume: int = 200,
                 augment: bool = False,
                 deterministic: bool = False,
                 vol_shape: Tuple[int, int, int] = DEFAULT_VOL_SHAPE,
                 vol_tag: str = DEFAULT_VOL_TAG,
                 use_volume_fraction: bool = False,
                 pure_density: Tuple[float, float, float] = PURE_DENSITY):
        self.phantoms = list(phantoms)
        self.data_root = Path(data_root)
        self.patch_size = tuple(patch_size)
        self.patches_per_volume = int(patches_per_volume)
        self.augment = bool(augment)
        self.deterministic = bool(deterministic)
        self.vol_shape = tuple(vol_shape)
        self.vol_tag = vol_tag
        self.use_volume_fraction = bool(use_volume_fraction)
        self.pure_density = tuple(float(d) for d in pure_density)
        self._cache: Optional[Dict[str, Dict[str, np.memmap]]] = None

        # Sanity-check files exist (cheap stat) — fail early
        for ph in self.phantoms:
            paths = _phantom_paths(self.data_root, ph, self.vol_tag)
            for key, p in paths.items():
                if not p.is_file():
                    raise FileNotFoundError(
                        f"Missing {key} file for phantom {ph!r}: {p}"
                    )
        D, H, W = self.vol_shape
        pD, pH, pW = self.patch_size
        if D < pD or H < pH or W < pW:
            raise ValueError(f"Volume {self.vol_shape} smaller than patch {self.patch_size}")
        print(f"[MECT3DRandomPatchDataset] {len(self.phantoms)} phantoms × "
              f"{self.patches_per_volume} patches = {len(self)} samples/epoch "
              f"(patch={self.patch_size}, deterministic={self.deterministic})")

    def _open(self, phantom: str) -> Dict[str, np.memmap]:
        if self._cache is None:
            self._cache = {}
        cached = self._cache.get(phantom)
        if cached is not None:
            return cached
        paths = _phantom_paths(self.data_root, phantom, self.vol_tag)
        mm = {
            key: np.memmap(p, dtype=np.float32, mode="r", shape=self.vol_shape)
            for key, p in paths.items()
        }
        self._cache[phantom] = mm
        return mm

    def __len__(self) -> int:
        return len(self.phantoms) * self.patches_per_volume

    def _pick_origin(self, idx: int) -> Tuple[int, int, int]:
        D, H, W = self.vol_shape
        pD, pH, pW = self.patch_size
        if self.deterministic:
            rng = np.random.default_rng(seed=idx + 12345)
            z = int(rng.integers(0, D - pD + 1))
            y = int(rng.integers(0, H - pH + 1))
            x = int(rng.integers(0, W - pW + 1))
        else:
            z = np.random.randint(0, D - pD + 1)
            y = np.random.randint(0, H - pH + 1)
            x = np.random.randint(0, W - pW + 1)
        return z, y, x

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ph_idx = idx // self.patches_per_volume
        phantom = self.phantoms[ph_idx]
        mm = self._open(phantom)
        z, y, x = self._pick_origin(idx)
        pD, pH, pW = self.patch_size

        inp = np.stack([
            np.asarray(mm["kvp80"][z:z + pD, y:y + pH, x:x + pW]),
            np.asarray(mm["kvp140"][z:z + pD, y:y + pH, x:x + pW]),
        ]).astype(np.float32, copy=True)
        tgt = np.stack([
            np.asarray(mm["water"][z:z + pD, y:y + pH, x:x + pW]),
            np.asarray(mm["calcium"][z:z + pD, y:y + pH, x:x + pW]),
            np.asarray(mm["iodine"][z:z + pD, y:y + pH, x:x + pW]),
        ]).astype(np.float32, copy=True)

        # Mass density -> volume fraction conversion (Liu 2009 reference
        # densities). Applied at sample time so .raw files stay untouched.
        if self.use_volume_fraction:
            for c, d in enumerate(self.pure_density):
                tgt[c] /= d

        inp_t = torch.from_numpy(inp)
        tgt_t = torch.from_numpy(tgt)
        if self.augment:
            inp_t, tgt_t = _random_flip_pair(inp_t, tgt_t)
        return inp_t, tgt_t


def load_real_volume(data_root: str | Path, phantom: str,
                     vol_shape: Tuple[int, int, int] = DEFAULT_VOL_SHAPE,
                     vol_tag: str = DEFAULT_VOL_TAG,
                     into_ram: bool = True,
                     use_volume_fraction: bool = False,
                     pure_density: Tuple[float, float, float] = PURE_DENSITY,
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Load full input + target volumes for ONE phantom.

    Returns:
        inp: (m=2, D, H, W) float32  — [80kvp, 140kvp]
        tgt: (k=3, D, H, W) float32  — [water, calcium, iodine]
                                       in mass density (g/cm^3) by default,
                                       or volume fraction (dimensionless) if
                                       ``use_volume_fraction=True``.
    """
    data_root = Path(data_root)
    paths = _phantom_paths(data_root, phantom, vol_tag)
    if into_ram:
        def _load(p):
            return np.fromfile(p, dtype=np.float32).reshape(vol_shape)
    else:
        def _load(p):
            return np.array(np.memmap(p, dtype=np.float32, mode="r",
                                      shape=vol_shape))
    inp = np.stack([_load(paths["kvp80"]), _load(paths["kvp140"])]).astype(np.float32)
    tgt = np.stack([_load(paths["water"]), _load(paths["calcium"]),
                    _load(paths["iodine"])]).astype(np.float32)
    if use_volume_fraction:
        for c, d in enumerate(pure_density):
            tgt[c] /= float(d)
    return inp, tgt


# ---------------------------------------------------------------------------
# Config-driven factory
# ---------------------------------------------------------------------------
def build_datasets_from_config(data_cfg: dict) -> Tuple[Dataset, Dataset]:
    """Build (train_dataset, val_dataset) from a config dict.

    Priority:
      1. If `real.enabled: true` with phantom lists -> memmap random patches.
      2. Else if .npy globs provided -> eager pre-cut patches.
      3. Else `synthetic.enabled: true` -> synthetic volumes.
    """
    patch_size = tuple(data_cfg["patch_size"])
    augment = bool(data_cfg.get("augment", False))

    real_cfg = data_cfg.get("real", {})
    if real_cfg.get("enabled", False):
        data_root = real_cfg["data_root"]
        train_phantoms = list(real_cfg["train_phantoms"])
        val_phantoms = list(real_cfg["val_phantoms"])
        vol_shape = tuple(real_cfg.get("vol_shape", DEFAULT_VOL_SHAPE))
        vol_tag = real_cfg.get("vol_tag", DEFAULT_VOL_TAG)
        patches_per_volume = int(data_cfg.get("patches_per_volume", 200))
        val_patches_per_volume = int(data_cfg.get(
            "val_patches_per_volume", patches_per_volume))
        use_volume_fraction = bool(real_cfg.get("use_volume_fraction", False))
        pure_density = tuple(real_cfg.get("pure_density", PURE_DENSITY))
        if use_volume_fraction:
            print(f"[datasets] use_volume_fraction=True; "
                  f"pure_density={pure_density}")

        train_ds = MECT3DRandomPatchDataset(
            phantoms=train_phantoms, data_root=data_root,
            patch_size=patch_size, patches_per_volume=patches_per_volume,
            augment=augment, deterministic=False,
            vol_shape=vol_shape, vol_tag=vol_tag,
            use_volume_fraction=use_volume_fraction,
            pure_density=pure_density,
        )
        val_ds = MECT3DRandomPatchDataset(
            phantoms=val_phantoms, data_root=data_root,
            patch_size=patch_size, patches_per_volume=val_patches_per_volume,
            augment=False, deterministic=True,
            vol_shape=vol_shape, vol_tag=vol_tag,
            use_volume_fraction=use_volume_fraction,
            pure_density=pure_density,
        )
        return train_ds, val_ds

    train_stride = tuple(data_cfg.get("train_stride", patch_size))
    val_stride = tuple(data_cfg.get("val_stride", patch_size))
    has_glob = all(k in data_cfg for k in
                   ("train_input_glob", "train_target_glob",
                    "val_input_glob", "val_target_glob"))

    if has_glob:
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
                "No real.enabled / globs / synthetic mode in data config."
            )
        print("[datasets] using SYNTHETIC data.")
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
def _gaussian_patch_weight(patch_size: Tuple[int, int, int],
                           sigma_scale: float = 0.125) -> np.ndarray:
    """3D separable Gaussian importance map for sliding-window stitching.

    Center voxel weight ~= 1.0, edges decay smoothly toward 0. Used to
    suppress patch boundary discontinuities: when two adjacent patches
    overlap, the boundary voxel takes weighted contributions from each
    patch's *center*, not their edges, so seams are averaged out.

    sigma_scale = 0.125 -> sigma = patch_size / 8, edges ~ exp(-8) ~ 3e-4
    (effectively 0 but not numerically zero, so denominator stays > 0).
    """
    pD, pH, pW = patch_size
    sigmas = (max(pD * sigma_scale, 1e-6),
              max(pH * sigma_scale, 1e-6),
              max(pW * sigma_scale, 1e-6))
    z = np.arange(pD, dtype=np.float64) - (pD - 1) / 2
    y = np.arange(pH, dtype=np.float64) - (pH - 1) / 2
    x = np.arange(pW, dtype=np.float64) - (pW - 1) / 2
    gz = np.exp(-(z ** 2) / (2 * sigmas[0] ** 2))
    gy = np.exp(-(y ** 2) / (2 * sigmas[1] ** 2))
    gx = np.exp(-(x ** 2) / (2 * sigmas[2] ** 2))
    w = gz[:, None, None] * gy[None, :, None] * gx[None, None, :]
    # Normalize so the peak (center) is 1.0, but keep a small floor so the
    # denominator never divides by zero in voxels covered only by patch edges.
    w = w / w.max()
    return np.maximum(w, 1e-3)


def _patch_starts(D: int, pD: int, sD: int) -> List[int]:
    """Patch start positions along one axis with guaranteed coverage to D.

    Without the trailing-fix, range(0, D-pD+1, sD) misses voxels
    [last_start+pD .. D-1] when (D-pD) % sD != 0. This appends one extra
    patch starting at D-pD so the volume is fully covered.
    """
    if D <= pD:
        return [0]
    starts = list(range(0, D - pD + 1, sD))
    if not starts:
        starts = [0]
    if starts[-1] + pD < D:
        starts.append(D - pD)
    return starts


def sliding_window_inference(model, volume: np.ndarray,
                             patch_size: Tuple[int, int, int] = (32, 64, 64),
                             stride: Optional[Tuple[int, int, int]] = None,
                             device: str = "cpu",
                             gaussian_weight: bool = True) -> np.ndarray:
    """Run a trained model on a full volume via overlapping patches.

    Stitches with a 3D Gaussian importance map (center weight ~= 1, edge
    weight ~= 0) so patch boundaries are averaged out. Default stride is
    half the patch size (50% overlap); pass an explicit ``stride`` to
    override.

    Args:
        model: torch.nn.Module with .out_channels attribute, takes (1,m,D,H,W)
        volume: (m, D, H, W) numpy array
        patch_size: (pD, pH, pW)
        stride: (sD, sH, sW); defaults to patch_size // 2 for 50% overlap
        device: torch device
        gaussian_weight: if True, use 3D Gaussian importance map; if False,
            fall back to box weighting (legacy behavior)
    Returns:
        (k, D, H, W) numpy array
    """
    model.eval()
    m, D, H, W = volume.shape
    pD, pH, pW = patch_size

    # Default stride = half patch size (50% overlap)
    if stride is None:
        stride = (max(1, pD // 2), max(1, pH // 2), max(1, pW // 2))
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

    # Pre-compute patch importance map (broadcast across k channels)
    if gaussian_weight:
        patch_w = _gaussian_patch_weight(patch_size)         # (pD, pH, pW)
    else:
        patch_w = np.ones(patch_size, dtype=np.float64)
    patch_w_k = patch_w[None, ...]                           # (1, pD, pH, pW)

    z_starts = _patch_starts(D, pD, sD)
    y_starts = _patch_starts(H, pH, sH)
    x_starts = _patch_starts(W, pW, sW)

    with torch.no_grad():
        for z in z_starts:
            for y in y_starts:
                for x in x_starts:
                    patch = volume[:, z:z + pD, y:y + pH, x:x + pW]
                    t = torch.from_numpy(patch).float().unsqueeze(0).to(device)
                    pred = model(t).squeeze(0).cpu().numpy()
                    out_sum[:, z:z + pD, y:y + pH, x:x + pW] += pred * patch_w_k
                    count[:, z:z + pD, y:y + pH, x:x + pW] += patch_w

    count = np.maximum(count, 1e-8)
    out = (out_sum / count).astype(np.float32)

    # Unpad
    if pad_d > 0:
        out = out[:, :D - pad_d, :, :]
    if pad_h > 0:
        out = out[:, :, :H - pad_h, :]
    if pad_w > 0:
        out = out[:, :, :, :W - pad_w]
    return out

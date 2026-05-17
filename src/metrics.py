"""
Evaluation metrics for 3D material decomposition.

All metric functions accept numpy arrays in shape (k, D, H, W) for a single
volume or (B, k, D, H, W) for a batch. They return a float (or dict of floats
per material channel).

Exports:
    compute_rmse / compute_mae          -- numerical accuracy
    compute_psnr                         -- overall image quality
    compute_ssim_3d                      -- structural similarity (slice-averaged)
    compute_fsim_3d                      -- feature similarity (Zhang 2011, slice-averaged)
    compute_lpips_eval                   -- perceptual similarity (paper's metric)
    compute_edge_l1                      -- gradient-domain L1 (edge preservation)
    compute_tv_3d                        -- noise indicator
    compute_dice                         -- segmentation overlap (binarised at threshold)
    extract_line_profile                 -- 1D pixel array along a line
    evaluate_all                         -- computes all metrics and returns dict
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import maximum_filter
from skimage.metrics import structural_similarity as ssim_fn


def _slice_map(work_fn, k: int, D: int, n_jobs: int):
    """Run work_fn(ki, di) over all (k×D) slices, optionally threaded.

    Both skimage.SSIM (via scipy.ndimage filters) and our _fsim_2d (via
    scipy.ndimage.maximum_filter) release the GIL during their C code, so
    Python threads give near-linear speedup here despite the GIL.
    """
    tasks = [(ki, di) for ki in range(k) for di in range(D)]
    if n_jobs <= 1:
        return [work_fn(*t) for t in tasks]
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(lambda t: work_fn(*t), tasks))

# Channel index -> material name. Must match training target ordering.
# Re-exported from src.constants (single source of truth).
from src.constants import MATERIAL_NAMES  # noqa: E402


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
def _apply_mask(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Select voxels of arr (shape (k,D,H,W)) inside mask. Returns 1D array.

    mask=None  -> arr.ravel() (no masking)
    mask shape (D,H,W) bool -> broadcast over the k axis (one body mask shared
                                across all material channels — standard DECT
                                paper convention)
    mask shape matching arr  -> direct boolean select
    """
    if mask is None:
        return arr.ravel()
    if mask.ndim == 3:
        return arr[:, mask].ravel()
    return arr[mask]


def compute_rmse(pred: np.ndarray, gt: np.ndarray,
                 mask: Optional[np.ndarray] = None) -> float:
    """RMSE over all voxels of all materials.

    mask (D,H,W) bool: restrict to voxels where mask is True (e.g. body mask
    excluding air). Default None = no masking (backward-compatible).
    """
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)
    diff = _apply_mask(pred - gt, mask)
    if diff.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(diff ** 2)))


def compute_mae(pred: np.ndarray, gt: np.ndarray,
                mask: Optional[np.ndarray] = None) -> float:
    """MAE over all voxels of all materials. mask: see compute_rmse."""
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)
    diff = _apply_mask(pred - gt, mask)
    if diff.size == 0:
        return float("nan")
    return float(np.mean(np.abs(diff)))


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------
def compute_psnr(pred: np.ndarray, gt: np.ndarray,
                 data_range: Optional[float] = None,
                 mask: Optional[np.ndarray] = None) -> float:
    """PSNR in dB.

    data_range defaults to gt.max() - gt.min() (over the masked region if
    mask is given). mask (D,H,W) bool restricts MSE + range to body voxels.
    """
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)
    diff = _apply_mask(pred - gt, mask)
    if diff.size == 0:
        return float("nan")
    mse = float(np.mean(diff ** 2))
    if mse <= 0:
        return float("inf")
    if data_range is None:
        gt_sel = _apply_mask(gt, mask)
        data_range = float(gt_sel.max() - gt_sel.min())
        if data_range <= 0:
            data_range = 1.0
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


# ---------------------------------------------------------------------------
# SSIM (slice-averaged, per-material)
# ---------------------------------------------------------------------------
def compute_ssim_3d(pred: np.ndarray, gt: np.ndarray,
                    data_range: Optional[float] = None,
                    n_jobs: int = 1) -> float:
    """Average SSIM across axial slices (z-slices) and material channels.

    n_jobs > 1 uses a ThreadPoolExecutor over (k×D) slices. skimage.SSIM
    releases the GIL inside its C filter calls, so threads truly parallelise.
    """
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)
    k, D, H, W = pred.shape
    if min(H, W) < 7:
        return float("nan")
    if data_range is None:
        data_range = float(gt.max() - gt.min())
        if data_range <= 0:
            data_range = 1.0

    def work(ki: int, di: int) -> float:
        return ssim_fn(pred[ki, di], gt[ki, di], data_range=data_range)

    vals = _slice_map(work, k, D, n_jobs)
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
def _grad_mag_3d_single(x: np.ndarray) -> np.ndarray:
    """3D gradient magnitude of a (D,H,W) array. Returns (D,H,W) float64."""
    gz = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx = np.zeros_like(x)
    gz[1:] = x[1:] - x[:-1]
    gy[:, 1:] = x[:, 1:] - x[:, :-1]
    gx[:, :, 1:] = x[:, :, 1:] - x[:, :, :-1]
    return np.sqrt(gz ** 2 + gy ** 2 + gx ** 2 + 1e-12)


def compute_edge_l1(pred: np.ndarray, gt: np.ndarray, n_jobs: int = 1) -> float:
    """Mean absolute difference of gradient magnitudes.

    Lower means better edge preservation. Computed per-channel and accumulated,
    keeping memory at ~3-5 GB peak for a (3,800,512,512) volume instead of the
    ~60 GB peak of the old "all-channels-at-once" version.

    n_jobs > 1 runs channels in parallel via ThreadPoolExecutor (numpy ops
    release the GIL during their C code).
    """
    pred = _as_volume(pred)
    gt = _as_volume(gt)
    k = pred.shape[0]

    def channel_diff(ch: int):
        p = pred[ch].astype(np.float64, copy=False)
        g = gt[ch].astype(np.float64, copy=False)
        gp = _grad_mag_3d_single(p)
        gg = _grad_mag_3d_single(g)
        diff = np.abs(gp - gg)
        return float(diff.sum()), int(diff.size)

    if n_jobs <= 1 or k <= 1:
        results = [channel_diff(ch) for ch in range(k)]
    else:
        with ThreadPoolExecutor(max_workers=min(n_jobs, k)) as ex:
            results = list(ex.map(channel_diff, range(k)))

    total_sum = sum(s for s, _ in results)
    total_cnt = sum(c for _, c in results)
    if total_cnt == 0:
        return float("nan")
    return float(total_sum / total_cnt)


# ---------------------------------------------------------------------------
# TV (noise indicator)
# ---------------------------------------------------------------------------
def compute_tv_3d(v: np.ndarray, n_jobs: int = 1) -> float:
    """Total variation (mean absolute gradient) of a single volume.

    Compare pred TV with gt TV: if pred TV is too small, output is over-smoothed.

    Computed per-channel and averaged (numerically identical to the old
    "all-channels-at-once" formulation since all channels share the same shape).
    n_jobs > 1 runs channels in parallel via ThreadPoolExecutor.
    """
    v = _as_volume(v)
    k = v.shape[0]

    def channel_tv(ch: int) -> float:
        x = v[ch].astype(np.float64, copy=False)
        dz = float(np.abs(x[1:] - x[:-1]).mean())
        dy = float(np.abs(x[:, 1:] - x[:, :-1]).mean())
        dx = float(np.abs(x[:, :, 1:] - x[:, :, :-1]).mean())
        return dz + dy + dx

    if n_jobs <= 1 or k <= 1:
        vals = [channel_tv(ch) for ch in range(k)]
    else:
        with ThreadPoolExecutor(max_workers=min(n_jobs, k)) as ex:
            vals = list(ex.map(channel_tv, range(k)))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Dice (segmentation overlap after binarisation)
# ---------------------------------------------------------------------------
def compute_dice(pred: np.ndarray, gt: np.ndarray,
                 threshold_ratio: float = 0.10,
                 mask: Optional[np.ndarray] = None) -> float:
    """Dice coefficient between binarised pred and gt masks.

    Threshold is `threshold_ratio * gt.max()` per call — adaptive to each
    channel's dynamic range so the same ratio works for water (~1 g/cm^3),
    calcium (~0.13) and iodine (~0.012).

    mask (D,H,W) bool: restrict counting to body voxels (intersect with
    binarised masks before sum). Critical for LSQ baselines where false
    positives explode in air voxels.

    Returns NaN if gt has no positive values (no defined foreground), or if
    both binarised masks are empty after thresholding.
    """
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)

    gt_max = float(gt.max())
    if gt_max <= 0:
        return float("nan")
    threshold = threshold_ratio * gt_max

    mask_pred = pred > threshold
    mask_gt = gt > threshold
    if mask is not None:
        # mask is (D,H,W) bool — broadcast across the k channel axis
        if mask.ndim == 3:
            mask_pred = mask_pred & mask[None, ...]
            mask_gt = mask_gt & mask[None, ...]
        else:
            mask_pred = mask_pred & mask
            mask_gt = mask_gt & mask
    denom = int(mask_pred.sum()) + int(mask_gt.sum())
    if denom == 0:
        return float("nan")
    intersection = int(np.logical_and(mask_pred, mask_gt).sum())
    return float(2.0 * intersection / denom)


# ---------------------------------------------------------------------------
# FSIM (Feature Similarity Index, Zhang et al. 2011)
# ---------------------------------------------------------------------------
def _fsim_2d(p: np.ndarray, g: np.ndarray, T1: float = 0.85, T2: float = 160.0) -> float:
    """FSIM between two 2D arrays.

    Uses gradient magnitude (Sobel) + a phase-congruency-style activation
    derived from the gradient itself. This is the simplified "GM+PC-like"
    formulation common in image-similarity-measures and piq packages
    (avoids the heavy log-Gabor PC computation while preserving the
    edge-weighted similarity behaviour that matters for material maps).
    """
    p = p.astype(np.float64, copy=False)
    g = g.astype(np.float64, copy=False)

    # Central-difference gradient magnitude. Kept unchanged from the original
    # implementation so FSIM numerical values stay backward-compatible with
    # any previously-logged training validation numbers.
    def gradmag(x: np.ndarray) -> np.ndarray:
        gy = np.zeros_like(x)
        gx = np.zeros_like(x)
        gy[1:-1, :] = (x[2:, :] - x[:-2, :]) * 0.5
        gx[:, 1:-1] = (x[:, 2:] - x[:, :-2]) * 0.5
        return np.sqrt(gx ** 2 + gy ** 2 + 1e-12)

    GM_p = gradmag(p)
    GM_g = gradmag(g)

    # Phase-congruency surrogate = max gradient magnitude in a 3x3 neighbourhood.
    # scipy.ndimage.maximum_filter is C-implemented sliding-window max — replaces
    # an old np.stack-of-9-slices approach that allocated ~18 MB per call (=
    # ~170 GB allocator pressure across a single phantom's 9600 invocations).
    # Numerically identical output to the old approach.
    PC_p = maximum_filter(GM_p, size=3, mode="nearest")
    PC_g = maximum_filter(GM_g, size=3, mode="nearest")
    PC_max = np.maximum(PC_p, PC_g)

    # Per-pixel similarity terms
    S_GM = (2.0 * GM_p * GM_g + T2) / (GM_p ** 2 + GM_g ** 2 + T2)
    S_PC = (2.0 * PC_p * PC_g + T1) / (PC_p ** 2 + PC_g ** 2 + T1)
    S_L = S_GM * S_PC

    denom = float(PC_max.sum())
    if denom <= 0:
        return float("nan")
    return float((S_L * PC_max).sum() / denom)


def compute_fsim_3d(pred: np.ndarray, gt: np.ndarray,
                    n_jobs: int = 1) -> float:
    """Slice-averaged FSIM across z-slices and material channels.

    n_jobs > 1 threads the (k×D) slice loop. Each _fsim_2d call uses
    scipy.ndimage.maximum_filter (C, GIL-released) so threads scale well.
    """
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)
    k, D, H, W = pred.shape
    if min(H, W) < 7:
        return float("nan")

    def work(ki: int, di: int) -> float:
        return _fsim_2d(pred[ki, di], gt[ki, di])

    vals = [v for v in _slice_map(work, k, D, n_jobs) if np.isfinite(v)]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Synthesized HU RMSE (forward-project material decomposition to attenuation)
# ---------------------------------------------------------------------------
# NIST-style monochromatic mass attenuation coefficients (cm^2/g) for the
# three basis materials at the X-ray energies used in the simulator. Channel
# order matches MATERIAL_NAMES = (water, calcium=HA, iodine).
#
# Note: these are MONOCHROMATIC values at the labelled keV. For polychromatic
# 80 kVp / 140 kVp tube spectra, the true effective energies are lower (~50-
# 60 keV / ~75-85 keV). If your simulator's effective energies are known,
# override these defaults via the `mass_atten` argument.
#
# Source: NIST XCOM database (water = H2O, calcium = Ca10(PO4)6(OH)2 (HA,
# 39.9% Ca by mass), iodine = elemental I).
# Re-exported from src.constants (single source of truth).
from src.constants import DEFAULT_MASS_ATTEN_COEF  # noqa: E402


def synth_hu(mass_density: np.ndarray, energy_keV: int = 80,
             mass_atten: Optional[Tuple[float, float, float]] = None
             ) -> np.ndarray:
    """Forward-project (3, D, H, W) MASS DENSITY to HU at one energy.

    HU(E) = 1000 * (mu - mu_water) / mu_water  where  mu = sum_c rho_c * (mu/rho)_c.

    `mass_atten` overrides the NIST defaults (water, HA, iodine) at energy_keV.
    """
    if mass_atten is None:
        if energy_keV not in DEFAULT_MASS_ATTEN_COEF:
            raise KeyError(
                f"No default mass attenuation for energy_keV={energy_keV}; "
                f"available: {list(DEFAULT_MASS_ATTEN_COEF)}"
            )
        mass_atten = DEFAULT_MASS_ATTEN_COEF[energy_keV]
    coef = np.asarray(mass_atten, dtype=np.float64).reshape(-1, 1, 1, 1)
    md = _as_volume(mass_density).astype(np.float64, copy=False)
    if md.shape[0] != coef.shape[0]:
        raise ValueError(
            f"Channel count mismatch: mass_density has {md.shape[0]} "
            f"channels, mass_atten provides {coef.shape[0]}"
        )
    mu = (md * coef).sum(axis=0)              # (D, H, W) in cm^-1
    mu_water = float(mass_atten[0])           # rho_water=1.0 g/cm^3 by convention
    return 1000.0 * (mu - mu_water) / mu_water


def compute_hu_rmse(pred_md: np.ndarray, gt_md: np.ndarray,
                    energy_keV: int = 80,
                    mass_atten: Optional[Tuple[float, float, float]] = None,
                    mask: Optional[np.ndarray] = None) -> float:
    """RMSE in HU after forward-projecting decomposition to one energy.

    Inputs are expected in MASS DENSITY (g/cm^3). When body_mask is given,
    RMSE is computed inside body voxels only (matches paper convention).
    """
    hu_pred = synth_hu(pred_md, energy_keV=energy_keV, mass_atten=mass_atten)
    hu_gt = synth_hu(gt_md, energy_keV=energy_keV, mass_atten=mass_atten)
    diff = hu_pred - hu_gt
    if mask is not None:
        diff = diff[mask]
    return float(np.sqrt(np.mean(diff ** 2)))


# ---------------------------------------------------------------------------
# Line profile extraction
# ---------------------------------------------------------------------------
def extract_line_profile(volume: np.ndarray, line_cfg: Dict[str, Any]) -> List[float]:
    """Extract a 1D pixel array along a single axis through one material map.

    line_cfg fields:
        name      -- str, identifier
        direction -- 'x' | 'y' | 'z'
        material  -- 'water' | 'calcium' | 'iodine'  (selects channel)
        z, y, x   -- fixed axis indices (only the two axes orthogonal to
                     `direction` are required; the third axis is the range)
        x_range, y_range, z_range -- [start, end]  (inclusive start, exclusive end)

    Returns a Python list of floats (JSON-serialisable). Out-of-bounds indices
    are clipped silently to the volume extent.
    """
    volume = _as_volume(volume)
    k, D, H, W = volume.shape

    mat = line_cfg.get("material", "water")
    if mat not in MATERIAL_NAMES:
        raise ValueError(f"line_cfg.material={mat!r} not in {MATERIAL_NAMES}")
    ch = MATERIAL_NAMES.index(mat)

    direction = line_cfg["direction"]

    def _clip(v, lo, hi):
        return int(max(lo, min(hi - 1, v)))

    def _clip_range(rng, hi):
        a = int(max(0, min(hi, rng[0])))
        b = int(max(0, min(hi, rng[1])))
        if b <= a:
            b = a + 1
        return a, b

    if direction == "x":
        z = _clip(line_cfg["z"], 0, D)
        y = _clip(line_cfg["y"], 0, H)
        a, b = _clip_range(line_cfg["x_range"], W)
        return volume[ch, z, y, a:b].astype(np.float32).tolist()
    if direction == "y":
        z = _clip(line_cfg["z"], 0, D)
        x = _clip(line_cfg["x"], 0, W)
        a, b = _clip_range(line_cfg["y_range"], H)
        return volume[ch, z, a:b, x].astype(np.float32).tolist()
    if direction == "z":
        y = _clip(line_cfg["y"], 0, H)
        x = _clip(line_cfg["x"], 0, W)
        a, b = _clip_range(line_cfg["z_range"], D)
        return volume[ch, a:b, y, x].astype(np.float32).tolist()
    raise ValueError(f"line_cfg.direction={direction!r} must be 'x'/'y'/'z'")


# ---------------------------------------------------------------------------
# Per-material wrapper
# ---------------------------------------------------------------------------
def _per_material_metrics(pred: np.ndarray, gt: np.ndarray, fn,
                          metric_name: str,
                          n_jobs: int = 1,
                          inner_n_jobs: Optional[int] = None,
                          **fn_kwargs) -> Dict[str, float]:
    """Apply a (pred, gt) -> float metric function per material channel.

    Returns dict like {"rmse_water": ..., "rmse_calcium": ..., "rmse_iodine": ...}.
    Channel order is fixed by MATERIAL_NAMES.

    n_jobs > 1 runs the per-channel calls in parallel via ThreadPoolExecutor.
    Use this for metrics whose underlying numpy ops release the GIL (rmse, mae,
    psnr, dice).

    inner_n_jobs (if given) is forwarded to fn as `n_jobs=inner_n_jobs`. Use
    this for SSIM/FSIM which thread internally — set n_jobs=3 (outer over
    channels) and inner_n_jobs=ceil(total_threads/3) (inner over slices) so
    the total thread count stays bounded.
    """
    pred = _as_volume(pred)
    gt = _as_volume(gt)
    k = pred.shape[0]
    chans = list(range(min(k, len(MATERIAL_NAMES))))

    if inner_n_jobs is not None:
        fn_kwargs = dict(fn_kwargs)
        fn_kwargs["n_jobs"] = inner_n_jobs

    def work(ch: int):
        return MATERIAL_NAMES[ch], fn(pred[ch:ch + 1], gt[ch:ch + 1], **fn_kwargs)

    if n_jobs <= 1 or len(chans) <= 1:
        results = [work(ch) for ch in chans]
    else:
        with ThreadPoolExecutor(max_workers=min(n_jobs, len(chans))) as ex:
            results = list(ex.map(work, chans))

    return {f"{metric_name}_{name}": v for name, v in results}


# ---------------------------------------------------------------------------
# Convenience: compute everything
# ---------------------------------------------------------------------------
def evaluate_all(pred: np.ndarray, gt: np.ndarray, *,
                 lpips_eval_net: Optional[str] = "alex",
                 lpips_eval_device: str = "cpu",
                 lineprofile_configs: Optional[Sequence[Dict[str, Any]]] = None,
                 dice_threshold_ratio: float = 0.10,
                 compute_fsim: bool = True,
                 n_jobs: int = 1,
                 body_mask: Any = None,
                 body_mask_eps: float = 1e-2,
                 ) -> Dict[str, Any]:
    """Compute all metrics. Set lpips_eval_net=None to skip LPIPS-eval.

    If lineprofile_configs is given, also extract 1D arrays under keys
    `lp_<name>` (pred) and `lp_<name>_gt` (ground truth).

    Dice is computed per material with threshold = dice_threshold_ratio *
    gt.max() of that channel (default 0.10 = "10% of GT peak").

    Set compute_fsim=False to skip FSIM (the slowest metric — single-threaded
    pure-Python loop over 4800+ slices). Useful for quick LSQ baseline runs.

    n_jobs > 1 threads the SSIM and FSIM per-slice loops (others are already
    vectorised). Default 1 keeps training/validation behaviour unchanged.

    body_mask:
        None       -> no masking (default; backward compatible with training)
        "auto"     -> derive from GT: voxels where sum across material channels
                      exceeds body_mask_eps. Excludes air voxels — the standard
                      DECT-paper convention. Only RMSE/MAE/PSNR/dice use the
                      mask; SSIM/FSIM/edge_l1/TV are computed on the full volume
                      (they're either GIL-robust to constant air regions or
                      the air boundary itself is meaningful signal).
        ndarray    -> explicit (D,H,W) bool mask supplied by caller.
    """
    # ONE-TIME float64 cast at the top (rather than 18× duplicated inside each
    # metric call). All downstream metric functions use astype(np.float64,
    # copy=False) which is a no-op when dtype already matches → ~10x reduction
    # in memory bandwidth bound astype copies for full-volume baseline runs.
    pred = _as_volume(pred).astype(np.float64, copy=False)
    gt = _as_volume(gt).astype(np.float64, copy=False)

    # Resolve body mask (now that gt is in float64 we can read it cheaply).
    if isinstance(body_mask, str) and body_mask == "auto":
        body_mask = (gt.sum(axis=0) > body_mask_eps)
    # else: body_mask is already a numpy array or None

    # Inner thread budget for SSIM/FSIM when also threading across the 3
    # materials (avoids nested oversubscription). 8 outer × 3 channel-threads
    # = 24 total; we want total <= n_jobs so split: outer=3, inner=ceil(n/3).
    n_inner_ssim = max(1, (n_jobs + 2) // 3) if n_jobs > 1 else 1

    metrics: Dict[str, Any] = {
        # Aggregate (mixed across materials) — masked where applicable
        "rmse": compute_rmse(pred, gt, mask=body_mask),
        "mae": compute_mae(pred, gt, mask=body_mask),
        "psnr": compute_psnr(pred, gt, mask=body_mask),
        # SSIM / FSIM / edge_l1 / TV deliberately unmasked (see docstring)
        "ssim": compute_ssim_3d(pred, gt, n_jobs=n_jobs),
        "edge_l1": compute_edge_l1(pred, gt, n_jobs=n_jobs),
        "tv_pred": compute_tv_3d(pred, n_jobs=n_jobs),
        "tv_gt": compute_tv_3d(gt, n_jobs=n_jobs),
    }
    if compute_fsim:
        metrics["fsim"] = compute_fsim_3d(pred, gt, n_jobs=n_jobs)

    # Per-material breakdowns. RMSE/MAE/PSNR/dice are pure numpy and release
    # the GIL → thread across the 3 channels (n_jobs outer). SSIM/FSIM already
    # thread internally over (k×D) slices → outer=3 channels × inner=n/3 each.
    metrics.update(_per_material_metrics(
        pred, gt, compute_rmse, "rmse", n_jobs=n_jobs, mask=body_mask))
    metrics.update(_per_material_metrics(
        pred, gt, compute_mae, "mae", n_jobs=n_jobs, mask=body_mask))
    metrics.update(_per_material_metrics(
        pred, gt, compute_psnr, "psnr", n_jobs=n_jobs, mask=body_mask))
    metrics.update(_per_material_metrics(
        pred, gt, compute_ssim_3d, "ssim",
        n_jobs=3 if n_jobs > 1 else 1, inner_n_jobs=n_inner_ssim))
    if compute_fsim:
        metrics.update(_per_material_metrics(
            pred, gt, compute_fsim_3d, "fsim",
            n_jobs=3 if n_jobs > 1 else 1, inner_n_jobs=n_inner_ssim))
    metrics.update(_per_material_metrics(
        pred, gt, compute_dice, "dice",
        n_jobs=n_jobs,
        threshold_ratio=dice_threshold_ratio,
        mask=body_mask,
    ))

    if lpips_eval_net is not None:
        try:
            metrics[f"lpips_{lpips_eval_net}"] = compute_lpips_eval(
                pred, gt, net=lpips_eval_net, device=lpips_eval_device
            )
        except Exception as e:
            metrics[f"lpips_{lpips_eval_net}"] = float("nan")
            print(f"[metrics] LPIPS eval failed: {e}")

    if lineprofile_configs:
        for cfg in lineprofile_configs:
            try:
                name = cfg["name"]
                metrics[f"lp_{name}"] = extract_line_profile(pred, cfg)
                metrics[f"lp_{name}_gt"] = extract_line_profile(gt, cfg)
            except Exception as e:
                print(f"[metrics] line profile {cfg.get('name', '?')} failed: {e}")

    return metrics

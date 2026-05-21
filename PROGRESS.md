---
title: "Development Progress — CSA-GECU-Net"
tags:
  - progress
  - cross-slice-aware
  - gecc-unet
date_created: 2026-04-27
date_updated: 2026-05-21
---

# Development Progress

**Status:** ✅ RSNA submission shipped; journal-arm extension in pilot — adaptive per-voxel attention validated (4-epoch pilot val=0.391), HU-gated z-bias prior implemented as opt-in extension. 11-round MCCV pending.

---

## Final results — 6-round MCCV (`5.3_sweep02_newlambda`)

| Metric | Mean ± std (n = 30 test phantoms) |
|--------|----------------------------------|
| RMSE   | 0.0996 ± 0.0162 g/cm³ |
| MAE    | 0.0323 ± 0.0040 g/cm³ |
| **PSNR** | **20.82 ± 1.39 dB** |
| **SSIM** | **0.864 ± 0.026** |
| FSIM   | 0.974 ± 0.010 |
| LPIPS-VGG | 0.275 ± 0.020 |

**Best round:** round04 (val loss 0.1108).
**MCCV val loss:** 0.1255 ± 0.0085 (CV = 6.8%).

### Per-material highlights

| Material | RMSE | PSNR (dB) | SSIM | Dice |
|---------|------|-----------|------|------|
| Water   | 0.169 ± 0.028 | 16.24 ± 1.40 | 0.612 ± 0.081 | 0.856 ± 0.064 |
| Calcium | 0.036 ± 0.007 | 29.62 ± 1.77 | 0.982 ± 0.005 | 0.857 ± 0.046 |
| Iodine  | 0.002 ± 0.003 | 23.02 ± 8.16 | 0.980 ± 0.007 | 0.720 ± 0.131 |

### vs. LSQ-volconv baseline (n = 2 phantoms)

| | Direct inversion | CSA-GECU-Net | Improvement |
|---|---|---|---|
| Aggregate PSNR | 14.07 dB | 20.82 dB | **+6.75 dB** |
| Aggregate SSIM | 0.385 | 0.864 | **2.24×** |
| Iodine PSNR | −6.15 dB | 23.02 dB | **+29.17 dB** |
| Iodine Dice | 0.023 | 0.720 | **30.92×** |
| Calcium PSNR | 16.52 dB | 29.62 dB | **+13.10 dB** |
| Calcium Dice | 0.093 | 0.857 | **9.18×** |

---

## Completed checkpoints

### ✅ CP1 — Core skeleton (Apr 27)
- `src/models.py` — GECCUNet2D + NonLocalFeatureExtractor (z-weighted, configurable)
- `src/losses.py` — TVLoss3D, PerceptualLoss3D, LPIPSLoss3D, HybridLoss3D
- `src/utils.py`, `src/datasets.py`, `src/metrics.py`
- `scripts/smoke_test.py` validation passing

### ✅ CP2 — Training & evaluation pipeline (Apr 28-30)
- `scripts/train.py` — main training entry
- `scripts/evaluate.py` — sliding-window inference + metrics
- `scripts/run_mccv.py` — Monte-Carlo CV orchestrator (parallel multi-GPU)

### ✅ CP3 — Hyperparameter screening (Apr 29 – May 2)
Done across 4 phases (all configs/results archived in `configs/old/` and `results/5.1-5.2/`, `results/5.3/`):
- **Phase 1**: 5 perceptual-loss variants → LPIPS-AlexNet wins
- **Phase 2**: β-screening → β_xy = 1.5 wins (mild xy-bias)
- **Phase 3**: Per-material LPIPS weighting → `perc_iodine_weight = 5×`
- **Phase 4**: Lambda re-balance → `λ_L1=1.0, λ_perc=0.054, λ_TV=1.16` (target loss balance 50/30/20)

Final config: [`configs/5.3_sweep02.yaml`](configs/5.3_sweep02.yaml)

### ✅ CP4 — 6-round MCCV (May 3-5)
- 54 phantoms total, each round draws 5 test + 5 val + 44 train
- Cross-round test overlap ≤ 2 phantoms
- Per round: ~22 hours train (early-stop at 33-62 epochs) + ~1 hour eval
- Total: ~5 days wall-clock on 3 × RTX 4090 (2 rounds per GPU)
- All 6 rounds: full per-phantom test eval + preview PNGs + line profiles

### ✅ CP5 — Baseline comparison (May 4-5)
- **LSQ-volconv** (`scripts/baseline_lsq.py`): direct-inversion baseline with body mask + multi-threaded eval. Run on 2 phantoms (female_pt106, male_pt155).
- **Xue 2017** (`scripts/baseline_xue2017.py`): statistical multi-material decomposition. Demo run on female_pt106.
- New eval extensions: per-material breakdown, FSIM, Dice, line profiles, body-mask metrics.

### ✅ CP6 — Visualization & support documents (May 5)
- `scripts/viz_lineprofile_locations.py` — overlays line samples on GT slices
- `scripts/viz_lineprofile_recolor.py` — re-renders profiles with color-matched legend
- Support document (`~/Desktop/support document.docx`) — quantitative table + figures with captions

### ✅ CP7 — Adaptive per-voxel attention (May 12-13)
Replaces the static (alpha_z, beta_xy) neighbor-selection scheme with a per-voxel learnable softmax over a 30-candidate pool:
- `AdaptiveAttentionHead` (1×1×1 Conv3D MLP, ~96 K params total across 9 LNFA heads) added to `src/models.py`.
- `EdgeConditionedConv` aggregation switches from uniform mean to attention-weighted sum when `adaptive_attention: true`.
- Candidate pool forced to **isotropic** distance ordering (alpha=beta=1) so z and xy directions are both well-represented; attention learns the actual weighting at runtime.
- `scripts/export_attention.py` — exports per-stage attention map + z-bias score volume + axial/coronal overlay PNGs for paper Figure F.
- Synced across Linux/CUDA project and Mac/MPS port (`CSA-GECU-Net_mac/`); `src/models.py` diff = 0.
- 4-epoch pilot on `5.3_sweep02_t2t3.yaml` (RTX 4090, bs=1, amp=bf16, 92.5 M params): train 0.582 → 0.268, val 6.502 → **0.391** (monotone), 1 h 57 m wall-clock. Epoch-1 val spike traced to `l2_water` warm-up; resolves by epoch 2.

### ✅ CP8 — Refactor: GECCUNet3D → GECCUNet2D (May 18)
- Renamed the model class to reflect the actual architecture (2D convolutional backbone wrapping a 3D non-local block).
- Removed legacy backward-compat aliases (`GECCUNet3D`, `LNFABlock3D`, `ConvBlock3D`, `EncoderBlock3D`, `DecoderBlock3D`, `NonLocalFeatureExtractor3D`).
- All call sites updated: `train.py`, `evaluate.py`, `smoke_test.py`, `notebooks/02_visualize_outputs.ipynb`.
- Old checkpoints from CP1–CP7 require a state-dict-key compatibility check before reload (PyTorch generally serializes attribute names rather than class names; expect bit-exact compatibility but confirm before re-using).

### ✅ CP9 — HU-gated z-bias attention prior (May 19, opt-in default-OFF)
Injects a physical prior into the adaptive attention: high-HU voxels (bone / contrast-filled vessel — z-elongated structures) weight z-direction neighbours more.
- `ZBiasConfig` dataclass + fail-fast validation in `src/models.py`.
- Bias term `lambda * sigmoid((HU - hu0) / tau) * w_c` injected into `AdaptiveAttentionHead` softmax logits.
- `w_c` = standardized z-favoured proximity weights over the selected candidate pool (fixed, no grad).
- `lambda` = per-LNFA-stage learnable scalar (nn.Parameter); L2 penalty `lambda_l2` keeps it bounded.
- `g(HU)` = sigmoid gate that activates the prior only on physically z-elongated voxels.
- Bit-exact preserving when disabled (state_dict keys unchanged); RSNA champion results untouched.
- `configs/5.3_sweep02_t2t3.yaml` — 8 `hu_zbias_*` knobs (default `hu_zbias_prior: false`).
- `scripts/verify_hu_zbias.py` + `configs/smoke_zbias.yaml` + `scripts/_capture_ref.py` — self-test harness (compile + import + OFF-parity bit-exact + ON-mode gradient flow + invalid-config fail-fast).
- `scripts/train.py` — `run_epoch` logs `zbias_reg` and adds the L2 term to the optimized loss (outside autocast, DDP-safe).

---

## Outstanding (deferred to journal)

- [ ] Run LSQ on remaining 28 test phantoms for fair n=30 vs n=30 comparison
- [ ] Full Xue 2017 baseline across 30 test phantoms
- [ ] Anatomical region-level (chest vs abdomen) per-material breakdown
- [ ] Optional: 3D U-net baseline (GECCU minus LNFA + ECC modules)
- [ ] Verify old CP1–CP7 checkpoints reload cleanly under the renamed `GECCUNet2D` class
- [ ] 11-round MCCV with adaptive attention (`5.3_sweep02_t2t3.yaml`, `hu_zbias_prior: false`) — baseline arm
- [ ] 11-round MCCV with adaptive attention + HU-gated z-bias prior (`hu_zbias_prior: true`) — ablation arm
- [ ] Paper Figure F: per-stage z-bias score maps over vessel / liver / bone ROIs (uses `scripts/export_attention.py`)

更前瞻的 journal-arm roadmap (denoising / vol fraction / HU RMSE / multi-baseline 复现 / clinical / kev input / PCCT / 6-material decomposition) → [NEXT_STEPS.md](NEXT_STEPS.md)

---

## Key engineering notes

- **Body mask convention**: RMSE / MAE / PSNR / Dice are computed only inside body voxels (`gt.sum(axis=0) > 1e-2`). SSIM / FSIM / edge_L1 / TV are computed on the full volume.
- **Memory-efficient metrics**: `compute_edge_l1` and `compute_tv_3d` are now per-channel + ThreadPoolExecutor parallelized (peak memory ~5 GB instead of ~60 GB on full 3×800×512×512 volumes).
- **One-time astype**: `evaluate_all` casts pred/gt to float64 once at top level; downstream metric calls use `.astype(..., copy=False)` (no-op when dtype matches), ~10× reduction in memory bandwidth.
- **MCCV split manifests** stored in `results/5.3_sweep02_newlambda_summary/round0?/split_manifest.json` for reproducibility.
- **Per-round checkpoints** at `results/5.3_sweep02_newlambda/round0?/checkpoints/best_model.pth` (1.1 GB each).

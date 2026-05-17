# Development Progress

**Status:** ✅ RSNA submission ready — 6-round MCCV complete, baseline comparison done, support document with quantitative table delivered.

Last updated: 2026-05-05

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
- `src/models.py` — GECCUNet3D + NonLocalFeatureExtractor3D (z-weighted, configurable)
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

---

## Outstanding (deferred to journal)

- [ ] Run LSQ on remaining 28 test phantoms for fair n=30 vs n=30 comparison
- [ ] Full Xue 2017 baseline across 30 test phantoms
- [ ] Anatomical region-level (chest vs abdomen) per-material breakdown
- [ ] Optional: 3D U-net baseline (GECCU minus LNFA + ECC modules)

---

## Key engineering notes

- **Body mask convention**: RMSE / MAE / PSNR / Dice are computed only inside body voxels (`gt.sum(axis=0) > 1e-2`). SSIM / FSIM / edge_L1 / TV are computed on the full volume.
- **Memory-efficient metrics**: `compute_edge_l1` and `compute_tv_3d` are now per-channel + ThreadPoolExecutor parallelized (peak memory ~5 GB instead of ~60 GB on full 3×800×512×512 volumes).
- **One-time astype**: `evaluate_all` casts pred/gt to float64 once at top level; downstream metric calls use `.astype(..., copy=False)` (no-op when dtype matches), ~10× reduction in memory bandwidth.
- **MCCV split manifests** stored in `results/5.3_sweep02_newlambda_summary/round0?/split_manifest.json` for reproducibility.
- **Per-round checkpoints** at `results/5.3_sweep02_newlambda/round0?/checkpoints/best_model.pth` (1.1 GB each).

# Development Progress

**Status: ✅ All 3 checkpoints complete. Project ready for real data.**

## ✅ Checkpoint 1 — Core skeleton

- `src/__init__.py`
- `src/models.py`      — GECCUNet3D, NonLocalFeatureExtractor3D (z-weighted default)
- `src/losses.py`      — TVLoss3D, PerceptualLoss3D (baseline), LPIPSLoss3D, HybridLoss3D
- `src/utils.py`       — config loading, seed, checkpoint, device, JSON logging
- `configs/`           — 5 experiment configs (exp1~4 main + exp5 ablation) + smoke
- `scripts/smoke_test.py` — runs without real data
- `requirements.txt`

**Validated**: `python scripts/smoke_test.py` passes all 3 sections on CPU:
```
[1] Non-local z-bias:         ✓ PASS  (mean|dz|: 0.80 → 2.60, mean|dxy|: 0.95 → 0.35)
[2] All perceptual variants:  ✓ PASS  (5 variants forward + backward OK)
[3] Full model one-step:      ✓ PASS  (forward + backward + optimizer step)
```

## ✅ Checkpoint 2 — Training & evaluation pipeline

- `src/metrics.py`  — RMSE, MAE, PSNR, SSIM (3D), LPIPS-eval, edge_l1, TV
- `src/datasets.py` — MECT3DDataset with glob loader + synthetic fallback + sliding-window inference
- `scripts/train.py`    — CLI: `python scripts/train.py --config configs/expN.yaml`
- `scripts/evaluate.py` — CLI: `python scripts/evaluate.py --exp-dir results/expN`

**Validated** end-to-end with `configs/smoke.yaml`:
- `train.py` runs 1 epoch → saves `best_model.pth` + `train_log.jsonl` + `summary.json`
- `evaluate.py` loads it, runs sliding-window inference, saves `metrics.json`

## ✅ Checkpoint 3 — Analysis notebooks & docs

- `notebooks/01_compare_results.ipynb` — loads all `metrics.json`, produces table + bar charts + rank comparison + ablation pairing
- `notebooks/02_visualize_outputs.ipynb` — side-by-side slice visualization, prediction vs. GT vs. error maps across all experiments
- `README.md`

## Experimental plan summary

| # | Config | Perceptual | β_xy | Notes |
|---|--------|-----------|------|-------|
| 1 | exp1_vgg19_baseline  | vgg19_naive  | 9 | Baseline (original notebook) |
| 2 | exp2_lpips_vgg       | lpips_vgg    | 9 | LPIPS with VGG-16 |
| 3 | exp3_lpips_alex      | lpips_alex   | 9 | LPIPS with AlexNet (paper best) |
| 4 | exp4_lpips_squeeze   | lpips_squeeze| 9 | LPIPS with SqueezeNet |
| 5 | exp5_ablation_iso    | [winner of 1~4] | **1** | Ablation: isotropic distance |

Run order: exp1 → exp2 → exp3 → exp4 → (pick winner) → fill exp5 config → exp5.

## What the user still needs to do

1. **Fill in real data paths** in `configs/exp*.yaml` under `data:` once
   simulation data is ready (see README "Preparing real data").
2. **Tune `lambda_1`** for each perceptual loss. Starting values are based on
   the smoke test's measured loss magnitudes, but final values should be
   chosen once L1 magnitude on real data is known.
3. **After exp1~4**: update `configs/exp5_ablation_iso.yaml` so
   `loss.perc_type` and `loss.lambda_1` match the winning experiment.

## Key engineering notes

- **Padding mode**: `NonLocalFeatureExtractor3D.forward` uses `replicate`
  padding, not `reflect`. This is a FIX vs. the original notebook — with
  reflect, the deepest encoder layer's spatial dim (2) is too small for the
  K=9 search window's pad=4. See comment in `src/models.py`.
- **MPS unsupported**: Apple Silicon's MPS backend does not support Conv3D
  or 5D `aten::mean.dim`. `get_device` auto-selects `cuda` or `cpu`; use
  `--device cpu` for local smoke tests on Mac.
- **Back-compat**: setting `alpha_z=1.0, beta_xy=1.0` gives identical
  behavior to the original isotropic notebook; state_dicts remain loadable
  either way (the two weights live in buffers, not parameters).

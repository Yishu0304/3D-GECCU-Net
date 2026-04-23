# 3D GECCU-net — Perceptual Loss Comparison

Engineered project for comparing **4 perceptual loss configurations + 1
ablation** on a 3D Graph Edge-Conditioned Convolution U-net for multi-energy
CT material decomposition.

## Experiments

| # | Config | Perceptual loss | Non-local distance |
|---|--------|----------------|-------------------|
| 1 | `exp1_vgg19_baseline.yaml`   | naive VGG-19 feature MSE (original notebook)          | z-weighted (α=1, β=9) |
| 2 | `exp2_lpips_vgg.yaml`        | LPIPS with VGG-16 + learned calibration               | z-weighted (α=1, β=9) |
| 3 | `exp3_lpips_alex.yaml`       | LPIPS with AlexNet + learned calibration (paper best) | z-weighted (α=1, β=9) |
| 4 | `exp4_lpips_squeeze.yaml`    | LPIPS with SqueezeNet + learned calibration           | z-weighted (α=1, β=9) |
| 5 | `exp5_ablation_iso.yaml`     | [winner of exp1~4]                                    | **isotropic (α=1, β=1)** |

Everything else — model architecture, training schedule, L1 and TV
coefficients, data — is held constant across experiments so perceptual loss
and distance metric are the only variables.

## Quick start

```bash
# 1. Install dependencies (once)
pip install -r requirements.txt

# 2. Validate the code without any real data (passes in ~2 min on CPU)
python scripts/smoke_test.py

# 3. (Optional) sanity-check the full train/eval loop on synthetic data
python scripts/train.py    --config configs/smoke.yaml
python scripts/evaluate.py --exp-dir results/smoke

# 4. When real data arrives: fill in data globs in exp*.yaml under `data:`
#    (see "Preparing real data" below), then run:
python scripts/train.py    --config configs/exp1_vgg19_baseline.yaml
python scripts/evaluate.py --exp-dir results/exp1_vgg19_baseline
# ... same for exp2, exp3, exp4

# 5. After exp1~4 finish, pick the winning perceptual loss and edit
#    configs/exp5_ablation_iso.yaml (set loss.perc_type and loss.lambda_1 to
#    match the winner). Then run exp5:
python scripts/train.py    --config configs/exp5_ablation_iso.yaml
python scripts/evaluate.py --exp-dir results/exp5_ablation_iso

# 6. Open the analysis notebooks
jupyter lab notebooks/01_compare_results.ipynb
jupyter lab notebooks/02_visualize_outputs.ipynb
```

## Preparing real data

Each volume should be a `.npy` file:
- **Input**: shape `(m, D, H, W)` float32, where `m` = number of energy bins.
- **Target**: shape `(k, D, H, W)` float32, where `k` = number of basis materials.

Input and target files are paired by **sorted filename order**. Example layout:
```
data/
├── train/
│   ├── input_000.npy   target_000.npy
│   ├── input_001.npy   target_001.npy
│   └── ...
└── val/
    ├── input_000.npy   target_000.npy
    └── ...
```

Then in each `configs/exp*.yaml`, under `data:`, uncomment and fill:
```yaml
data:
  train_input_glob:  "data/train/input_*.npy"
  train_target_glob: "data/train/target_*.npy"
  val_input_glob:    "data/val/input_*.npy"
  val_target_glob:   "data/val/target_*.npy"
  # keep synthetic block — it is ignored when all four globs are provided
```

## Project layout

```
3D_GECCU_net/
├── src/
│   ├── models.py       # GECCUNet3D with z-weighted non-local distance (α_z, β_xy)
│   ├── losses.py       # TVLoss3D, PerceptualLoss3D (baseline), LPIPSLoss3D, HybridLoss3D
│   ├── datasets.py     # MECT3DDataset + synthetic generator + sliding-window inference
│   ├── metrics.py      # RMSE, MAE, PSNR, SSIM, LPIPS-eval, edge_l1, TV
│   └── utils.py        # Config loading, seed, checkpoint, device, JSONL logging
├── configs/
│   ├── exp1_vgg19_baseline.yaml
│   ├── exp2_lpips_vgg.yaml
│   ├── exp3_lpips_alex.yaml
│   ├── exp4_lpips_squeeze.yaml
│   ├── exp5_ablation_iso.yaml
│   └── smoke.yaml      # tiny config for end-to-end CPU validation
├── scripts/
│   ├── smoke_test.py   # runs in ~2 min, no real data needed
│   ├── train.py        # python scripts/train.py --config configs/expN.yaml
│   └── evaluate.py     # python scripts/evaluate.py --exp-dir results/expN
├── notebooks/
│   ├── 01_compare_results.ipynb
│   └── 02_visualize_outputs.ipynb
├── results/            # auto-created per-experiment directories
│   └── <exp_name>/
│       ├── config_used.yaml
│       ├── checkpoints/{best,last}_model.pth
│       ├── logs/{train_log,eval_per_volume}.jsonl
│       ├── metrics.json
│       └── summary.json
├── requirements.txt
├── PROGRESS.md
└── README.md
```

## Key design choices

### Why the z-weighted non-local distance?

In this 3D CT context, `z` is the slice axis. The local convolution branches
(3×3×3, 5×5×5, 7×7×7) already cover xy-plane correlations densely. The
non-local branch should contribute **cross-slice** context. The anisotropic
weighted distance

```
d_weighted = sqrt(α_z · dz² + β_xy · (dy² + dx²))
```

with `α_z=1, β_xy=9` makes xy-displacement 3× more expensive during ranking,
so the top-N closest non-local voxels concentrate along the z-axis.

Setting `β_xy=1` recovers the original isotropic behavior (this is what `exp5`
tests). Setting `α_z=1.0, β_xy=1.0` completely reverts to the notebook's
original behavior — all existing state_dicts remain compatible.

### Why these specific perceptual loss variants?

Zhang et al. (CVPR 2018) showed that:
- All three backbones (VGG-16, AlexNet, SqueezeNet) work well "off-the-shelf".
- Adding a small learned linear calibration (LPIPS) gives additional gains.
- AlexNet narrowly wins in their experiments (and is also 6× faster than VGG).

By including all four perceptual configurations plus the original naive
VGG-19 baseline as a control, the ablation cleanly answers:
1. "Does LPIPS calibration help vs. raw features?" (compare exp1 vs. exp2)
2. "Which backbone is best?" (compare exp2 vs. exp3 vs. exp4)
3. "Does z-weighted distance help?" (compare winner vs. exp5)

## Useful flags

```bash
# override device for Mac testing (MPS doesn't support Conv3D)
python scripts/train.py --config configs/expN.yaml --device cpu

# limit epochs for quick inspection
python scripts/train.py --config configs/expN.yaml --max-epochs 5

# resume from a checkpoint
python scripts/train.py --config configs/expN.yaml --resume results/expN/checkpoints/last_model.pth

# evaluate with a different LPIPS backbone (eval must differ from training)
python scripts/evaluate.py --exp-dir results/exp3_lpips_alex --lpips-eval-net vgg
```

## References

- Shi et al., "Multi-energy CT material decomposition using graph model
  improved CNN", MBEC 2024 — original 2D GECCU-net paper.
- Zhang et al., "The Unreasonable Effectiveness of Deep Features as a
  Perceptual Metric", CVPR 2018 — LPIPS and BAPPS dataset.

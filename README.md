# 3D CSA-GECU-Net

Cross-Slice-Aware Graph Edge-Conditioned U-Net for **dual-energy CT
multi-material decomposition** (water / calcium / iodine), trained and
evaluated on XCAT phantom DECT simulations.

---

## Latest results (6-round MCCV, n = 30 test phantoms)

| Aggregate | Per-material PSNR | Per-material Dice |
|---|---|---|
| **PSNR 20.82 ± 1.39 dB** | water 16.24 dB | water 0.86 |
| **SSIM 0.864 ± 0.026** | calcium 29.62 dB | calcium 0.86 |
| FSIM 0.974 ± 0.010 | **iodine 23.02 dB** | **iodine 0.72** |
| LPIPS-VGG 0.275 ± 0.020 | | |

vs. LSQ-volconv direct-inversion baseline: **+6.75 dB aggregate PSNR**;
**+29.17 dB iodine PSNR**; **30.9× iodine Dice**.

See [`PROGRESS.md`](PROGRESS.md) for full results table and method history.

---

## Project layout

```
3D-GECCU-Net/
├── src/                          # Core code
│   ├── models.py                 # CSA-GECU-Net (z-weighted non-local + ECC + U-Net)
│   ├── losses.py                 # L1 + per-material LPIPS + TV
│   ├── datasets.py               # Real (XCAT phantom) + synthetic loaders
│   ├── metrics.py                # RMSE, MAE, PSNR, SSIM, FSIM, Dice, LPIPS-eval, line profiles
│   └── utils.py
│
├── configs/                      # 3 active configs (others archived in old/)
│   ├── 5.3_sweep02.yaml          # FINAL paper config (used by current MCCV)
│   ├── lineprofiles.yaml         # 4 line-profile sample positions
│   ├── smoke.yaml                # smoke-test mini-config
│   └── old/                      # 18 archived hyperparameter-sweep configs
│
├── scripts/                      # Active entry points (others archived in old/)
│   ├── train.py                  # main training
│   ├── evaluate.py               # sliding-window inference + per-volume metrics
│   ├── run_mccv.py               # Monte-Carlo CV orchestrator
│   ├── baseline_lsq.py           # LSQ-volconv direct-inversion baseline
│   ├── baseline_xue2017.py       # Xue 2017 statistical decomposition baseline
│   ├── viz_lineprofile_locations.py   # overlay line positions on GT slices
│   ├── viz_lineprofile_recolor.py     # re-render line profiles with matched colors
│   ├── smoke_test.py             # quick CPU sanity check
│   ├── warm_cache.py             # pre-warm Linux page cache before training
│   ├── material_decomp_gt.py     # 3-channel GT generator (XCAT label phantom → density maps)
│   ├── material_decomp_gt_v2.py  # 6-channel GT generator (extended materials)
│   └── old/                      # 6 archived sweep / k-fold scripts
│
├── notebooks/
│   ├── 01_compare_results.ipynb
│   └── 02_visualize_outputs.ipynb
│
└── results/                      # Per-experiment output directories
    ├── 5.3_sweep02_newlambda/                 # CURRENT MCCV (12 GB, 6 rounds × checkpoints + previews)
    ├── 5.3_sweep02_newlambda_summary/         # paper-ready summary (2.3 MB, aggregate.json + splits)
    ├── baseline_lsq_volconv_test/             # LSQ on female_pt106
    ├── baseline_lsq_male_pt155/               # LSQ on male_pt155
    ├── baseline_xue2017_full/                 # Xue 2017 baseline (multi-phantom)
    ├── baseline_xue2017_demo_v2/              # Xue 2017 demo on female_pt106
    └── viz/                                    # standalone visualization outputs
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Sanity check (CPU, ~2 min)
python scripts/smoke_test.py
python scripts/train.py    --config configs/smoke.yaml
python scripts/evaluate.py --exp-dir results/smoke

# 3. Train one round of the paper config
python scripts/train.py --config configs/5.3_sweep02.yaml
python scripts/evaluate.py --exp-dir results/5.3_sweep02

# 4. Full 6-round MCCV (multi-GPU, takes ~5 days on 3× RTX 4090)
python scripts/run_mccv.py \
    --config configs/5.3_sweep02.yaml \
    --num-rounds 6 \
    --test-size 5 --val-size 5 \
    --max-overlap 2 \
    --gpus 2 3 4 --slots-per-gpu 2

# 5. Baselines (CPU)
python scripts/baseline_lsq.py \
    --phantoms female_pt106 male_pt155 \
    --data-root /path/to/phantoms \
    --out-dir results/baseline_lsq \
    --volume-conservation        # adds vol-cons constraint, body mask is auto

python scripts/baseline_xue2017.py \
    --phantoms female_pt106 \
    --data-root /path/to/phantoms \
    --out-dir results/baseline_xue2017
```

---

## Data format

GT material decomposition raw files (one per material, float32):
```
{data_root}/material_decomp_gt_iodine/
├── {phantom_id}_water_512x512x800.raw
├── {phantom_id}_calcium_512x512x800.raw
└── {phantom_id}_iodine_512x512x800.raw
```

Energy-bin attenuation files (HU, float32):
```
{data_root}/80kvp_iodine/{phantom_id}_512x512x800.raw
{data_root}/140kvp_iodine/{phantom_id}_512x512x800.raw
```

Each `.raw` is 800 × 512 × 512 voxels of `float32`.

---

## Method summary

**CSA-GECU-Net** = Cross-Slice-Aware Graph Edge-Conditioned U-Net.

Three architectural ideas:

1. **Cross-slice non-local feature extractor** — for each voxel, finds top-N
   nearest neighbours within an anisotropic search window (`α_z=1, β_xy=1.5`)
   biased toward longer z-range, then aggregates their features. Captures
   inter-slice dependencies missed by 3D convolutions alone.

2. **Edge-conditioned ECC graph block** — message-passing layer where edge
   features (relative position + voxel intensity difference) modulate
   neighbour aggregation, letting the network adapt to local anatomy.

3. **3D U-Net backbone** — encoder/decoder with skip connections; the above
   modules attach at the deepest stages where context matters most.

**Training loss:** weighted L1 + per-material LPIPS-AlexNet (5× iodine boost) +
3D TV. λ values balanced to 50/30/20 contribution split (`λ_L1=1.0,
λ_perc=0.054, λ_TV=1.16`).

**Evaluation protocol:** 6-round Monte Carlo cross-validation (test 5,
val 5, train 44 phantoms per round; cross-round test overlap ≤ 2). Metrics
computed inside body mask (excludes air voxels) for RMSE / MAE / PSNR / Dice;
SSIM / FSIM / edge_L1 / TV computed on full volume.

---

## Useful flags

```bash
# CPU-only override (Mac MPS doesn't support Conv3D)
python scripts/train.py --config configs/5.3_sweep02.yaml --device cpu

# Limit epochs for inspection
python scripts/train.py --config configs/5.3_sweep02.yaml --max-epochs 5

# Resume from checkpoint
python scripts/train.py --config configs/5.3_sweep02.yaml \
    --resume results/5.3_sweep02/checkpoints/last_model.pth

# Eval with different LPIPS backbone (must differ from training loss)
python scripts/evaluate.py --exp-dir results/5.3_sweep02 --lpips-eval-net vgg

# LSQ baseline display option: keep air voxels visible (default masks them)
python scripts/baseline_lsq.py --body-mask none ...
```

---

## References

- Shi et al., "Multi-energy CT material decomposition using graph model
  improved CNN", **MBEC 2024** — original 2D GECCU-net.
- Xue et al., "Statistical image-domain multimaterial decomposition for
  dual-energy CT", **Med. Phys. 2017** — statistical baseline (`baseline_xue2017.py`).
- Niu et al., "Iterative image-domain decomposition for dual-energy CT",
  **Med. Phys. 2014** — TV-regularized 2-material baseline.
- Zhang et al., "The Unreasonable Effectiveness of Deep Features as a
  Perceptual Metric", **CVPR 2018** — LPIPS metric.
- Liu et al., "Quantitative imaging of element composition and mass fraction
  using dual-energy CT", **Med. Phys. 2009** — volume-conservation constraint
  used in `baseline_lsq.py`.

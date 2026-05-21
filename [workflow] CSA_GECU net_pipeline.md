---
title: "Cross-Slice-Aware GECCU-Net code execution map"
tags:
  - workflow
  - cross-slice-aware
  - gecc-unet
  - pipeline
date_created: 2026-05-12
---

# Cross-Slice-Aware GECCU-Net 完整 code execution map

*入口 script：`scripts/train.py` · `scripts/evaluate.py` · `scripts/run_mccv.py` · 数学方法见 `[physics] geccunet_method.md`*

------------------------------------------------------------------------

## 0. Project layout

```
Cross-Slice-Aware Graph Edge-Conditioned U-Net/
├── configs/
│   ├── 5.3_sweep02.yaml             # CHAMPION paper config (CP1-CP6)
│   ├── 5.3_sweep02_t2t3.yaml        # Adaptive-attention variant (CP7) + HU prior knobs (CP9)
│   ├── smoke_zbias.yaml             # HU-prior smoke test (CP9)
│   ├── lineprofiles.yaml            # 4 line-profile 采样位置
│   ├── smoke.yaml                   # 快速 smoke 测试
│   └── old/                         # 18 个历史 sweep (archived)
│
├── src/
│   ├── models.py                    # GECCUNet2D + adaptive attn + HU prior (§5)
│   ├── losses.py                    # HybridLoss3D (§6)
│   ├── datasets.py                  # 数据加载 + sliding window inference (§3, §8)
│   ├── metrics.py                   # 评估指标 (§9)
│   ├── constants.py                 # SSoT (材料 / 能量 / pitch 常量)
│   ├── physics_utils.py             # mass-attenuation 矩阵
│   ├── material_decomp_common.py    # GT 生成共享 helpers
│   ├── viz.py                       # plot helpers
│   ├── utils.py                     # config / checkpoint / seed / device
│   └── old/                         # archived 前代实现
│
├── scripts/
│   ├── train.py                     # 单 round 训练入口 (§5)
│   ├── evaluate.py                  # 单 round 评估入口 (§7)
│   ├── run_mccv.py                  # MCCV orchestrator, 多 round 并行 (§6)
│   ├── baseline_lsq.py              # LSQ-volconv direct-inversion baseline (§10.1)
│   ├── baseline_xue2017.py          # Xue 2017 PWSQS statistical baseline (§10.2)
│   ├── material_decomp_gt.py        # XCAT phantom → GT material map (§1)
│   ├── material_decomp_gt_v2.py     # GT generator v2 (revised LUT)
│   ├── export_attention.py          # 导出 attention map + z-bias score PNG (CP7, §11)
│   ├── verify_hu_zbias.py           # HU prior 验证 harness (CP9, §11.5)
│   ├── _capture_ref.py              # verify_hu_zbias 辅助 (snapshot reference state)
│   ├── viz_lineprofile_locations.py # GT slice overlay with line positions
│   ├── viz_lineprofile_recolor.py   # 重绘 line profile (统一配色)
│   ├── warm_cache.py                # page-cache 预热 (SMB)
│   ├── quick_preview.py             # 单 phantom inference 预览
│   ├── smoke_test.py                # CPU/CUDA 快速 sanity check
│   └── old/                         # archived 前代 scripts
│
├── notebooks/
│   ├── 01_compare_results.ipynb     # 跨 exp 表 + bar chart
│   └── 02_visualize_outputs.ipynb   # per-phantom output viewer
│
├── results/<exp_name>/round<N>/     # 单 round 输出
│   ├── config_used.yaml
│   ├── checkpoints/{best,last}_model.pth
│   ├── logs/train_log.jsonl
│   └── summary.json
│
├── CLAUDE.md                        # 项目说明文档 (给 Claude Code agent)
├── PROGRESS.md                      # CP1-CP9 历史 + 当前 outstanding
├── README.md                        # 顶层入口 + quick start
├── [physics] CSA_GECU net_method.md # 完整数学方法 (§5.7 含 HU prior)
├── [workflow] CSA_GECU net_pipeline.md  # 本档
├── xyz_penalty_formulas.md          # adaptive attn + HU prior 公式 (§12)
└── [meta] Obsidian_writing_rules.md # markdown 写作规则
```

------------------------------------------------------------------------

## 1. 高层 pipeline 图

```
                   ┌────────────────────────────────────────────┐
                   │  XCAT phantom (.raw uint8 label volume)   │
                   │  + element composition table + density LUT │
                   └────────────────┬───────────────────────────┘
                                    │
            ┌───────────────────────┴────────────────────────────┐
            │                                                    │
            ▼                                                    ▼
   ┌──────────────────────┐                          ┌──────────────────────┐
   │ material_decomp_gt.py│                          │ GE_liver.jl (extern) │
   │  per-label LUT       │                          │ DECT forward sim     │
   │  → (W, Ca, I) maps   │                          │ → CT_80, CT_140      │
   │  area-downsample     │                          │  Float32 raw volumes │
   │  1600→512            │                          │                      │
   └──────────┬───────────┘                          └──────────┬───────────┘
              │                                                 │
              │                                                 │
              ▼                                                 ▼
   ┌────────────────────────────────────────────────────────────────┐
   │  phantoms_local/<phantom>/                                     │
   │     ├── water_512x512x800.raw     [3 channel GT]               │
   │     ├── calcium_512x512x800.raw                                │
   │     ├── iodine_512x512x800.raw                                 │
   │     ├── ct80kvp_512x512x800.raw    [2 channel DECT input]      │
   │     └── ct140kvp_512x512x800.raw                               │
   └──────────────────────────┬─────────────────────────────────────┘
                              │
                              ▼
   ┌────────────────────────────────────────────────────────────────┐
   │ run_mccv.py                                                    │
   │  ── 6-round Monte-Carlo CV split (5 test / 5 val / 45 train)   │
   │  ── parallel dispatch to GPU slots                             │
   │  ── each slot → train.py + evaluate.py                         │
   └─────────────────┬──────────────────────────────┬───────────────┘
                     │                              │
                     ▼                              ▼
           ┌─────────────────┐            ┌─────────────────┐
           │ train.py        │            │ evaluate.py     │
           │  build dataset  │            │  load ckpt      │
           │  build model    │            │  sliding window │
           │  train loop     │            │  per-vol metrics│
           │  best ckpt save │            │  aggregate.json │
           └─────────────────┘            └─────────────────┘
                                                   │
                                                   ▼
                                  ┌──────────────────────────────────┐
                                  │ Aggregate across 6 rounds        │
                                  │  → per-material PSNR/SSIM/...   │
                                  │  → MCCV final result             │
                                  └──────────────────────────────────┘
```

------------------------------------------------------------------------

## 2. Stage table（顶层）

| Stage | Script / function | 输入 | 输出 |
|---|---|---|---|
| 1. GT 生成 | `scripts/material_decomp_gt.py:main` | XCAT `.raw` uint8 + LUT | `water/calcium/iodine_*.raw` Float32 |
| 2. DECT 仿真 | `GE_liver.jl`（external，本 repo 不含）| XCAT material maps | `ct80kvp/ct140kvp_*.raw` Float32 |
| 3. Data loader | `src/datasets.py:build_datasets_from_config` | config dict | `(train_ds, val_ds)` `Dataset` 对象 |
| 4. Patch 采样 | `src/datasets.py:MECT3DRandomPatchDataset.__getitem__` | volume tuple | `(inp_t, tgt_t)` $(2,11,128,128)$ + $(3,11,128,128)$ |
| 5. Model build | `scripts/train.py:build_model` → `src/models.py:GECCUNet2D.__init__` | config | `nn.Module` (~16M params) |
| 6. Training loop | `scripts/train.py:run_epoch` | model + loaders + loss | per-epoch metrics JSONL |
| 7. Loss compute | `src/losses.py:HybridLoss3D.forward` | $(\hat Y, Y)$ | $(L, \text{metrics dict})$ |
| 8. Sliding window inference | `src/datasets.py:sliding_window_inference` | model + full $(800,512,512)$ volume | $(3,800,512,512)$ Float32 prediction |
| 9. Per-volume metrics | `src/metrics.py:evaluate_all` | $(\hat Y, Y)$ full volume | dict of RMSE/PSNR/SSIM/FSIM/Dice/LPIPS-eval/line-profile |
| 10. MCCV orchestration | `scripts/run_mccv.py:main` | base config + phantom list | 6 round × {train summary, eval aggregate} |
| 11. Baseline | `scripts/baseline_lsq.py`, `scripts/baseline_xue2017.py` | 同 evaluate.py 的输入 | 同 metrics 输出，便于对比 |

------------------------------------------------------------------------

## 3. Stage 1：GT material map 生成

### 3.1 输入

XCAT phantom 包含 organ-level label volume（uint8， $1600 \times 1400 \times 934$ ish）+ 每 label 的 element composition + tissue density 表（transcribed from `GE_liver.jl` lines 82-149）。

### 3.2 Pipeline

```python
load_full_phantom(path, nx=1600, ny=1400, nz_raw=934, target_z=800)
    │  z-center-crop 934→800; y-pad 1400→1600
    ▼
build_full_volume(P_u8, lut, target_xy=512)
    │  per-z apply LUT → (W, Ca, I) hi-res (800, 1600, 1600)
    │  area-weighted downsample 1600→512 (skimage.resize, antialias=True)
    ▼
out_w, out_Ca, out_I  ∈  ℝ^(800, 512, 512)   Float32, g/cm³
```

### 3.3 关键 spot

| 步 | file:line |
|---|---|
| 入口 | `scripts/material_decomp_gt.py:553-628`（main + process_phantom）|
| Phantom 载入 | `scripts/material_decomp_gt.py:266-272`（load_full_phantom）|
| Material LUT 构建 | `scripts/material_decomp_gt.py:217-228`（build_material_lut）|
| 三通道 build | `scripts/material_decomp_gt.py:295-317`（build_full_volume）|
| 区域加权 downsample | `scripts/material_decomp_gt.py:278-293`（downsample_to）|

### 3.4 输出

Per-phantom 目录下 `water_512x512x800.raw`, `calcium_512x512x800.raw`, `iodine_512x512x800.raw`，Float32 column-major（z-fastest）。

------------------------------------------------------------------------

## 4. Stage 2：DECT 仿真（外部）

**不在本 repo。** 由 `GE_liver.jl` (Julia) 接管：
- 读 XCAT material maps
- 用 GE Revolution CT geometry 做 forward projection（Beer–Lambert，量子噪声 + scatter model）
- 80 kVp / 140 kVp 两组能谱各做一次
- FBP reconstruction，输出 Float32 raw volume `(800, 512, 512)`

**关键 invariant：** Julia 端做 2 次 y-flip（load 一次、save 前一次，net zero），所以 GT 路径**必须不做 y-flip**才能 voxel-by-voxel 对齐（见 `material_decomp_gt.py:245-248` 注释）。

输出文件名约定（per phantom）：`ct80kvp_512x512x800.raw`, `ct140kvp_512x512x800.raw`。

------------------------------------------------------------------------

## 5. Stage 3-7：Training pipeline（`scripts/train.py`）

### 5.1 Stage table

| 步 | file:line | 输入 | 输出 |
|---|---|---|---|
| Config 解析 | `scripts/train.py:277-294` | argparse `--config` | resolved cfg dict |
| DDP / device 决议 | `scripts/train.py:287-309` | env `RANK`/`WORLD_SIZE` | `device`, `use_ddp` flag |
| Result dir 创建 | `scripts/train.py:316-331` | results-root + exp_name | `result_dir/` + `logs/`, `checkpoints/` |
| Data loader build | `scripts/train.py:337-365` | `cfg["data"]` | `DataLoader(train)`, `DataLoader(val)` |
| Model build | `scripts/train.py:371-379` | `cfg["model"]` | `GECCUNet2D` on device |
| Loss build | `scripts/train.py:382` | `cfg["loss"]` | `HybridLoss3D` |
| Optimizer / sched / scaler | `scripts/train.py:389-397` | model params, lr | Adam + ExponentialLR + (Optional) GradScaler |
| Training loop | `scripts/train.py:420-521` | model + loaders + loss | per-epoch JSONL log + best/last ckpt |
| Summary write | `scripts/train.py:524-555` | best_val + cfg | `summary.json` |

### 5.2 数据 loader 内部（`src/datasets.py`）

`build_datasets_from_config(cfg["data"])` 入口在 `src/datasets.py:418`，按 mode 分发：

| Mode | 走哪个 Dataset class | file:line |
|---|---|---|
| `real.enabled = True` | `MECT3DRandomPatchDataset` | `src/datasets.py:254-372` |
| `synthetic.enabled = True` | `MECT3DDataset` + `create_synthetic_volumes` | `src/datasets.py:58-127`, `136-171` |
| `input_glob` / `target_glob` | `MECT3DDataset` + `load_volumes_from_globs` | `src/datasets.py:58-127`, `174-196` |

#### MECT3DRandomPatchDataset.__getitem__（hot path）

```
__getitem__(idx)        src/datasets.py:340-372
    │
    ├─ vol_in[2,800,512,512], vol_gt[3,800,512,512]  (cached np.memmap)
    │
    ├─ Random patch start (z, y, x)                    L:343-348
    │     z ∈ [0, 800 - 11], y ∈ [0, 512-128], ...
    │
    ├─ inp = np.stack([vol_in[:, z:z+11, y:y+128, x:x+128]])
    │   tgt = np.stack([vol_gt[:, z:z+11, y:y+128, x:x+128]])      L:350-355
    │
    ├─ if pure_density: vol_gt → mass concentration  (or vol fraction)
    │
    ├─ to torch + augment (3-axis random flip, p=0.5 each)         L:365-371
    │
    └─ return (inp_t, tgt_t)
```

#### 数据采样规模

- Per phantom: `patches_per_volume = 200` train, `64` val
- 45 train phantom × 200 = 9000 patch / epoch
- Patch shape: $(2, 11, 128, 128) + (3, 11, 128, 128)$ ，~3.3 MB（fp32）

### 5.3 模型 forward（`src/models.py`）

```
GECCUNet2D.forward(x)        src/models.py:602-617
    │
    ├─ for i in 0..4:                  # 5 encoder stages
    │     x = encoders[i](x)            # multi-scale + LNFA
    │     if i < 4:
    │         skips.append(x)
    │         x = pools[i](x)
    │
    ├─ for i in 0..3:                  # 4 decoder stages
    │     skip = skips[-(i+1)]
    │     x = decoders[i](x, skip)
    │
    ├─ x4 = _fold_d(x)                 # 5D → 4D for Conv2d
    ├─ x4 = final_conv(x4)             # 1×1 → 3 channels
    └─ return Softplus(x4) → 5D
```

#### EncoderBlock 内部

```
EncoderBlock2D.forward(x)    src/models.py:418-431
    │
    ├─ p1 = LNFA(ConvBlock_k3(x))     # path 1 (k=3)
    ├─ p2 = LNFA(ConvBlock_k5(x))     # path 2 (k=5)
    ├─ p3 = LNFA(ConvBlock_k7(x))     # path 3 (k=7)
    │     (LNFA 仅 stage ≥ lnfa_min_stage=2 开)
    │
    └─ Conv1x1([p1; p2; p3]) → BN → LeakyReLU
```

#### LNFA 内部

```
LNFABlock2D.forward(x)                          src/models.py:495-545
    │
    ├─ Local:    Conv2d_k3(fold(x)) → BN → LeakyReLU → unfold     L:530-532
    │
    ├─ Non-local: NonLocalFeatureExtractor(x, hu=hu, lam=lam_l)   L:535
    │       │
    │       ├─ Replicate-pad input on z + xy                       L:380-383
    │       ├─ Gather N_total shifted views over offsets_tensor    L:385-396
    │       │       (offsets pre-selected by isotropic top-N, fixed)
    │       │
    │       ├─ AdaptiveAttentionHead(x, hu, lam, w_c) → A          L:244-270
    │       │       │
    │       │       ├─ predictor(x) = W2 * LeakyReLU(W1 * x)       L:258
    │       │       │
    │       │       ├─ [if HU prior enabled]                       L:259-269
    │       │       │     g  = sigmoid((HU - h0) / tau)
    │       │       │     bias = lam * g * w_c.view(1,-1,1,1,1)
    │       │       │     logits += bias
    │       │       │
    │       │       └─ A = softmax(logits, dim=N_total)
    │       │
    │       ├─ ECC(neighbors, distances, attention=A)              L:177-202
    │       │     ├─ g_i = MLP_edge(d_i)        (per-edge gate)
    │       │     ├─ gated = g_i ⊙ neighbor_features
    │       │     └─ aggregated = (gated * A).sum(dim=N)           L:200
    │       │
    │       └─ Conv1x1 → BN3d → LeakyReLU → return (B, C_out, D, H, W)
    │
    ├─ Fuse: Conv1x1([Local; NonLocal]) → BN → LeakyReLU
    └─ + residual (or shortcut Conv1x1 if C_in ≠ C_out)
```

**HU prior 数据流**：
- 输入 80 kVp HU 通道由 `GECCUNet2D.forward` 透传给每个 LNFA stage（`hu_zbias_energy_channel: 0`，默认 0 通道）。
- 每 stage 的 `lam = lam_l` 是该 stage 独立的 `nn.Parameter`（注册时机：仅当 `hu_zbias_prior: true`）。
- `w_c` 是 stage 内固定 buffer，无梯度。
- **Disabled 时**：HU prior 分支整体被 `if (self.zbias_enabled and hu is not None ...)` short-circuit 跳过 → 数值 bit-exact 等价 §5.2 纯 adaptive。

### 5.4 训练 loop（`scripts/train.py:run_epoch`）

```
run_epoch(model, loader, loss_fn, optim, scaler, device, train, use_amp, amp_dtype):
                                                          scripts/train.py:170-270
    │
    ├─ model.train() or model.eval()
    ├─ ctx = enable_grad() if train else no_grad()
    │
    ├─ for (inputs, targets) in loader:
    │     inputs, targets = .to(device, non_blocking=True)
    │     optimizer.zero_grad(set_to_none=True)        # if train
    │
    │     with autocast(cuda, bf16 if amp):
    │         outputs = model(inputs)                  # HU prior 在此层透传
    │         loss, metrics = loss_fn(outputs, targets)
    │
    │     [if HU prior enabled, AMP-外 + DDP-safe]    L:233-238
    │         core = model.module if DDP else model
    │         reg = core.zbias_reg_loss()              # mu * sum lambda^2
    │         optimized = loss + reg
    │         metrics["zbias_reg"] = float(reg.detach())
    │     else:
    │         optimized = loss
    │
    │     if train:
    │         if scaler: scaler.scale(optimized).backward(); scaler.step; scaler.update
    │         else:      optimized.backward(); optimizer.step()
    │
    │     accumulate totals (per-material breakdown + zbias_reg)
    │     mid-epoch progress every N batch
    │
    └─ return _reduce_metrics(totals, n)               # DDP all-reduce
```

**关键点**：
- `zbias_reg` 永远是 metric 之一（disabled 时为 0），便于训练 log JSONL 字段稳定。
- L2 reg **不进 autocast**：避免 bf16 下 lambda 平方溢出，且 DDP 各 rank 算出来一致（每 rank 都有完整 lambda 张量副本）。

### 5.5 一个 epoch 的代价

| 项 | 量级 |
|---|---|
| Patch / epoch | 9000（45 train phantom × 200）|
| Iter time | ~0.5–1.5 s / patch（bs=1 + amp bf16 + RTX 4090 50% mem cap）|
| Epoch wall time | ~1.5–2.5 h |
| Full 100 epoch run | ~150–250 h GPU time per round（pre-early-stop）|

------------------------------------------------------------------------

## 6. Stage 8-10：MCCV orchestration（`scripts/run_mccv.py`）

### 6.1 流程

```
main()                       scripts/run_mccv.py:361-513
    │
    ├─ Parse config + CLI (--num-rounds, --gpus, --slots-per-gpu, --train-args ...)
    ├─ Discover phantoms from data_root
    ├─ sample_mccv_rounds()   生成 num_rounds 个 split        L:55-115
    │     ├─ rejection-sampling 保证每 phantom 在 test set 出现 ≥ 1 次
    │     └─ 输出 List[{train_phantoms, val_phantoms, test_phantoms}]
    ├─ build per-round config (注入 train/val/test split)     L:134-147
    │
    ├─ if --parallel:
    │       _run_parallel(...)                                 L:551-595
    │           ├─ slot_pool = [(gpu, slot_idx), ...]
    │           ├─ parallel_dispatch(tasks, slot_pool)         L:185-244
    │           │     ├─ launch_round_async(cfg, slot) → subprocess
    │           │     ├─ poll completion; on_complete → run eval
    │           │     └─ free slot, dispatch next pending
    │           └─ aggregate after all rounds done
    │
    ├─ else:
    │       _run_ddp_serial(...)                               L:597-645
    │           └─ torchrun --nproc_per_node=<gpus> train.py（串行 1 round 用全部 GPU）
    │
    └─ aggregate_all_rounds() → summary JSON                   L:337-356
```

### 6.2 输出目录结构

```
results/<exp_name>_mccv/
├── mccv_config.json              # 顶层 MCCV config dump
├── all_rounds.jsonl              # 每 round 一行：split + best_val + eval metrics
├── round01/                      # 单 round 与 train.py 的 result_dir 同构
│   ├── config_used.yaml
│   ├── checkpoints/best_model.pth
│   ├── logs/train_log.jsonl
│   ├── eval/
│   │   ├── per_phantom.json      # 每 test phantom 一个 metric dict
│   │   ├── aggregate.json        # 该 round 的 test-set 均值/方差
│   │   └── slice_previews/, line_profiles/
│   └── summary.json
├── round02/  ...
└── mccv_summary.json             # 全 round 的二阶聚合
```

### 6.3 每 round 的 trigger 顺序

```
run_mccv → launch_round_async → subprocess.Popen([
    "python", "scripts/train.py",
    "--config", per_round_cfg_path,
    "--results-root", mccv_root,
    "--exp-name-override", f"round{idx:02d}"
])
    ↓ (train.py 训完，best_model.pth 落盘)
_on_round_complete callback：
    subprocess([
        "python", "scripts/evaluate.py",
        "--exp-dir", mccv_root/f"round{idx:02d}",
        "--eval-split", "test"
    ])
```

------------------------------------------------------------------------

## 7. Stage 8-9：Evaluation（`scripts/evaluate.py`）

### 7.1 顶层 flow

```
main()                       scripts/evaluate.py:483-648
    │
    ├─ Load config + checkpoint
    ├─ build_model(cfg).to(device); model.eval()        L:41-63
    ├─ load_eval_volumes(cfg["data"], which="test")     L:64-119
    │     └─ 对每 phantom 调 load_real_volume() → (vol_in, vol_gt, vol_inp_raw)
    │
    ├─ for phantom in eval_phantoms:
    │     pred = sliding_window_inference(model, vol_in, ...)     ← §7.2
    │     metrics = evaluate_all(pred, vol_gt, ...)               ← §9
    │     add_HU_metrics, add_volume_fraction_metrics
    │     save_raw_predictions, save_slice_previews
    │     append to per_volume list
    │
    ├─ aggregate(per_volume) → aggregate dict          L:121-160
    │
    └─ dump per_volume.json + aggregate.json + line profiles
```

### 7.2 Sliding window inference（`src/datasets.py:552`）

```
sliding_window_inference(model, volume, patch_size=(32,64,64),
                         stride=None, device="cpu",
                         gaussian_weight=True) → np.ndarray
                                                  src/datasets.py:552-621
    │
    ├─ default stride = patch_size // 2  (50% overlap)
    ├─ pad volume so it's divisible by patch
    ├─ pre-allocate out_sum, count                                L:584-587
    │
    ├─ z_starts = _patch_starts(D, pD, sD)     # bounded list
    ├─ for z, y, x in nested loops over starts:                   L:602-609
    │     patch = volume[:, z:z+pD, y:y+pH, x:x+pW]
    │     pred  = model(torch.from_numpy(patch).unsqueeze(0))
    │     out_sum[:, z:z+pD, ...] += pred * w_gauss              # gauss-weighted blend
    │     count [:, z:z+pD, ...] += w_gauss
    │
    ├─ count = max(count, 1e-8)        # avoid 0-div
    └─ return out_sum / count          (then unpad to original D, H, W)
```

#### Gaussian patch weight

```
_gaussian_patch_weight(patch_size, sigma_factor)    src/datasets.py:506-533
    │  3D separable gaussian, peak at patch center, σ = (pD/8, pH/8, pW/8)
    └─ 抑制 patch 边缘 artifact（边缘 receptive field 不完整）
```

### 7.3 Metrics 计算（`src/metrics.py:evaluate_all`）

```
evaluate_all(pred, gt, *, voxel_pitch, line_cfgs, n_jobs):
                              src/metrics.py:577-683
    │
    ├─ Aggregate: RMSE, MAE, PSNR, SSIM (3D), FSIM, Dice, LPIPS-eval, TV, Edge-L1
    ├─ Per-material: 上述每个指标分别在 W/Ca/I 计算
    ├─ Line profile: 在 cfg 指定位置取 1D profile（rod / vessel / soft-tissue boundary）
    │
    └─ return dict {metric_name: value, "per_material": {name: {...}}, "line_profiles": [...]}
```

Per-material 指标和 line profile 的具体 file:line：

| 指标 | file:line |
|---|---|
| RMSE | `src/metrics.py:81-94` |
| MAE | `src/metrics.py:96-108` |
| PSNR | `src/metrics.py:110-135`（peak from per-material vmax）|
| SSIM 3D | `src/metrics.py:137-165` |
| FSIM 3D（slice-averaged）| `src/metrics.py:344-429` |
| Dice | `src/metrics.py:300-342` |
| LPIPS-eval（AlexNet, vmax-normalized）| `src/metrics.py:167-219` |
| Edge L1 (3D gradient) | `src/metrics.py:221-268` |
| TV 3D | `src/metrics.py:270-298` |
| HU synthesize | `src/metrics.py:431-477`（virtual mono HU at 80 keV）|
| Line profile extract | `src/metrics.py:479-532` |

------------------------------------------------------------------------

## 8. Stage 11：Baselines

### 8.1 LSQ direct-inversion（`scripts/baseline_lsq.py`）

```
main()                       scripts/baseline_lsq.py:514-715
    │
    ├─ Set BLAS thread (threadpoolctl)                            L:413-424
    ├─ Discover phantoms / parse fold-dirs
    │
    ├─ for phantom in test_set:
    │     _process_one_phantom(phantom, args, out_dir)            L:202-260
    │         ├─ Load μ_80, μ_140 (HU → mu via build_mu_matrix)
    │         ├─ Build M (2×3 mass-atten matrix at E1, E2)
    │         ├─ For each voxel:  ρ̂ = NNLS(M, μ)  (non-negative LS)
    │         ├─ pred = (ρ̂_W, ρ̂_Ca, ρ̂_I)
    │         └─ evaluate_all(pred, gt) → metrics
    │
    ├─ aggregate per-fold → cross-fold mean/std                   L:638-657
    └─ dump per_volume.json + metrics.json + aggregate.json
```

### 8.2 Xue 2017 PWSQS（`scripts/baseline_xue2017.py`）

PWSQS = Pixel-Wise Statistical Decomposition with surrogate weights（Xue et al. IEEE TMI 2017）。

```
xue_decompose(mu_low, mu_high, ...)    scripts/baseline_xue2017.py:637-731
    │
    ├─ Init: HU-heuristic triplet assignment （init_triplet_hu_based）  L:430-468
    ├─ for it in 1..num_iter (default 30):
    │     ├─ pwsqs_step(...)                              L:551-634
    │     │     ├─ Update weights (hyperbola surrogate)
    │     │     ├─ Solve per-pixel batched linear system
    │     │     └─ Project to non-negative cone
    │     ├─ Compute relative change
    │     └─ if rel < rel_tol: break (early stop)
    │
    └─ return ρ̂ (3-channel)
```

------------------------------------------------------------------------

## 8.5 Stage 11.5：Adaptive attention 导出 + HU prior 验证

新增工具，配合 CP7 (adaptive attention) 与 CP9 (HU prior)：

### 8.5.1 `scripts/export_attention.py` — Attention map + z-bias score 导出

```
export_attention.py --exp-dir results/<exp>/round<N> --phantom <id> [--center-z 400]
    │
    ├─ load config_used.yaml + best_model.pth
    ├─ build_model_from_config(cfg) on get_device()
    ├─ load 1 phantom (load_real_volume) → (M, D, H, W) numpy
    ├─ 取一个 patch 中心 (center-z/y/x 或 phantom 中心) → (1, M, pd, ph, pw)
    │
    ├─ model.eval() → forward() with no_grad
    │     each NonLocalFeatureExtractor caches `last_attention` in eval mode
    │
    ├─ find_adaptive_lnfa(model) → list[(name, module)] (筛选 attention_head 非 None)
    │
    └─ for each adaptive LNFA stage:
          ├─ attn = mod.last_attention.squeeze(0).cpu().numpy()         # (N, d, h, w)
          ├─ z_bias = compute_zbias_score(attn, offsets, voxel_pitch)   # (d, h, w)
          ├─ save .npy (z_bias volume, 可选 full attention)
          ├─ upsample z_bias to patch resolution
          ├─ render_zbias_overlay(anatomy_axial, z_bias[mid_z], PNG)
          ├─ render_zbias_overlay(anatomy_coronal, z_bias[:, mid_y, :], PNG)
          └─ collect for summary_panel
```

输出（`<exp_dir>/attention_export/<phantom>_*`）：

- `zbias_<stage>.npy` — (D, H, W) z-bias score volume
- `attn_<stage>.npy` — (N, D, H, W) 完整 attention（`--save-attention` 时）
- `zbias_<stage>_axial.png`、`zbias_<stage>_coronal.png` — anatomy underlay + z-bias overlay
- `summary.png` — 多 stage 拼图（paper Figure F 源）

### 8.5.2 `scripts/verify_hu_zbias.py` — HU prior 验证 harness

```
verify_hu_zbias.py --base-config configs/5.3_sweep02_t2t3.yaml
    │
    ├─ Test 1: compile / import
    │     - py_compile src/models.py + scripts/train.py
    │     - import GECCUNet2D + AdaptiveAttentionHead + ZBiasConfig
    │
    ├─ Test 2: OFF-mode bit-exact parity
    │     - build model with hu_zbias_prior=false
    │     - state_dict key 集合 vs CP7 reference 完全一致 (无新增 / 缺失)
    │     - 同输入 forward 后输出 tensor 数值 bit-exact 一致
    │
    ├─ Test 3: ON-mode gradient flow
    │     - build model with hu_zbias_prior=true
    │     - forward + backward 一次
    │     - 每 stage 的 lambda^(l) 都有 finite + 非零梯度
    │     - 与 torch.utils.checkpoint 边界兼容（lambda 不跨 checkpoint）
    │
    └─ Test 4: invalid config fail-fast
          - 故意写错（如 hu_zbias_tau=-1）→ ZBiasConfig.validate() 立刻抛错
          - 故意 hu_zbias_prior=true + adaptive_attention=false → 立刻抛错
```

辅助：`scripts/_capture_ref.py` — snapshot 一份 reference state_dict / 输出 tensor 供 Test 2 对比。

`configs/smoke_zbias.yaml` — 3-epoch ON-mode smoke train，验证：loss 单调下降、无 NaN、`zbias_reg` 字段正常 log。

------------------------------------------------------------------------

## 9. 工具脚本

| Script | 作用 | 主要 file:line |
|---|---|---|
| `scripts/quick_preview.py` | 单 phantom + 单 z slice 渲染，验证 sliding-window patching | `:34-119` |
| `scripts/viz_lineprofile_locations.py` | GT slice 上画 line profile 位置 overlay | `:71-159` |
| `scripts/viz_lineprofile_recolor.py` | 重绘 line profile PNG（统一配色 / line width）| `:64-99` |
| `scripts/smoke_test.py` | CPU/CUDA 上跑 1 forward + 1 backward，验证模型 + loss 不爆 | `:1-330` |
| `scripts/warm_cache.py` | 预热 SMB volume mount（first-touch 慢，warm 后稳定）| `:66-158` |
| `scripts/material_decomp_gt_v2.py` | v2 GT 生成（6-basis 扩展，更细组织 decomposition）| `:442-528` |
| `scripts/export_attention.py` | Per-stage attention 导出 + z-bias score PNG (CP7, §8.5.1) | `:1-280` |
| `scripts/verify_hu_zbias.py` | HU prior 验证 harness (CP9, §8.5.2) | `:1-200` |
| `scripts/_capture_ref.py` | verify_hu_zbias 辅助 (reference snapshot) | `:1-73` |

------------------------------------------------------------------------

## 10. Utilities（`src/utils.py`）

| Function | 作用 | file:line |
|---|---|---|
| `load_config` | YAML → dict | `:20-26` |
| `save_config` | dict → YAML | `:28-37` |
| `set_seed` | torch + numpy + python random | `:39-49` |
| `get_device` | auto pick cuda/mps/cpu | `:51-67` |
| `make_result_dir` | results/<exp>/{logs, checkpoints}/ | `:69-81` |
| `save_checkpoint` | model+optim+sched state | `:83-97` |
| `load_checkpoint` | restore state for resume | `:99-112` |
| `append_jsonl` | 每 epoch 一行的训练日志 | `:114-120` |
| `dump_json` | atomic write JSON | `:122-127` |
| `count_parameters` | total / trainable params | `:129-132` |

------------------------------------------------------------------------

## 11. 关键约定 / invariant

1. **Channel order：** $(W, Ca, I) \equiv (0, 1, 2)$ ，在 `src/losses.py:48` 与 `src/metrics.py:45` 各声明一份（已知 SSoT 重复，待 §B1 重构）。
2. **Voxel pitch：** $(p_z, p_y, p_x) = (0.2, 0.625, 0.625)$ mm 在所有 config / 评估代码中假定一致。
3. **No y-flip：** GT 生成时**禁止** y-flip（GE_liver.jl 自带 2 次 y-flip 互相抵消），否则与 CT 输入失配（见 `material_decomp_gt.py:245-248`）。
4. **Patch 训练 / 全 volume 评估：** 训练只见 11×128×128 patch，评估用 sliding-window inference 还原 $800 \times 512 \times 512$ 全体。
5. **Softplus 输出非负：** 物理上 $\rho \geq 0$ ；Softplus 比 ReLU 多保留小负 $z$ 的 gradient，对 iodine 弱信号 channel 关键。
6. **AMP：** RTX 4090 默认 bf16（fp32 dynamic range + 同 Tensor Core 吞吐），无需 GradScaler。
7. **No DDP for single-round eval：** evaluate.py 单卡跑 sliding window；MCCV 并行靠 `run_mccv.py` 在多卡间分配 round。

------------------------------------------------------------------------

## 相关笔记

- `[physics] geccunet_method` —— 网络架构、loss、cross-slice 距离权重的完整数学推导
- [xyz_penalty_formulas](xyz_penalty_formulas.md) —— xyz penalty 距离公式与数值代入
- [PROGRESS](PROGRESS.md) —— 实验日志与历史 sweep
- [README](README.md) —— 项目顶层入口

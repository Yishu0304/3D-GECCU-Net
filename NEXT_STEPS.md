---
title: "Next steps — CSA-GECU-Net journal roadmap"
tags:
  - planning
  - cross-slice-aware
  - gecc-unet
  - journal
date_created: 2026-05-21
---

# Next steps — Journal-arm roadmap

11 项前瞻任务，按主题分 5 类。PROGRESS.md 的 `Outstanding (deferred to journal)` 是已在准备的近期项 (LSQ 全集合、Xue 2017、region breakdown、MCCV、Figure F)；本档是更前瞻的 journal extension roadmap。

------------------------------------------------------------------------

## A. 训练与单位改进

- [ ] **A1. 水通道 denoising** —— 当前 epoch 4 pilot per-material 水 L1=0.032, LPIPS=0.097（远高于 Ca/I），iodine 给 5× perc weight 而水没有特殊处理。考虑：input-side denoising (BM3D-style pre-filter)、loss-side 加水专属高频 penalty、或在 architecture 加 water-specific decoder branch。
- [ ] **A2. 单位改成 volume fraction** —— 训练时改回 vol-fraction（之前 5-epoch 试爆了 iodine 饱和），需重新设计 LPIPS vmax (~6e-5) + 提高 iodine weight 防止收敛失败。对齐 Shi 2024 paper 单位惯例，让 metric 跨论文可比。
- [ ] **A3. 11 round MCCV + HU 单位 RMSE** —— 当前 RMSE 是 mass density (g/cm³)。报告时同时输出 virtual mono-energetic HU RMSE（@70 keV 或 80/140 kVp effective），临床医生更熟悉 HU 单位。Pipeline 已有 `_to_virtual_mono_HU()`（来自 UNet baseline），需加进 metrics dict。
- [ ] **A4. 系统化 hyperparameter tuning** —— Adaptive attention + HU prior 后未做完整 hyperparam sweep。重点扫：`attention_hidden_dim` (16 / 32 / 64)、`num_total_neighbors` (20 / 30 / 50)、`hu_zbias_lambda_init` (0.1 / 1.0 / 10.0)、`hu_zbias_tau` (25 / 50 / 100 HU)。
- [ ] **A5. Simplified loss function**

------------------------------------------------------------------------

## B. Paper 复现与 baseline 扩展

- [ ] **B1. VGG / AlexNet 复现 Shi 2024 Tier 1** —— 原 paper 用 VGG19 / AlexNet 做 perceptual。我们最终用 LPIPS-Alex（Tier 1 winner）；为 journal 强证据，跑一组 VGG19 / AlexNet 直接 perceptual 复现，对齐 paper Table 2 数字。
- [ ] **B2. 多 baseline 横向对比** —— 当前 baseline 只有 LSQ 直接 inversion。journal 要更全的对比矩阵：
    - U-net (3D 版，最常用基线)
    - CNN-MMD (Shi 2024 前作)
    - **GECCU-Net 2014** (Shi 2024 直接 baseline；要从 paper 重现 2D 版)
    - BC MMD (boundary-controlled multi-material decomposition)
    - Hamid analysis 
- [ ] **B3. nnU-Net baseline** —— 当前 medical imaging benchmark 标杆。用同一 DECT 输入 + 3 channel material 输出做 nnU-Net 训练，作为 task-generic baseline。

------------------------------------------------------------------------

## C. 临床数据应用

- [ ] **C1. 模型应用到 real clinical DECT data** —— phantom-trained 模型在 real CT 上的 domain gap 验证。需要：
    - 找一批 lab 现有的 dual-energy clinical CT (80/140 kVp 或 80/Sn140)
    - 评估直接 inference 效果（应该退化大）
    - Domain adaptation 策略：fine-tune on small clinical labeled set / unsupervised adversarial / FFT-domain normalization
    - 比较 B2 baseline 在同一 clinical set 的表现
- [ ] **C2. CAC score (Coronary Artery Calcium) 临床下游评估** —— 用模型预测的 Ca map 算 Agatston-like CAC score。3 组对比：
    - **VNC vs. Real data**：从 DECT 算 virtual non-contrast (VNC) → CAC vs. 临床实际拍的真 TNC
    - **VNC vs. TNC**：同一 patient 同时有 DECT 和单独 true non-contrast，比较两条算法路径
    - **Per-material specialized models**：让 W / Ca / I 各自训独立的小模型（共享 encoder, 独立 decoder），看是否比 joint model 在 Ca channel 上更准（直接利好 CAC）

------------------------------------------------------------------------

## D. 输入域扩展（kVp → keV，PCCT）

- [ ] **D1. keV 输入实验** —— 当前 input 是 80/140 kVp polychromatic CT。尝试改用 mono-energetic VMI (virtual mono-energetic image)（如 50 keV / 70 keV / 120 keV）作 input。物理上 VMI 已经做了 spectral inversion，模型只需做 material decomposition，可能更容易学。
- [ ] **D2. PiMMD: kVp input → keV output 间接路径** —— 有 paper 用 kVp 输入但模型内部学到 keV 表示再输出 material map（PiMMD = Physics-informed Multi-Material Decomposition）。我们的 model 可加一个 intermediate keV-prediction head 作 multi-task supervision。
- [ ] **D3. Photon-counting CT (PCCT) 适配** —— 查清楚 PCCT 是不是直接输出 keV bins (而非 kVp polychromatic)。若是：
    - PCCT 自带 spectral 信息（5+ energy bins vs DECT 的 2），material decomposition 应更准
    - 我们模型把 input channel 数从 2 改 5+，验证 PCCT 表现是否优于 DECT
    - 这是 journal 强卖点（"Same architecture scales from DECT to PCCT"）

------------------------------------------------------------------------

## E. 材料分解扩展

- [ ] **E1. 6 material decomposition** —— 当前 3 material (W / Ca / I)。扩展到 6 material：
    - 候选材料：W、Ca、I、fat (脂肪)、HA (hydroxyapatite，骨更准的代表)、Gd / Ba (其它造影剂)
    - 物理约束：DECT 只 2 energy → 3 material 已经是 underdetermined 状态，6 material 需要更强 prior（network 或 sparsity-based）或更多能量 (PCCT)
    - 配合 D3 (PCCT)：5+ energy bins 自然支持 6 material decomposition
    - 用 GT generator v2 (`scripts/material_decomp_gt_v2.py`) 扩 GT pipeline

------------------------------------------------------------------------

## 优先级建议

| 优先级 | 任务 | 理由 |
|---|---|---|
| **P0 (近期)** | A3, A4, B1, B2 | journal 必备：完整 baseline + 系统 hyperparam + 单位对齐 |
| **P1 (中期)** | A1, A2, B3, C2 | paper 卖点强化：精度提升 + 临床下游评估 |
| **P2 (前瞻)** | C1, D1, D2, D3, E1 | 长线方向，跟下一篇 paper 或资金申请挂钩 |

------------------------------------------------------------------------

## Source

- 出处：lab journal "5.7 Next steps" 手写笔记
- 关联文档：[PROGRESS.md](PROGRESS.md) (RSNA outstanding) · [CLAUDE.md](CLAUDE.md) (project overview) · [`[physics] CSA_GECU net_method.md`](./[physics]%20CSA_GECU%20net_method.md) (数学方法)

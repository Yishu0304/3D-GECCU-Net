---
title: "Adaptive per-voxel attention formulas for 3D-GECCU-Net"
tags:
  - physics
  - cross-slice-aware
  - gecc-unet
  - adaptive-attention
date_created: 2026-05-11
date_updated: 2026-05-13
---
c x d fcxdf
# 3D-GECCU-Net 中 adaptive per-voxel attention 的全部公式（含单位）

*来源：`src/models.py` · Config：`configs/5.3_sweep02_t2t3.yaml`（`model.adaptive_attention: true`）*

------------------------------------------------------------------------

## 1. 物理 motivation

Voxel pitch 各向异性 $(p_z, p_y, p_x) = (0.2,\thinspace  0.625,\thinspace  0.625)\ \text{mm}$：z 方向 slice 间距比 in-plane 像素细约 $3\times$。在 3D non-local 聚合中，邻居 weight 的合理分配应取决于**局部解剖**：

- **血管**：z 方向细长结构（aorta 直径 ≈ 25 mm，沿 z 长度 ≈ 300 mm，长径比 ≈ 12 : 1）。物理上同 voxel 的相邻 z slice 几乎在同一血管腔内 → 应该多看 z 邻居。
- **肝脏 parenchyma**：各向同性纹理 → in-plane 与 cross-slice 邻居等价 → weight 应均匀。
- **骨皮质**：z 方向连续骨干结构 → 类似血管，但密度梯度方向不同。

任何全图固定的标量 weight scheme 都无法同时满足以上三类 anatomy。让 weight **逐 voxel** 由 local feature 端到端学得才能自适应。

**Design choice.** 候选池保持固定（用 isotropic raw distance 选 top-$N_{\text{total}}$ = 30，覆盖 z 与 xy 各方向冗余），但 ECC 聚合从均匀 mean 改成 **per-voxel softmax 加权 sum**。该 attention 由一个 spatial-local（1×1×1 conv）predictor 端到端学得。

**Assumption 1.** Voxel pitch 在整张体内均匀，无 gantry tilt、无 reformat。
**Assumption 2.** 候选池的 hard top-N 选择不可微 — 但 selection criterion（$d_{\text{raw}}$）不依赖任何可学习参数，故无梯度需求。
**Assumption 3.** Attention head 的 receptive field 是 1 voxel（1×1×1 conv），完全 local prediction，不增加额外感受野。
**Assumption 4.** 多个 LNFA stage 各自独立学一个 attention head（feature scale 不同，weight 不共享）。

------------------------------------------------------------------------

## 2. 符号与单位

- Voxel index 偏移 $(dz, dy, dx)$ — 单位：**voxel**（无量纲整数）
- Voxel pitch $(p_z, p_y, p_x)$ — 单位：**mm / voxel**；config 值 $(0.2,\thinspace  0.625,\thinspace  0.625)$
- 搜索窗 $K_{xy} = 9$，$K_z = 11$（单位：voxel）
- 候选池大小 $N_{\text{total}} = 30$
- Attention head 隐层维度 $h = 32$
- 中心 voxel $c = (z_c, y_c, x_c)$；近邻 $q_i = c + (dz_i, dy_i, dx_i)$
- 当前 stage 输入特征 $X \in \mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$
- Per-voxel attention 输出 $A \in \mathbb{R}^{B \times N_{\text{total}} \times D \times H \times W}$

------------------------------------------------------------------------

## 3. Voxel index → 物理距离（单位换算）

$$
dz_p = dz \cdot p_z, \qquad
dy_p = dy \cdot p_y, \qquad
dx_p = dx \cdot p_x
\quad [\text{mm}]
$$

> 来源：models.py:253-255

------------------------------------------------------------------------

## 4. 候选池构造（top-$N_{\text{total}}$ isotropic）

候选集 $\Omega$（剔除同 slice 的 in-plane $3\times 3$）：

$$
\Omega \thickspace =\thickspace  \bigl\lbrace(dz, dy, dx) \in [-K_z/2,\thinspace  K_z/2] \times [-K_{xy}/2,\thinspace  K_{xy}/2]^{2}
\thickspace :\thickspace  \neg\thinspace (dz = 0 \wedge |dy| \leq 1 \wedge |dx| \leq 1)\bigr\rbrace
$$

候选邻居选择 — 按 **isotropic raw 距离** 排序取 top-$N_{\text{total}}$：

$$
d_{\text{raw}}(dz, dy, dx) \thickspace =\thickspace  \sqrt{\thinspace dz_p^{\thinspace 2} + dy_p^{\thinspace 2} + dx_p^{\thinspace 2}\thinspace }
\quad [\text{mm}]
$$

$$
\boxed{\thickspace 
\mathcal{N}_{\text{total}} \thickspace =\thickspace  \mathop{\text{top-}}\limits N_{\text{total}}\bigl\lbrace\thinspace d_{\text{raw}}(dz, dy, dx)\thinspace \bigr\rbrace_{(dz, dy, dx) \in \Omega}
\thickspace }
$$

> 来源：models.py:243-275 — `if self.adaptive_attention: sel_alpha, sel_beta = 1.0, 1.0` 强制 isotropic。

**为何强制 isotropic 选 candidates**：若用任何各向异性偏好（例如偏好 z 或偏好 xy）选 candidates，候选池就已经被某一方向饱和；attention head 在血管处即使想看 z 邻居也无候选可选。Isotropic candidates 让 z / xy 各方向都进入池子，attention 才有自由度。

**N_total 大小选择**：$N_{\text{total}} = 30$，比传统 hard top-20 多 10 个 candidates 作 redundancy。中间张量 $(B, D \cdot H \cdot W, N_{\text{total}}, C)$ 显存涨 $30 / 20 = 1.5\times$。

------------------------------------------------------------------------

## 5. AdaptiveAttentionHead — per-voxel softmax predictor

#### 公式

记 $W^{(1)} \in \mathbb{R}^{h \times C_{\text{in}}}$、$W^{(2)} \in \mathbb{R}^{N_{\text{total}} \times h}$ 为两层 1×1×1 Conv3d 权重（含 bias 略），$\sigma_{0.1}(\cdot) = \mathrm{LeakyReLU}_{0.1}(\cdot)$，$*$ 为 1×1×1 spatial convolution（对每个 voxel 独立等价于全连接）：

$$
\boxed{\thickspace 
A \thickspace =\thickspace  \mathrm{softmax}_{N_{\text{total}}}\negthinspace \Bigl(\thinspace W^{(2)} \thickspace *\thickspace  \sigma_{0.1}\negthinspace \bigl(W^{(1)} \thickspace *\thickspace  X\bigr)\thinspace \Bigr)
\thickspace }
$$

#### 不变量

$$
\sum_{i=1}^{N_{\text{total}}} A_{b, i, d, h, w} \thickspace =\thickspace  1, \qquad
A_{b, i, d, h, w} \thickspace \geq\thickspace  0
\quad \forall (b, d, h, w)
$$

#### 参数量（每 stage）

$$
\#\theta_{\text{head}}^{(\ell)} \thickspace =\thickspace  \underbrace{(C_{\text{in}}^{(\ell)} \cdot h + h)}_{W^{(1)},\thinspace  b^{(1)}} \thickspace +\thickspace  \underbrace{(h \cdot N_{\text{total}} + N_{\text{total}})}_{W^{(2)},\thinspace  b^{(2)}}
$$

| Stage | $C_{\text{in}}$ | $\#\theta_{\text{head}}$ |
|---|---|---|
| Encoder L2 (lnfa_min_stage) | 128 | $128 \cdot 32 + 32 + 32 \cdot 30 + 30 = 5\thinspace 118$ |
| Encoder L3 | 256 | $9\thinspace 246$ |
| Encoder L4 | 512 | $17\thinspace 502$ |
| **总（3 stage × 3 path）** | — | $\sim 96$ K |

> 来源：models.py:123-156（`class AdaptiveAttentionHead`）。Predictor 为 `nn.Conv3d(C_in, h, k=1) → LeakyReLU → nn.Conv3d(h, N_total, k=1)`，softmax 沿 channel 轴归一化。

------------------------------------------------------------------------

## 6. EdgeConditionedConv — 距离门控 + attention 加权聚合

#### 距离归一化（喂给 edge_fc）

当前 config 用 `normalize_dist = True`：

$$
\tilde d_i \thickspace =\thickspace  \frac{d_{\text{raw}}(\text{offset}_i)}{\max_{\thinspace j}\thinspace  d_{\text{raw}}(\text{offset}_j)}
\quad i = 1, \ldots, N_{\text{total}}
$$

> 来源：models.py:280-284。归一化后单位由 mm 转为 dimensionless，保持 `edge_fc` 输入 scale 稳定。

#### 距离门控

$$
g_i \thickspace =\thickspace  \mathrm{MLP}_{\text{edge}}(\tilde d_i) \thickspace \in\thickspace  \mathbb{R}^{C_{\text{in}}}
$$

$$
\mathrm{MLP}_{\text{edge}} :\thickspace  \mathbb{R}^{1} \thickspace \xrightarrow{\thinspace 64\thinspace }\thickspace  \mathbb{R}^{64} \thickspace \xrightarrow{\thinspace \text{ReLU}\thinspace }\thickspace  \mathbb{R}^{64} \thickspace \xrightarrow{\thinspace \text{ReLU}\thinspace }\thickspace  \mathbb{R}^{C_{\text{in}}}
$$

#### Attention 加权聚合（**核心改动**）

$$
\boxed{\thickspace 
h_c \thickspace =\thickspace  \sum_{i=1}^{N_{\text{total}}} A_{c, i}\thinspace \bigl(g_i \thickspace \odot\thickspace  f_{q_i}\bigr)
\thickspace \in\thickspace  \mathbb{R}^{C_{\text{in}}}
\thickspace }
$$

#### 线性投影到输出 channel

$$
y_c \thickspace =\thickspace  W_{\text{proj}}\thinspace h_c \thickspace +\thickspace  b
\thickspace \in\thickspace  \mathbb{R}^{C_{\text{out}}}
$$

#### 逐项符号

| 符号 | 含义 | 形状 / 单位 |
|----|----|----|
| $\tilde d_i$ | 归一化邻居距离 | scalar, dimensionless |
| $g_i$ | 由距离生成的逐 channel 门控 | $\mathbb{R}^{C_{\text{in}}}$ |
| $A_{c, i}$ | voxel $c$ 对邻居 $i$ 的 softmax 权重 | scalar, $\sum_i A_{c, i} = 1$ |
| $f_{q_i}$ | 邻居 $q_i$ 的特征向量 | $\mathbb{R}^{C_{\text{in}}}$ |
| $\odot$ | 逐 channel（element-wise）乘 | — |
| $h_c$ | 中心 voxel 的池化邻居特征 | $\mathbb{R}^{C_{\text{in}}}$ |
| $y_c$ | 线性投影到输出 channel 空间 | $\mathbb{R}^{C_{\text{out}}}$ |

> 来源：models.py:93-119（`EdgeConditionedConv.forward`）；attention 加权 sum 替换早期的均匀 mean — 详见 models.py:111-115。

#### 物理意义

$A_{c, i}$ 自适应地为每个 voxel 选邻居：

- **血管 voxel**：高权重给 z 方向 offset $\Rightarrow$ 等效于"局部 in-plane penalty 高、z penalty 低"
- **肝脏 voxel**：权重均匀 $\Rightarrow$ 等效于"局部 isotropic"

------------------------------------------------------------------------

## 7. Non-local block 输出（接 BN + LeakyReLU）

$$
z_c \thickspace =\thickspace  \mathrm{LeakyReLU}_{0.1}\negthinspace \bigl(\mathrm{BN}_{3D}(y_c)\bigr)
$$

> 来源：models.py:351-353

------------------------------------------------------------------------

## 8. z-bias score（visualization metric for paper Figure F）

为了量化 "attention 是否真的偏 z 方向"，定义：

$$
\boxed{\thickspace 
\rho_{\text{z-bias}}(c) \thickspace =\thickspace  \frac{\displaystyle\sum_{i=1}^{N_{\text{total}}} A_{c, i}\thinspace  |dz_{p, i}|}
                                {\displaystyle\sum_{i=1}^{N_{\text{total}}} A_{c, i}\thinspace  |dxy_{p, i}|}
\thickspace \in\thickspace  \mathbb{R}_{\geq 0}
\thickspace }
$$

其中：

$$
|dz_{p, i}| \thickspace =\thickspace  |dz_i \cdot p_z| \quad [\text{mm}]
$$

$$
|dxy_{p, i}| \thickspace =\thickspace  \sqrt{(dy_i \cdot p_y)^{2} + (dx_i \cdot p_x)^{2}} \quad [\text{mm}]
$$

#### 物理解读

| $\rho_{\text{z-bias}}$ | 解释 | 预期 anatomy |
|---|---|---|
| $> 1$ | Attention 偏 z 方向 | Vessel-like（aorta、IVC、脊髓）|
| $\approx 1$ | Isotropic | Liver、kidney parenchyma |
| $< 1$ | Attention 偏 in-plane | 平面骨皮质、肺纹理 |

#### Numerical bounds

候选池中 $|dz_{p, i}|$ 范围：$\lbrace0.2, 0.4, \ldots, 1.0\rbrace$ mm（由 $K_z = 11,\ p_z = 0.2$）；$|dxy_{p, i}|$ 范围：$\lbrace0.625,\ 0.625\sqrt{2},\ldots\rbrace$ mm。极端情形下 $\rho_{\text{z-bias}} \in [0.32,\ 1.6]$（若 attention 全集中在最远 z offset 或 in-plane offset）。

> 来源：scripts/export_attention.py — `compute_zbias_score()`

------------------------------------------------------------------------

## 9. 当前 config 参数表

| 参数 | config key | 值 | 单位 |
|---|---|---|---|
| `adaptive_attention` | `model.adaptive_attention` | true | bool |
| $N_{\text{total}}$ | `model.num_total_neighbors` | 30 | — |
| $h$ | `model.attention_hidden_dim` | 32 | — |
| $K_{xy}$ | `model.search_window_xy` | 9 | voxel |
| $K_z$ | `model.search_window_z` | 11 | voxel |
| $(p_z, p_y, p_x)$ | `model.voxel_pitch` | (0.2, 0.625, 0.625) | mm / voxel |
| `lnfa_min_stage` | `model.lnfa_min_stage` | 2 | — |
| 启用 LNFA 的 stage 数 | derived | 3（L2, L3, L4）| — |
| 每 stage 并行 path 数 | model 结构 | 3（k=3, 5, 7）| — |
| **总 attention head 数** | derived | 9 | — |
| **总 head 参数** | derived | $\sim 96$ K | — |
| `normalize_dist` | `model.normalize_dist` | True | — |

------------------------------------------------------------------------

## 10. 流程图

```
(dz, dy, dx) [voxel]
    | × pitch                                          ← §3
    v
(dz_p, dy_p, dx_p) [mm]
    |
    +--> d_raw [mm]
    |     |
    |     +--> argsort -> top-N_total = 30 (isotropic) ← §4
    |     |              [候选池固定, 每 stage 一致]
    |     |
    |     +--> normalize -> d̃ [-]                      ← §6 距离归一化
    |                       |
    |                       v
    |                    edge_fc -> g_i (per neighbor) ← §6 距离门控
    |
[feature X (B, C, D, H, W)]
    |
    v
AdaptiveAttentionHead (1×1×1 Conv3d MLP)               ← §5
    |
    v
A (B, N_total, D, H, W) — per-voxel softmax
    |
    v
ECC 加权聚合: h_c = Σᵢ A_{c,i} · (g_i ⊙ f_{q_i})       ← §6 加权聚合
    |
    v
y_c = W_proj · h_c + b                                  ← §6 线性投影
    |
    v
z_c = LeakyReLU(BN_3D(y_c))                            ← §7
```

------------------------------------------------------------------------

## 11. Attention head 初始化与训练动力学

#### 初始化

PyTorch 默认 `nn.Conv3d` 初始化（Kaiming uniform on weight, zero on bias）。第 1 个 epoch 时 attention 近似均匀（softmax 后 ≈ $1 / N_{\text{total}} = 1/30$ per neighbor），等效于 $A_{c, i} \to 1/N_{\text{total}}$ → ECC 聚合退化为均匀 mean。

→ Warm-start 隐含成立，**无须显式 freeze attention**。

#### 训练动力学（预期）

| Epoch | Attention 状态 | 效果 |
|---|---|---|
| 1 | 近似均匀 | 类似传统 fixed-mean non-local |
| 2-5 | softmax 开始集中 | 部分 voxel 偏 z / xy |
| 5+ | Anatomy-aware pattern 形成 | 血管 ρ > 1, 肝脏 ρ ≈ 1 |

#### Failure mode 监控

- **Mode collapse**：若 $A_{c, i} \to \delta_{i, i^*}$（softmax 退化成 one-hot）→ 单邻居输出，等效 nearest-neighbor copy。监控 attention entropy $H_c = -\sum_i A_{c, i} \log A_{c, i}$，应保持 $> 0.5 \cdot \log N_{\text{total}}$。
- **Mode dispersion**：若 attention 始终均匀（$H_c \approx \log N_{\text{total}}$）→ predictor 没学到 anatomy 信号。Monitor `predictor` 权重的 L2 norm 是否随 epoch 增长。

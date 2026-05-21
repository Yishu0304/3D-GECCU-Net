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
# 3D-GECCU-Net 中 adaptive per-voxel attention 的全部公式（含单位）

*来源：`src/models.py` · Config：`configs/5.3_sweep02_t2t3.yaml`（`model.adaptive_attention: true`）*

------------------------------------------------------------------------

## 1. 物理 motivation

Voxel pitch 各向异性 $(p_z, p_y, p_x) = (0.2,  0.625,  0.625)\ \text{mm}$ ：z 方向 slice 间距比 in-plane 像素细约 $3\times$ 。在 3D non-local 聚合中，邻居 weight 的合理分配应取决于**局部解剖**：

- **血管**：z 方向细长结构（aorta 直径 ≈ 25 mm，沿 z 长度 ≈ 300 mm，长径比 ≈ 12 : 1）。物理上同 voxel 的相邻 z slice 几乎在同一血管腔内 → 应该多看 z 邻居。
- **肝脏 parenchyma**：各向同性纹理 → in-plane 与 cross-slice 邻居等价 → weight 应均匀。
- **骨皮质**：z 方向连续骨干结构 → 类似血管，但密度梯度方向不同。

任何全图固定的标量 weight scheme 都无法同时满足以上三类 anatomy。让 weight **逐 voxel** 由 local feature 端到端学得才能自适应。

**Design choice.** 候选池保持固定（用 isotropic raw distance 选 top-$N_{\text{total}}$ = 30，覆盖 z 与 xy 各方向冗余），但 ECC 聚合从均匀 mean 改成 **per-voxel softmax 加权 sum**。该 attention 由一个 spatial-local（1×1×1 conv）predictor 端到端学得。

**Assumption 1.** Voxel pitch 在整张体内均匀，无 gantry tilt、无 reformat。
**Assumption 2.** 候选池的 hard top-N 选择不可微 — 但 selection criterion（ $d_{\text{raw}}$ ）不依赖任何可学习参数，故无梯度需求。
**Assumption 3.** Attention head 的 receptive field 是 1 voxel（1×1×1 conv），完全 local prediction，不增加额外感受野。
**Assumption 4.** 多个 LNFA stage 各自独立学一个 attention head（feature scale 不同，weight 不共享）。

------------------------------------------------------------------------

## 2. 符号与单位

- Voxel index 偏移 $(dz, dy, dx)$ — 单位：**voxel**（无量纲整数）
- Voxel pitch $(p_z, p_y, p_x)$ — 单位：**mm / voxel**；config 值 $(0.2,  0.625,  0.625)$
- 搜索窗 $K_{xy} = 9$ ， $K_z = 11$ （单位：voxel）
- 候选池大小 $N_{\text{total}} = 30$
- Attention head 隐层维度 $h = 32$
- 中心 voxel $c = (z_c, y_c, x_c)$ ；近邻 $q_i = c + (dz_i, dy_i, dx_i)$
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

## 4. 候选池构造（top-N<sub>total</sub> isotropic）

候选集 $\Omega$ （剔除同 slice 的 in-plane $3\times 3$ ）：

$$
\Omega  =  \bigl\lbrace(dz, dy, dx) \in [-K_z/2,  K_z/2] \times [-K_{xy}/2,  K_{xy}/2]^{2}
 :  \neg (dz = 0 \wedge |dy| \leq 1 \wedge |dx| \leq 1)\bigr\rbrace
$$

候选邻居选择 — 按 **isotropic raw 距离** 排序取 top-$N_{\text{total}}$ ：

$$
d_{\text{raw}}(dz, dy, dx)  =  \sqrt{ dz_p^{ 2} + dy_p^{ 2} + dx_p^{ 2} }
\quad [\text{mm}]
$$

$$
\boxed{ 
\mathcal{N}_{\text{total}}  =  \mathop{\text{top-}}\limits N_{\text{total}}\bigl\lbrace d_{\text{raw}}(dz, dy, dx) \bigr\rbrace_{(dz, dy, dx) \in \Omega}
 }
$$

> 来源：models.py:243-275 — `if self.adaptive_attention: sel_alpha, sel_beta = 1.0, 1.0` 强制 isotropic。

**为何强制 isotropic 选 candidates**：若用任何各向异性偏好（例如偏好 z 或偏好 xy）选 candidates，候选池就已经被某一方向饱和；attention head 在血管处即使想看 z 邻居也无候选可选。Isotropic candidates 让 z / xy 各方向都进入池子，attention 才有自由度。

**N_total 大小选择**： $N_{\text{total}} = 30$ ，比传统 hard top-20 多 10 个 candidates 作 redundancy。中间张量 $(B, D \cdot H \cdot W, N_{\text{total}}, C)$ 显存涨 $30 / 20 = 1.5\times$ 。

------------------------------------------------------------------------

## 5. AdaptiveAttentionHead — per-voxel softmax predictor

#### 公式

记 $W^{(1)} \in \mathbb{R}^{h \times C_{\text{in}}}$ 、 $W^{(2)} \in \mathbb{R}^{N_{\text{total}} \times h}$ 为两层 1×1×1 Conv3d 权重（含 bias 略）， $\sigma_{0.1}(\cdot) = \mathrm{LeakyReLU}_{0.1}(\cdot)$ ， $*$ 为 1×1×1 spatial convolution（对每个 voxel 独立等价于全连接）：

$$
\boxed{ 
A  =  \mathrm{softmax}_{N_{\text{total}}}\Bigl( W^{(2)}  *  \sigma_{0.1}\bigl(W^{(1)}  *  X\bigr) \Bigr)
 }
$$

#### 不变量

$$
\sum_{i=1}^{N_{\text{total}}} A_{b, i, d, h, w}  =  1, \qquad
A_{b, i, d, h, w}  \geq  0
\quad \forall (b, d, h, w)
$$

#### 参数量（每 stage）

$$
|\theta_{\text{head}}^{(\ell)}|  =  \underbrace{(C_{\text{in}}^{(\ell)} \cdot h + h)}_{W^{(1)},  b^{(1)}}  +  \underbrace{(h \cdot N_{\text{total}} + N_{\text{total}})}_{W^{(2)},  b^{(2)}}
$$

| Stage | $C_{\text{in}}$ | $|\theta_{\text{head}}|$ |
|---|---|---|
| Encoder L2 (lnfa_min_stage) | 128 | $128 \cdot 32 + 32 + 32 \cdot 30 + 30 = 5 118$ |
| Encoder L3 | 256 | $9 246$ |
| Encoder L4 | 512 | $17 502$ |
| **总（3 stage × 3 path）** | — | $\sim 96$ K |

> 来源：models.py:123-156（`class AdaptiveAttentionHead`）。Predictor 为 `nn.Conv3d(C_in, h, k=1) → LeakyReLU → nn.Conv3d(h, N_total, k=1)`，softmax 沿 channel 轴归一化。

------------------------------------------------------------------------

## 6. EdgeConditionedConv — 距离门控 + attention 加权聚合

#### 距离归一化（喂给 edge_fc）

当前 config 用 `normalize_dist = True`：

$$
\tilde d_i  =  \frac{d_{\text{raw}}(\text{offset}_i)}{\max_{ j}  d_{\text{raw}}(\text{offset}_j)}
\quad i = 1, \ldots, N_{\text{total}}
$$

> 来源：models.py:280-284。归一化后单位由 mm 转为 dimensionless，保持 `edge_fc` 输入 scale 稳定。

#### 距离门控

$$
g_i  =  \mathrm{MLP}_{\text{edge}}(\tilde d_i)  \in  \mathbb{R}^{C_{\text{in}}}
$$

$$
\mathrm{MLP}_{\text{edge}} :  \mathbb{R}^{1}  \xrightarrow{ 64 }  \mathbb{R}^{64}  \xrightarrow{ \text{ReLU} }  \mathbb{R}^{64}  \xrightarrow{ \text{ReLU} }  \mathbb{R}^{C_{\text{in}}}
$$

#### Attention 加权聚合（**核心改动**）

$$
\boxed{ 
h_c  =  \sum_{i=1}^{N_{\text{total}}} A_{c, i} \bigl(g_i  \odot  f_{q_i}\bigr)
 \in  \mathbb{R}^{C_{\text{in}}}
 }
$$

#### 线性投影到输出 channel

$$
y_c  =  W_{\text{proj}} h_c  +  b
 \in  \mathbb{R}^{C_{\text{out}}}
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
z_c  =  \mathrm{LeakyReLU}_{0.1}\bigl(\mathrm{BN}_{3D}(y_c)\bigr)
$$

> 来源：models.py:351-353

------------------------------------------------------------------------

## 8. z-bias score（visualization metric for paper Figure F）

为了量化 "attention 是否真的偏 z 方向"，定义：

$$
\boxed{ 
\rho_{\text{z-bias}}(c)  =  \frac{\displaystyle\sum_{i=1}^{N_{\text{total}}} A_{c, i}  |dz_{p, i}|}
                                {\displaystyle\sum_{i=1}^{N_{\text{total}}} A_{c, i}  |dxy_{p, i}|}
 \in  \mathbb{R}_{\geq 0}
 }
$$

其中：

$$
|dz_{p, i}|  =  |dz_i \cdot p_z| \quad [\text{mm}]
$$

$$
|dxy_{p, i}|  =  \sqrt{(dy_i \cdot p_y)^{2} + (dx_i \cdot p_x)^{2}} \quad [\text{mm}]
$$

#### 物理解读

| $\rho_{\text{z-bias}}$ | 解释 | 预期 anatomy |
|---|---|---|
| $> 1$ | Attention 偏 z 方向 | Vessel-like（aorta、IVC、脊髓）|
| $\approx 1$ | Isotropic | Liver、kidney parenchyma |
| $< 1$ | Attention 偏 in-plane | 平面骨皮质、肺纹理 |

#### Numerical bounds

候选池中 $|dz_{p, i}|$ 范围： $\lbrace0.2, 0.4, \ldots, 1.0\rbrace$ mm（由 $K_z = 11,\ p_z = 0.2$ ）； $|dxy_{p, i}|$ 范围： $\lbrace0.625,\ 0.625\sqrt{2},\ldots\rbrace$ mm。极端情形下 $\rho_{\text{z-bias}} \in [0.32,\ 1.6]$ （若 attention 全集中在最远 z offset 或 in-plane offset）。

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

- **Mode collapse**：若 $A_{c, i} \to \delta_{i, i^*}$ （softmax 退化成 one-hot）→ 单邻居输出，等效 nearest-neighbor copy。监控 attention entropy $H_c = -\sum_i A_{c, i} \log A_{c, i}$ ，应保持 $> 0.5 \cdot \log N_{\text{total}}$ 。
- **Mode dispersion**：若 attention 始终均匀（ $H_c \approx \log N_{\text{total}}$ ）→ predictor 没学到 anatomy 信号。Monitor `predictor` 权重的 L2 norm 是否随 epoch 增长。

------------------------------------------------------------------------

## 12. HU-gated z-bias prior（opt-in extension）

§1-11 描述纯 adaptive attention：predictor 完全从 voxel feature 学权重，没有任何物理先验。本节描述一个**可选扩展** — 在 softmax logits 上**叠加**一个由 HU 值门控的物理 prior，让"骨头 / 造影血管 / 其它 z-elongated 致密结构"自动偏向 z 方向邻居。

**Switch**：`model.hu_zbias_prior` (yaml)；`false` 时下文公式全部 collapse 回 §5（bit-exact）。

### 12.0 物理 motivation

HU 值与 anatomy 类的近似对应（80 kVp 单能近似）：

| Anatomy | HU 范围 | z 方向延展性 |
|---|---|---|
| 空气 / 肺 | $\lesssim -500$ | n/a |
| 软组织 (肝脏 parenchyma) | $\approx 30 \sim 80$ | 各向同性 |
| 软组织 (肌肉) | $\approx 40 \sim 60$ | 各向同性 |
| 造影血管 (主动脉、IVC) | $\approx 200 \sim 600$ | **强 z 延展** |
| 骨皮质 | $\approx 800 \sim 2000$ | **强 z 延展** |

→ "HU 高的 voxel 倾向于在 z 方向连续" 是数据集层面**可观察**的物理先验，不依赖学习即可写下。HU prior 把这条先验注入 attention，避免 predictor 在小数据量下必须从零学这条规律。

**Assumption 5.** 输入 80/140 kVp patches 是**原始 HU 单位**（datasets.py 没做归一化）；若上游引入归一化，需在 prior 进 sigmoid 前 de-normalize 回 HU。
**Assumption 6.** HU 与 anatomy 的对应在 phantom 仿真域内成立（XCAT material 表已固定）；临床数据需重新校 hu0。
**Assumption 7.** Prior 强度 λ 是**每 stage 独立**可学标量，不跨 stage 共享；不同 receptive field 对应不同物理尺度。

### 12.1 物理 prior 权重 w<sub>c</sub>（固定，不学）

对**已选定的 $N_{\text{total}}$ 个候选 offset**（按 §4 isotropic 选出），分别计算一个 anisotropic 加权距离：

$$
d_w^{(i)} \;=\; \sqrt{\,\alpha_z^{(\text{prior})} \cdot dz_{p,i}^{\,2} \;+\; \beta_{xy}^{(\text{prior})} \cdot \bigl(dy_{p,i}^{\,2} + dx_{p,i}^{\,2}\bigr)\,}
\quad [\text{mm}]
$$

参数默认值：$\alpha_z^{(\text{prior})} = 1.0,\; \beta_{xy}^{(\text{prior})} = 1.5$ → xy 方向加权惩罚更重 → z 邻居 $d_w$ 更小。

把"距离小"映射为"偏好高"：

$$
w_i \;=\; -d_w^{(i)}
$$

跨 $N_{\text{total}}$ 个候选**标准化**（零均值单位方差）：

$$
\boxed{\;
w_c^{(i)} \;=\; \frac{w_i - \bar w}{\sigma_w + \varepsilon}
\;\in\; \mathbb{R}
\;}
$$

其中 $\bar w = \frac{1}{N_{\text{total}}} \sum_i w_i,\; \sigma_w = \mathrm{std}(w_i),\; \varepsilon = 10^{-6}$。

**性质**：
- $w_c$ 是固定的 $N_{\text{total}}$ 维向量，**不参与梯度**（register as buffer）
- z 方向 offset：$w_c > 0$（推 logits 升高）
- xy 方向 offset：$w_c < 0$（推 logits 降低）
- 跨候选总和 ≈ 0（标准化），与 softmax 平移不变性一致

> 来源：models.py:413-433 — `_precompute_offsets()` 末尾。

### 12.2 HU sigmoid 门控 g(HU)

定义：

$$
\boxed{\;
g(\mathrm{HU}_c) \;=\; \sigma\!\left(\frac{\mathrm{HU}_c - h_0}{\tau}\right) \;=\; \frac{1}{1 + e^{-(\mathrm{HU}_c - h_0)/\tau}}
\;\in\; [0, 1]
\;}
$$

参数默认值：$h_0 = 100$ HU（gate midpoint），$\tau = 50$ HU（gate slope）。

**典型 g 值**：

| Anatomy | HU | $g(\mathrm{HU})$ |
|---|---|---|
| 空气 | $-1000$ | $\approx 10^{-10}$ |
| 软组织 | $50$ | $\approx 0.27$ |
| 造影血管 | $400$ | $\approx 1.00$ |
| 骨皮质 | $1500$ | $\approx 1.00$ |

→ 软组织 / 空气 voxel 的 prior 几乎被门控**关闭**；高 HU voxel prior **完全打开**。

**HU 来源**：从输入 80 kVp 通道（`hu_zbias_energy_channel: 0`）直接读取，**不经任何归一化**。Stage 较深时 HU 还在 input resolution，先 `F.adaptive_avg_pool3d` 下采样到 logits 的 $(D, H, W)$。

> 来源：models.py:265-266 — HU 池化 + sigmoid 计算。

### 12.3 可学习强度 λ<sup>(ℓ)</sup>（每 stage 1 个标量）

每个 LNFA stage $\ell$ 各注册一个 `nn.Parameter`：

$$
\lambda^{(\ell)} \;\in\; \mathbb{R}, \quad \lambda^{(\ell)}_{\text{init}} = 1.0
$$

控制该 stage 的 prior 强度。端到端反向传播自动学：

- 数据支持 prior → $\lambda^{(\ell)}$ 大
- 数据不支持 prior → $\lambda^{(\ell)} \to 0$（prior 自动关掉）

**每 stage 独立**：不同 receptive field 对应不同物理尺度（浅层局部纹理 vs 深层器官级），prior 的最佳强度不同。

### 12.4 Bias 注入 + softmax

把 prior 加到 §5 predictor 的 logits 上，再做 softmax：

$$
\boxed{\;
A_{c, i} \;=\; \mathrm{softmax}_{N_{\text{total}}}\!\Bigl(\,\underbrace{\mathrm{Predictor}(X_c)_i}_{\text{adaptive, §5}} \;+\; \underbrace{\lambda^{(\ell)} \cdot g(\mathrm{HU}_c) \cdot w_c^{(i)}}_{\text{HU-gated prior, §12}}\,\Bigr)
\;}
$$

**当 prior 关闭** (`hu_zbias_prior: false`)：bias 项为 0，公式 collapse 回 §5.2。

**Broadcast 维度核对**：
- $\mathrm{Predictor}(X_c)$ ∈ $\mathbb{R}^{B \times N_{\text{total}} \times D \times H \times W}$
- $\lambda^{(\ell)}$ ∈ $\mathbb{R}$（标量，broadcast 全维）
- $g(\mathrm{HU}_c)$ ∈ $\mathbb{R}^{B \times 1 \times D \times H \times W}$（broadcast 跨 N）
- $w_c$ ∈ $\mathbb{R}^{N_{\text{total}}}$，reshape 为 $(1, N_{\text{total}}, 1, 1, 1)$ 再 broadcast
- Bias 形状 = $\mathbb{R}^{B \times N_{\text{total}} \times D \times H \times W}$ ✓

> 来源：models.py:265-269 — `AdaptiveAttentionHead.forward` 的 bias 注入。

### 12.5 L2 正则化 R(λ)

防 $\lambda^{(\ell)}$ 失控发散，对每个 stage 的 $\lambda$ 加 L2 penalty：

$$
\mathcal{R}_{\lambda} \;=\; \mu \cdot \sum_{\ell \in \text{LNFA stages}} \bigl(\lambda^{(\ell)}\bigr)^{2}
$$

参数默认值：$\mu = 10^{-3}$（`hu_zbias_lambda_l2`）。

加到总训练 loss：

$$
\mathcal{L}_{\text{train}} \;=\; \mathcal{L}_{\text{HybridLoss3D}} \;+\; \mathcal{R}_{\lambda}
$$

**为何不直接 clip $\lambda \in [0, \lambda_{\max}]$**：硬 clip 在边界处梯度不连续，L2 软约束让 $\lambda$ 自由学但抑制无意义的极大值。

**特殊性**：$\mathcal{R}_{\lambda}$ 加在 autocast 之外（DDP-safe），训练 log 记录为单独字段 `zbias_reg`。

> 来源：scripts/train.py — `run_epoch` 调 `model.zbias_reg_loss()`。

### 12.6 Disabled 状态保证 bit-exact 兼容性

当 `hu_zbias_prior: false`：

1. **不创建** `lambda` `nn.Parameter` → state_dict 多余 key 数 = 0
2. **不注册** `zbias_wc` buffer → state_dict key 集合不变
3. AdaptiveAttentionHead.forward 跳过 bias 分支 → 数值上与 §5.2 完全一致
4. `zbias_reg_loss()` 返回 0 标量 → 训练 loss 不受影响

→ **CP1-CP7 旧 checkpoint 在 `hu_zbias_prior: false` 下加载兼容**（仍需 §12.7 验证）。

### 12.7 验证 (verify_hu_zbias.py)

`scripts/verify_hu_zbias.py` 验证 4 项：

| 验证项 | 期望 | 含义 |
|---|---|---|
| Compile / import | 无错误 | 代码语法 + 类型注解 OK |
| OFF-mode bit-exact parity | state_dict key 集合 + 数值精确一致 | 不破坏旧 checkpoint |
| ON-mode gradient flow | $\lambda^{(\ell)}$ 梯度 finite + 非零 | prior 真的在学 |
| Invalid config fail-fast | yaml 写错时立刻报错 | 防 silent 配错 |

`configs/smoke_zbias.yaml` + 3-epoch smoke train：验证 loss 单调下降、无 NaN、`zbias_reg` 正常 log。

### 12.8 当前 config 参数表（HU prior on/off 共用）

| 参数 | config key | 默认值 | 单位 |
|---|---|---|---|
| Prior on/off | `model.hu_zbias_prior` | `false` | bool |
| 初始 λ | `model.hu_zbias_lambda_init` | 1.0 | — |
| $\alpha_z^{(\text{prior})}$ | `model.hu_zbias_alpha_z` | 1.0 | — |
| $\beta_{xy}^{(\text{prior})}$ | `model.hu_zbias_beta_xy` | 1.5 | — |
| Sigmoid midpoint $h_0$ | `model.hu_zbias_hu0` | 100 | HU |
| Sigmoid slope $\tau$ | `model.hu_zbias_tau` | 50 | HU |
| HU 读哪个 channel | `model.hu_zbias_energy_channel` | 0（80 kVp）| — |
| L2 正则系数 $\mu$ | `model.hu_zbias_lambda_l2` | $10^{-3}$ | — |

### 12.9 与 adaptive attention 的合作关系

| 部分 | 角色 | 学习吗 | 形状 |
|---|---|---|---|
| Predictor $W^{(1)}, W^{(2)}$ | anatomy-aware 学习（血管/肝脏区别）| ✅ | 每 stage ~5-17 K |
| $w_c$ | 物理 prior 权重（z 邻居高 / xy 邻居低）| ❌ 固定 | $N_{\text{total}}$ 维 |
| $\lambda^{(\ell)}$ | "物理推力强度"（每 stage 标量）| ✅ | 1 个 / stage |
| $g(\mathrm{HU}_c)$ | HU 门控（HU 高才开启）| ❌ 由 HU 决定 | per voxel |

**分工**：Predictor 学**软组织区**的 anatomy pattern（HU 低，prior 几乎被关），HU prior 接管**高 HU 区**（骨/血管）的方向偏好。两路在 logits 层**线性叠加**，softmax 是最后一步。

### 12.10 流程图（adaptive + HU prior 联合）

```
voxel feature X (B, C, D, H, W)              输入 HU (B, 1, D0, H0, W0)
        |                                                |
        v                                                v
   Predictor (W1, W2)              g(HU) = sigmoid((HU - h0) / tau)
        |                                                |
        |                                                +---> adaptive_avg_pool3d -> (B, 1, D, H, W)
        v                                                                                |
   logits (B, N_total, D, H, W)                                                          |
        |                                                                                |
        |                                                                                v
        |               +-----------------------------------------+
        |               |  bias = lambda^(L) * g(HU) * w_c        |  <- §12.4
        |               |  (broadcast (1, N, 1, 1, 1) -> 5D)      |
        |               +-------------------+---------------------+
        |                                   |
        |     +-----------------------------+
        |     |
        v     v
   logits + bias                                  <-  prior 关时 bias = 0
        |
        v
   Softmax over N_total
        |
        v
   A (B, N_total, D, H, W)                         <-  喂给 ECC 加权聚合（§6）
```

→ **关闭 prior**：bias = 0 → logits 不变 → 完全等价于 §5.2。
→ **打开 prior**：z 方向邻居在高 HU voxel 处获得 $\lambda \cdot g \cdot w_c > 0$ 的额外 logit → softmax 后权重提升。

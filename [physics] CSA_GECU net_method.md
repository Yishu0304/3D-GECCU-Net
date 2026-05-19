---
title: "Cross-Slice-Aware GECCU-Net 完整数学方法"
tags:
  - physics
  - cross-slice-aware
  - gecc-unet
  - dect-material-decomposition
  - adaptive-attention
date_created: 2026-05-12
date_updated: 2026-05-17
---

# Cross-Slice-Aware Graph Edge-Conditioned U-Net 数学方法

*实现：`src/models.py` · `src/losses.py` · Config：`configs/5.3_sweep02_t2t3.yaml`（`model.adaptive_attention: true`）*

------------------------------------------------------------------------

## 0. 物理 motivation

Dual-Energy CT（DECT）在两个有效能量 $E_1, E_2$ 上各测一次 linear attenuation coefficient（LAC），希望从这两次测量还原 $k = 3$ 种 material concentration $(\rho_W, \rho_{Ca}, \rho_I)$。从 $m = 2$ 次测量恢复 $k = 3$ 个 unknown，是欠定线性逆问题（under-determined inverse problem）。直接最小二乘求解（`scripts/baseline_lsq.py`）数值不稳定，尤其对 iodine —— iodine 在临床浓度 $\sim 3 \times 10^{-4}\ \text{g/cm}^3$ 量级，比 water、calcium 低 3–4 个数量级，SNR 极低。

**核心思路：** 用深度学习把图像 prior（解剖结构、邻近 slice 的冗余信息）当 regularizer，缩小解空间。

**关键贡献（相对 Shi et al. MBEC 2024 原 paper 的 2D U-Net + in-plane non-local）：** 把 non-local feature aggregation 从 in-plane 扩到 cross-slice 3D；并把固定 $(\alpha_z, \beta_{xy})$ 全局距离权重升级为 **per-voxel adaptive softmax attention**，使 attention 在解剖学敏感区（vessel-like / parenchyma-like / cortical-bone-like）自适应分配 z / xy 邻居权重。

**Assumption 1（pitch 各向异性）：** voxel pitch $(p_z, p_y, p_x) = (0.2,\thinspace  0.625,\thinspace  0.625)\ \text{mm}$ 在整张 phantom 体内均匀；无 gantry tilt、无 reformat。

**Assumption 2（material basis）：** 全身组织可由 water / calcium-hydroxyapatite / iodine 三种基组线性叠加近似。HA 作为 Ca 含量代理，是临床 DECT 标准选择。

**Assumption 3（noise model）：** 训练阶段假设 GT $(\rho_W, \rho_{Ca}, \rho_I)$ 为 noise-free（由 XCAT phantom + element-conservation least squares 生成）；CT 输入 $\mu(E)$ 含 GE-simulator 添加的 quantum noise + scatter。

**Assumption 4（attention 端到端可学）：** 候选池的 hard top-N 选择不可微，但 selection criterion（isotropic $d_{\text{raw}}$）不依赖任何可学习参数，故无梯度需求。Attention head 的 receptive field 为 1 voxel（1×1×1 conv），不增加额外感受野。

------------------------------------------------------------------------

## 1. 符号与单位

| 符号 | 含义 | 形状 / 单位 |
|----|----|----|
| $X$ | DECT 输入（两 energy 的 LAC volume）| $(B, m, D, H, W)$，$m = 2$ |
| $Y$ | Material concentration GT / 预测 | $(B, k, D, H, W)$，$k = 3$ |
| $(p_z, p_y, p_x)$ | Voxel pitch | $(0.2, 0.625, 0.625)$ mm / voxel |
| $(D, H, W)$ | Patch 大小 | $(11, 128, 128)$ voxel |
| $K_{xy},\thinspace  K_z$ | Non-local 搜索窗 | $9,\thinspace  11$ voxel |
| $N_{\text{total}}$ | Adaptive 候选池大小 | $30$（`num_total_neighbors`）|
| $h$ | Attention head 隐层 | $32$（`attention_hidden_dim`）|
| $A$ | Per-voxel softmax attention | $(B, N_{\text{total}}, D, H, W)$ |
| $C_\ell^{\text{in/out}}$ | Encoder stage $\ell$ 通道数 | encoder = $(32, 64, 128, 256, 512)$ |
| $\lambda_0, \lambda_1, \lambda_2$ | Hybrid loss 三项权重 | $1.0,\thinspace  0.054,\thinspace  1.16$ |
| $w_I,\thinspace  \alpha_W,\thinspace  \beta_W$ | Iodine / water-L2 / water-grad sweep knobs | $1.0,\thinspace  1.0,\thinspace  0.0$ |

材料通道顺序：$(W, Ca, I) \equiv (0, 1, 2)$。

------------------------------------------------------------------------

## 2. DECT 前向模型与逆问题病态性

### 2.1 起始方程：linear attenuation 的物质叠加

在能量 $E$ 处，photon 通过混合介质的 linear attenuation coefficient 满足

$$
\mu(E) \thickspace =\thickspace  \sum_{i=1}^{k} \rho_i \cdot \left(\frac{\mu}{\rho}\right)_i (E)
\quad [\text{cm}^{-1}]
$$

其中 $\rho_i\ [\text{g/cm}^3]$ 是第 $i$ 个基组的 mass concentration，$(\mu/\rho)_i(E)\ [\text{cm}^2/\text{g}]$ 是该基组在能量 $E$ 的 mass attenuation coefficient（NIST 表）。

### 2.2 矩阵形式

对 $m = 2$ 个有效能量 $E_1 = 49.2$ keV、$E_2 = 94.1$ keV，

$$
\underbrace{\begin{pmatrix} \mu(E_1) \\ \mu(E_2) \end{pmatrix}}_{\mu \in \mathbb{R}^{m \times 1}}
\thickspace =\thickspace 
\underbrace{\begin{pmatrix}
(\mu/\rho)_W (E_1) & (\mu/\rho)_{Ca}(E_1) & (\mu/\rho)_I (E_1) \\
(\mu/\rho)_W (E_2) & (\mu/\rho)_{Ca}(E_2) & (\mu/\rho)_I (E_2)
\end{pmatrix}}_{M \in \mathbb{R}^{m \times k}}
\cdot
\underbrace{\begin{pmatrix} \rho_W \\ \rho_{Ca} \\ \rho_I \end{pmatrix}}_{\rho \in \mathbb{R}^{k \times 1}}
$$

代入当前数值（NIST via xraydb，配置见 `scripts/baseline_lsq.py:268-281`）：

$$
M \approx \begin{pmatrix}
0.22924 & 0.6076 & 12.86 \\
0.171   & 0.184  & 1.94
\end{pmatrix}
\quad [\text{cm}^2/\text{g}]
$$

### 2.3 病态性

$M \in \mathbb{R}^{2 \times 3}$ 行 < 列，方程组**欠定**。Pseudo-inverse 解

$$
\hat\rho \thickspace =\thickspace  M^+ \mu \thickspace +\thickspace  (\mathbb{I} - M^+ M)\thinspace  z,\quad z \in \mathbb{R}^k
$$

存在一维 null space —— 唯一性必须由额外 prior 提供（least-squares + non-negativity / dictionary / DL）。

### 2.4 神经网络扮演的角色

学习映射 $f_\theta: X \mapsto \hat Y$，使

$$
\hat Y \thickspace =\thickspace  f_\theta(X) \thickspace \approx\thickspace  \rho_{\text{GT}}
$$

其中 $\theta$ 通过最小化 hybrid loss（§9）在 paired $(X, \rho_{\text{GT}})$ 数据上训练。Network 等价于隐式学习了一个 voxel-wise prior $p(\rho \mid \text{neighborhood})$，且这个 neighborhood 由 §5 的 adaptive cross-slice attention 自适应选取。

------------------------------------------------------------------------

## 3. 网络整体架构

输入 $X \in \mathbb{R}^{B \times 2 \times D \times H \times W}$，输出 $\hat Y \in \mathbb{R}^{B \times 3 \times D \times H \times W}$，端到端结构：

$$
X \thickspace \to\thickspace  \underbrace{E_0 \to E_1 \to E_2 \to E_3 \to E_4}_{\text{Encoder（5 stage）}}
\thickspace \to\thickspace  \underbrace{D_3 \to D_2 \to D_1 \to D_0}_{\text{Decoder（4 stage）}}
\thickspace \to\thickspace  \mathrm{Conv}_{1\times 1} \thickspace \to\thickspace  \mathrm{Softplus} \thickspace \to\thickspace  \hat Y
$$

每个 encoder stage $\ell$ 通道数 $C_\ell \in \lbrace32, 64, 128, 256, 512\rbrace$，stage 间 $\mathrm{MaxPool}_{2\times 2}$ 在 plane 内降采样（z 维不变）。Decoder 镜像 4 个 stage，bilinear upsample + 3×3 conv + skip concat + 2× conv。

**Tensor convention：** 全程 $(B, C, D, H, W)$。所有 2D conv（Conv2d / MaxPool2d / Upsample）通过 `_fold_d` 把 $D$ 折进 batch 维（变成 $(B \cdot D, C, H, W)$）后施加，再 `_unfold_d` 还原。3D non-local 直接在 5D tensor 上操作（§5）。

Source: `src/models.py:617-730`（fold/unfold 在 `:44-56`）

------------------------------------------------------------------------

## 4. Multi-scale encoder（3 路并行 k=3, 5, 7）

### 4.1 ConvBlock2D

固定 kernel size $k \in \lbrace3, 5, 7\rbrace$，3 层堆叠：

$$
\mathrm{ConvBlock}_k (x) \thickspace =\thickspace  \bigl(\thinspace \mathrm{LeakyReLU}_{0.1} \circ \mathrm{BN} \circ \mathrm{Conv2d}_{k}\thinspace \bigr)^{\negthinspace 3}(x)
$$

`padding = k // 2` 保持 in-plane 尺寸不变。

### 4.2 EncoderBlock：3 路 + LNFA + 1×1 融合

$$
\text{path}_k \thickspace =\thickspace  \mathrm{LNFA}_k\negthinspace \bigl(\mathrm{ConvBlock}_k(x)\bigr),\qquad k \in \lbrace3, 5, 7\rbrace
$$

$$
E(x) \thickspace =\thickspace  \mathrm{LeakyReLU}\negthinspace \Bigl(\mathrm{BN}\bigl(\mathrm{Conv}_{1\times 1}[\thinspace \text{path}_3 ; \text{path}_5 ; \text{path}_7\thinspace ]\bigr)\Bigr)
$$

$[\thinspace \cdot\thinspace ;\thinspace \cdot\thinspace ]$ 表示 channel 维 concatenation（concat 后 $3C_\ell$ 通道，1×1 conv 投回 $C_\ell$）。

**为什么 paper-faithful 用 literal k=3/5/7 而非 dilated k=3：** 大 kernel 直接覆盖更大 receptive field，CT slice 上不同尺度结构（vessel ≈ 1–3 voxel，bone trabecula ≈ 3–7 voxel，soft-tissue gradient ≈ 7+ voxel）需要原生大 kernel 才能在浅层捕获。Dilated conv 在 sparse sampling 下漏 mid-frequency 内容。

**LNFA 启用条件：** 只在 encoder stage $\ell \geq$ `lnfa_min_stage` $= 2$ 开。$\ell = 0, 1$ 的 in-plane 空间最大（128×128, 64×64），中间张量显存爆炸，且物理上 $K_{xy} = 9$ voxel × $0.625$ mm = 5.6 mm 在浅层 receptive field 内不算"non-local"。

Source: `src/models.py:425-538`

------------------------------------------------------------------------

## 5. Cross-slice adaptive attention non-local

### 5.0 设计动机：从静态权重到 per-voxel adaptive attention

不同 anatomy 对邻居的偏好不同：

- **血管 voxel**（aorta 直径 ≈ 25 mm，沿 z 长 ≈ 300 mm，长径比 ≈ 12 : 1）：相邻 z slice 几乎在同一血管腔内 → 应多看 z 邻居。
- **肝脏 parenchyma**：各向同性纹理 → in-plane 与 cross-slice 邻居等价 → weight 应均匀。
- **骨皮质**：z 方向连续骨干结构 → 类似血管。

任何全图固定的标量 $(\alpha_z, \beta_{xy})$ 都无法同时满足以上情形。让 attention **逐 voxel 端到端学得**才能自适应解剖。

**Design split：** 候选池保持固定（top-$N_{\text{total}}$ by isotropic distance，覆盖 z 与 xy 各方向），但 ECC 聚合从 uniform mean 改成 **per-voxel softmax 加权 sum**。Attention 由一个 1×1×1 Conv3D MLP predictor 端到端学得（**Source: `src/models.py:123-156`**）。

### 5.1 候选池构造（top-$N_{\text{total}}$ isotropic）

候选集 $\Omega$（剔除同 slice 的 in-plane $3\times 3$，paper-faithful）：

$$
\Omega \thickspace =\thickspace  \bigl\lbrace (dz, dy, dx) \in [-K_z/2,\thinspace  K_z/2] \times [-K_{xy}/2,\thinspace  K_{xy}/2]^2 \thickspace :\thickspace  \neg\thinspace (dz = 0 \wedge |dy| \leq 1 \wedge |dx| \leq 1) \bigr\rbrace
$$

物理距离（voxel index → mm）：

$$
dz_p = dz \cdot p_z,\quad dy_p = dy \cdot p_y,\quad dx_p = dx \cdot p_x \quad [\text{mm}]
$$

Isotropic raw Euclidean 距离：

$$
d_{\text{raw}}(dz, dy, dx) \thickspace =\thickspace  \sqrt{\thinspace dz_p^2 + dy_p^2 + dx_p^2\thinspace } \quad [\text{mm}]
$$

Top-$N_{\text{total}}$ 选择：

$$
\boxed{\thickspace 
\mathcal{N}_{\text{total}} \thickspace =\thickspace  \mathop{\text{top-}}\limits N_{\text{total}}\bigl\lbrace\thinspace d_{\text{raw}}(dz, dy, dx)\thinspace \bigr\rbrace_{(dz, dy, dx) \in \Omega}
\thickspace }
$$

**为何强制 isotropic 选 candidates：** 若用任何各向异性偏好（如偏好 z 或偏好 xy）选 candidates，候选池就已被某方向饱和；attention head 在血管处即使想看 z 邻居也无候选可选。Isotropic candidates 让 z / xy 各方向都进入池子，attention 才有自由度。

**$N_{\text{total}}$ 大小：** $N_{\text{total}} = 30$，比传统 hard top-20 多 10 个 candidate 作 redundancy。中间张量 $(B, D \cdot H \cdot W, N_{\text{total}}, C)$ 显存涨 $30 / 20 = 1.5\times$。

Source: `src/models.py:234-285`（`adaptive_attention=True` 时 `sel_alpha, sel_beta = 1.0, 1.0` 强制 isotropic）。

完整推导见 [xyz_penalty_formulas](xyz_penalty_formulas.md)。

### 5.2 AdaptiveAttentionHead：per-voxel softmax predictor

记 $W^{(1)} \in \mathbb{R}^{h \times C_{\text{in}}}$、$W^{(2)} \in \mathbb{R}^{N_{\text{total}} \times h}$ 为两层 1×1×1 Conv3d 权重（含 bias 略），$\sigma_{0.1}(\cdot) = \mathrm{LeakyReLU}_{0.1}(\cdot)$，$*$ 表示 1×1×1 spatial convolution（每 voxel 独立等价于全连接）：

$$
\boxed{\thickspace 
A \thickspace =\thickspace  \mathrm{softmax}_{N_{\text{total}}}\negthinspace \Bigl(\thinspace W^{(2)} \thickspace *\thickspace  \sigma_{0.1}\negthinspace \bigl(W^{(1)} \thickspace *\thickspace  X\bigr)\thinspace \Bigr)
\thickspace \in\thickspace  \mathbb{R}^{B \times N_{\text{total}} \times D \times H \times W}
\thickspace }
$$

**不变量：**

$$
\sum_{i=1}^{N_{\text{total}}} A_{b, i, d, h, w} \thickspace =\thickspace  1,\qquad
A_{b, i, d, h, w} \thickspace \geq\thickspace  0 \quad \forall (b, d, h, w)
$$

**参数量（每 stage）：**

$$
\#\theta_{\text{head}}^{(\ell)} \thickspace =\thickspace  \underbrace{(C_{\text{in}}^{(\ell)} \cdot h + h)}_{W^{(1)},\thinspace  b^{(1)}} \thickspace +\thickspace  \underbrace{(h \cdot N_{\text{total}} + N_{\text{total}})}_{W^{(2)},\thinspace  b^{(2)}}
$$

| Stage | $C_{\text{in}}$ | $\#\theta_{\text{head}}$ |
|---|---|---|
| Encoder L2（`lnfa_min_stage`）| 128 | $128 \cdot 32 + 32 + 32 \cdot 30 + 30 = 5\thinspace 118$ |
| Encoder L3 | 256 | $9\thinspace 246$ |
| Encoder L4 | 512 | $17\thinspace 502$ |
| **总（3 stage × 3 path）** | — | $\sim 96$ K |

Source: `src/models.py:123-156`。Predictor 结构为 `nn.Conv3d(C_in, h, k=1) → LeakyReLU(0.1) → nn.Conv3d(h, N_total, k=1)`，softmax 沿 channel 轴归一化。

### 5.3 Edge-Conditioned Convolution（attention-weighted aggregation）

#### Step 1. 距离归一化（喂给 edge_fc）

`normalize_dist = True`：

$$
\tilde d_i \thickspace =\thickspace  \frac{d_{\text{raw}}(\text{offset}_i)}{\max_j d_{\text{raw}}(\text{offset}_j)},\quad i = 1, \ldots, N_{\text{total}}
$$

归一化把 MLP_edge 输入 scale 锁在 $[0, 1]$，跨 encoder stage 共享一个 MLP 时不会因绝对距离不同导致 saturation。

#### Step 2. 距离 → 逐 channel 门控

$$
g_i \thickspace =\thickspace  \mathrm{MLP}_{\text{edge}}(\tilde d_i) \thickspace \in\thickspace  \mathbb{R}^{C_{\text{in}}}
$$

$$
\mathrm{MLP}_{\text{edge}} :\thickspace  \mathbb{R}^{1} \thickspace \xrightarrow{\thinspace 64\thinspace }\thickspace  \mathbb{R}^{64} \thickspace \xrightarrow{\thinspace \text{ReLU}\thinspace }\thickspace  \mathbb{R}^{64} \thickspace \xrightarrow{\thinspace \text{ReLU}\thinspace }\thickspace  \mathbb{R}^{C_{\text{in}}}
$$

#### Step 3. Attention-weighted aggregation（**核心改动**）

$$
\boxed{\thickspace 
h_c \thickspace =\thickspace  \sum_{i=1}^{N_{\text{total}}} A_{c, i}\thinspace  \bigl(g_i \thickspace \odot\thickspace  f_{q_i}\bigr) \thickspace \in\thickspace  \mathbb{R}^{C_{\text{in}}}
\thickspace }
$$

$\odot$ 是 element-wise（逐 channel）乘。$A_{c, i}$ 与 $g_i$ 联合作用：$g_i$ 是 distance-conditioned static gate（只看距离，不看 anatomy），$A_{c, i}$ 是 anatomy-conditioned dynamic weight（每 voxel 独立学习）。

**注意：** 早期版本对 $N$ 个邻居取 uniform mean（$A_{c, i} \equiv 1/N$）。Attention 改造后 mean 改为 weighted sum；当 $A$ 在初始化时近似均匀（softmax 后 $\approx 1/N_{\text{total}}$）时，公式自动退化为 mean —— **warm-start 隐含成立，无需 freeze attention**。

#### Step 4. 静态线性投影 → 输出通道

$$
y_c \thickspace =\thickspace  W_{\text{proj}}\thinspace  h_c \thinspace +\thinspace  b \thickspace \in\thickspace  \mathbb{R}^{C_{\text{out}}}
$$

#### Separable ECC 设计

原始 dense ECC 让 MLP 输出 $C_{\text{in}} \cdot C_{\text{out}}$ 维 dynamic weight matrix。本实现拆为「dynamic gate $g_i \in \mathbb{R}^{C_{\text{in}}}$ + static projection $W_{\text{proj}} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$」：

| 量 | Dense ECC | Separable ECC | 比值 |
|---|---|---|---|
| MLP 输出维度 | $C_{\text{in}} \cdot C_{\text{out}}$ | $C_{\text{in}}$ | $1 / C_{\text{out}}$ |
| Dynamic-weight HBM 读写 | $O(N \cdot C_{\text{in}} \cdot C_{\text{out}})$ | $O(N \cdot C_{\text{in}})$ | $1 / C_{\text{out}}$ |

在最深 encoder stage（$C = 512$）下 HBM 流量减少 512×。

Source: `src/models.py:62-117`（ECC 接受 optional `attention_weights`；weighted sum 在 `:115`）。

### 5.4 完整 non-local pipeline（5D tensor 实现）

#### Step 1. Replicate padding

$$
x \thickspace \to\thickspace  x_{\text{pad}} \in \mathbb{R}^{B \times C \times (D + 2 p_z') \times (H + 2 p_{xy}') \times (W + 2 p_{xy}')}
$$

其中 $p_z' = K_z // 2,\thickspace  p_{xy}' = K_{xy} // 2$，pad mode = `replicate`（在 encoder 深层 spatial 尺寸 $< K_{xy}$ 时仍可用）。

#### Step 2. 收集 $N_{\text{total}}$ 个 shifted view

$$
F^{(i)}_{c} \thickspace =\thickspace  x_{\text{pad}}\bigl[\thinspace :,\thinspace  :,\thinspace  p_z' + dz_i : p_z' + dz_i + D,\thinspace  p_{xy}' + dy_i : p_{xy}' + dy_i + H,\thinspace  p_{xy}' + dx_i : p_{xy}' + dx_i + W\thinspace \bigr]
$$

stack 成 $\mathbb{R}^{B \times C \times D \times H \times W \times N_{\text{total}}}$，再 permute + reshape 到 $\mathbb{R}^{B \times (D \cdot H \cdot W) \times N_{\text{total}} \times C}$。

#### Step 3. 计算 per-voxel attention

$$
A \thickspace =\thickspace  \mathrm{AdaptiveAttentionHead}(x) \thickspace \in\thickspace  \mathbb{R}^{B \times N_{\text{total}} \times D \times H \times W}
$$

reshape 到 $\mathbb{R}^{B \times (D \cdot H \cdot W) \times N_{\text{total}} \times 1}$，与邻居张量广播相乘（§5.3 Step 3）。

#### Step 4. ECC + BN + activation

$$
z \thickspace =\thickspace  \mathrm{LeakyReLU}_{0.1}\negthinspace \bigl(\mathrm{BN}_{3D}(\mathrm{ECC}(F, d, A))\bigr) \thickspace \in\thickspace  \mathbb{R}^{B \times C_{\text{out}} \times D \times H \times W}
$$

Source: `src/models.py:300-348`

### 5.5 z-bias score（visualization metric）

为量化 "attention 是否真的偏 z 方向"，定义：

$$
\boxed{\thickspace 
\rho_{\text{z-bias}}(c) \thickspace =\thickspace  \frac{\displaystyle\sum_{i=1}^{N_{\text{total}}} A_{c, i}\thinspace  |dz_{p, i}|}
                                {\displaystyle\sum_{i=1}^{N_{\text{total}}} A_{c, i}\thinspace  |dxy_{p, i}|}
\thickspace \in\thickspace  \mathbb{R}_{\geq 0}
\thickspace }
$$

其中

$$
|dz_{p, i}| \thickspace =\thickspace  |dz_i \cdot p_z|,\qquad |dxy_{p, i}| \thickspace =\thickspace  \sqrt{(dy_i \cdot p_y)^2 + (dx_i \cdot p_x)^2} \quad [\text{mm}]
$$

| $\rho_{\text{z-bias}}$ | 解释 | 预期 anatomy |
|---|---|---|
| $> 1$ | Attention 偏 z 方向 | Vessel-like（aorta、IVC、脊髓）|
| $\approx 1$ | Isotropic | Liver、kidney parenchyma |
| $< 1$ | Attention 偏 in-plane | 平面骨皮质、肺纹理 |

完整 numerical bounds 与 visualization 流程见 [xyz_penalty_formulas](xyz_penalty_formulas.md) §8。

### 5.6 完整链路与不变量

```
X (B, C_in, D, H, W)
   │
   ├──> AdaptiveAttentionHead (1×1×1 Conv3D MLP)
   │       └──> A (B, N_total, D, H, W) softmax over N_total
   │
   ├──> replicate pad + gather N_total shifted views
   │       └──> F (B, D·H·W, N_total, C_in)
   │
   ├──> d_raw → normalize → d̃ → MLP_edge → g_i (per neighbor, per channel)
   │
   ├──> h_c = Σ_i A_{c,i} · (g_i ⊙ f_{q_i})            [weighted sum]
   │       └──> 退化为 mean 当 A 初始化均匀
   │
   ├──> y_c = W_proj · h_c + b
   │
   └──> z_c = LeakyReLU(BN_3D(y_c))
```

**不变量：**
1. $A_{c, i} \geq 0,\thickspace  \sum_i A_{c, i} = 1$（softmax）
2. 候选池由 isotropic $d_{\text{raw}}$ 排序确定，全 stage 一致；offset list 不随训练改变
3. Attention head receptive field = 1 voxel（1×1×1 conv）
4. 每 LNFA stage 独立学一个 attention head，weight 不共享

Source: `src/models.py:300-348`（forward 链路）

------------------------------------------------------------------------

## 6. LNFA Block：local + non-local fusion

每个 multi-scale path 用同一个 LNFA block 把局部 2D 卷积与 3D non-local 融合。

### 6.1 Local 分支

$$
L \thickspace =\thickspace  \mathrm{LeakyReLU}\negthinspace \bigl(\mathrm{BN}_{2D}(\mathrm{Conv2d}_{k=3,\thinspace  p=1}(x_{\text{fold}}))\bigr)
$$

`x_fold` 是把 $D$ 折进 batch 的 4D 形态（每 slice 独立 2D 卷积）。

### 6.2 Non-local 分支

$$
NL \thickspace =\thickspace  \mathrm{NonLocalFeatureExtractor}(x) \quad (\text{见 §5})
$$

### 6.3 融合 + residual

$$
F \thickspace =\thickspace  \mathrm{LeakyReLU}\negthinspace \bigl(\mathrm{BN}_{2D}(\mathrm{Conv}_{1\times 1}([L\thinspace ;\thinspace  NL]))\bigr)
$$

$$
\text{out} \thickspace =\thickspace  F \thinspace +\thinspace  \begin{cases} x & C_{\text{in}} = C_{\text{out}} \\ W_s\thinspace  x & C_{\text{in}} \neq C_{\text{out}} \end{cases}
$$

$W_s = \mathrm{Conv2d}_{1\times 1}$（shortcut projection）。

Source: `src/models.py:354-419`

------------------------------------------------------------------------

## 7. Decoder + skip connection

每个 decoder stage：

$$
\tilde x \thickspace =\thickspace  \mathrm{Conv2d}_{k=3,\thinspace  p=1}\negthinspace \bigl(\mathrm{Upsample}_{\thinspace 2\times,\thinspace \text{bilinear}}(x)\bigr)
$$

(z 维不上采样，paper-faithful；non-local 已经把 cross-slice 信息塞进 encoder skip)

In-plane 大小匹配（处理奇数尺寸）+ skip concat：

$$
x' \thickspace =\thickspace  \mathrm{ZeroPad}_{H, W}(\tilde x) \thickspace \oplus_{\text{C}}\thickspace  \text{skip}
$$

2× Conv2d block：

$$
\text{out} \thickspace =\thickspace  \bigl(\thinspace \mathrm{LeakyReLU} \circ \mathrm{BN} \circ \mathrm{Conv2d}_{3 \times 3}\thinspace \bigr)^{\negthinspace 2}(x')
$$

**Bilinear + 3×3 vs ConvTranspose(2×2, s=2) 选择：** 后者会在 sub-voxel 引入 checkerboard artifact（Odena 2016）—— DECT material map 对 high-frequency 假象敏感（iodine vessel 易被 checkerboard 噪声淹没），故改 bilinear。代价是 checkpoint 不兼容（kernel size 不同）。

Source: `src/models.py:544-596`

------------------------------------------------------------------------

## 8. Final activation：Softplus（非负性）

最末 1×1 conv 投到 $k = 3$ 个 material channel：

$$
z \thickspace =\thickspace  W_{\text{final}} \cdot \text{feat} + b \thickspace \in\thickspace  \mathbb{R}^{B \times 3 \times D \times H \times W}
$$

Softplus 激活：

$$
\hat Y \thickspace =\thickspace  \mathrm{Softplus}_\beta (z) \thickspace =\thickspace  \frac{1}{\beta}\thinspace  \log\negthinspace \bigl(1 + e^{\beta z}\bigr)
$$

config 默认 $\beta = 1.0$。

### 8.1 为何 Softplus 而非 ReLU

| 性质 | ReLU | Softplus |
|---|---|---|
| Non-negative output | ✓ | ✓（asymptotic to 0） |
| Gradient for $z < 0$ | 0（dead）| $\sigma(\beta z) > 0$ |
| Smooth | × | ✓ |

iodine channel 在 $\sim 99\%$ voxel 上 GT 为 0，network 容易把对应 $z$ 推到大负值。ReLU 在那里 gradient = 0，模型再也回不来；Softplus 保留 $\sigma(\beta z)$ 量级的 gradient，必要时仍可 push back to 0+。

Source: `src/models.py:710-713, 727-730`

------------------------------------------------------------------------

## 9. Loss formulation（hybrid）

总体形式（air-mask 项已移除）：

$$
\boxed{\thickspace 
L \thickspace =\thickspace  \lambda_0\thinspace  L_1^{\text{total}} \thickspace +\thickspace  \lambda_1\thinspace  L_{\text{perc}} \thickspace +\thickspace  \lambda_2\thinspace  \mathrm{TV}^{\text{total}}
\thickspace }
$$

当前 config 权重：$\lambda_0 = 1.0,\thickspace  \lambda_1 = 0.054,\thickspace  \lambda_2 = 1.16$。各项设计目标在 loss balance 中分别占 50% / 30% / 20%（来自 sweep02 dry-run epoch 4 测量校准）。

### 9.1 Per-material L1（+ iodine reweighting + water L2）

Per-channel L1：

$$
L_1(M) \thickspace =\thickspace  \frac{1}{|\Omega|} \sum_{v \in \Omega} \bigl|\hat M_v - M_v\bigr|,\quad M \in \lbraceW, Ca, I\rbrace
$$

$\Omega$ = 当前 patch 的所有 voxel。

$$
L_1^{\text{total}} \thickspace =\thickspace  L_1(W) \thinspace +\thinspace  L_1(Ca) \thinspace +\thinspace  w_I\thinspace  L_1(I) \thinspace +\thinspace  \alpha_W\thinspace  L_2(W)
$$

其中

$$
L_2(W) \thickspace =\thickspace  \frac{1}{|\Omega|} \sum_{v} (\hat W_v - W_v)^2
$$

$w_I = $ `iodine_weight`，$\alpha_W = $ `alpha_water_l2`。当前 config：$w_I = 1.0,\thickspace  \alpha_W = 1.0$。

**Motivation：** water $v_{\max} = 1.2$、calcium $v_{\max} = 0.13$、iodine $v_{\max} = 3 \times 10^{-4}$，量级差三个数量级。直接 sum L1 时 iodine 信号被淹没；$w_I$ 提供 channel reweighting；$\alpha_W L_2(W)$ 抑制 water 大残差（soft tissue 是占据 voxel 数最多的 channel）。

Source: `src/losses.py:446-453`

### 9.2 2D Total Variation

Per-channel 2D TV（in-plane only，paper Eq. 5；z 方向用 non-local 解决）：

$$
\mathrm{TV}(M) \thickspace =\thickspace  \bigl\langle \thinspace \bigl|\partial_y M\bigr| \thinspace \bigr\rangle_{\Omega} \thinspace +\thinspace  \bigl\langle \thinspace \bigl|\partial_x M\bigr| \thinspace \bigr\rangle_{\Omega}
$$

其中 forward difference $\partial_y M_{ijk} = M_{i,j+1,k} - M_{i,j,k}$。

Paper 式 blended TV：

$$
\mathrm{TV}_M \thickspace =\thickspace  \lambda\thinspace  \mathrm{TV}(\hat M) \thinspace +\thinspace  (1 - \lambda)\thinspace  \mathrm{TV}(\hat M - M),\quad \lambda = 0.5
$$

第一项促 prediction 平滑，第二项促 residual 平滑（残差应是 noise，noise 不该有 spatial structure）。

Water-residual grad-L2 augmentation（可选 sweep knob）：

$$
L_2^{\nabla}(W) \thickspace =\thickspace  \bigl\langle (\partial_y (\hat W - W))^2 \bigr\rangle \thinspace +\thinspace  \bigl\langle (\partial_x (\hat W - W))^2 \bigr\rangle
$$

总 TV：

$$
\mathrm{TV}^{\text{total}} \thickspace =\thickspace  \mathrm{TV}_W \thinspace +\thinspace  \mathrm{TV}_{Ca} \thinspace +\thinspace  w_I\thinspace  \mathrm{TV}_I \thinspace +\thinspace  \beta_W\thinspace  L_2^{\nabla}(W)
$$

$\beta_W = $ `beta_water_tv_l2`。**当前 config：$\beta_W = 0$**（项关闭，保留 knob 以备 sweep）。

Source: `src/losses.py:57-80, 96-107, 456-467`

### 9.3 Per-material LPIPS

**Per-channel vmax 归一化（必要性）：**

$$
\tilde M_v \thickspace =\thickspace  2 \cdot \mathrm{clamp}\negthinspace \bigl(M_v / v_{\max, M},\thinspace  0,\thinspace  1\bigr) - 1 \thickspace \in\thickspace  [-1, 1]
$$

vmax = paper 显示窗：$v_{\max, W} = 1.2,\thickspace  v_{\max, Ca} = 0.13,\thickspace  v_{\max, I} = 3 \times 10^{-4}$。

若不归一化（直接喂原始浓度给 AlexNet），iodine 因 $v_{\max} = 3 \times 10^{-4}$ 会被 clamp 到几乎恒 $-1$，AlexNet 看不到 iodine signal，perceptual loss 失效。归一化后每个 channel 都铺满 $[-1, 1]$。

**Slice-based 计算：** 每个 volume 沿 $z$ 等间距采样 $n_s = 8$ slice，单 slice 走 AlexNet（pretrained on ImageNet，参数 frozen），feature distance 在 5 个 stage 加权（learned linear weights，by Zhang et al. 2018）。

**Per-material 拆分：** 把 3 个 material channel 各自当 grayscale slice 走 AlexNet（单 channel replicate 到 RGB），得到 3 个独立 LPIPS scalar：

$$
L_{\text{LPIPS}}(M) \thickspace =\thickspace  \frac{1}{n_s} \sum_{s = 1}^{n_s} \bigl\langle \mathrm{LPIPS}_{\text{AlexNet}}(\tilde M^{(s)}_{\hat{}},\thinspace  \tilde M^{(s)})\bigr\rangle
$$

Weighted sum：

$$
L_{\text{perc}} \thickspace =\thickspace  w_W^{\text{perc}}\thinspace  L_{\text{LPIPS}}(W) \thinspace +\thinspace  w_{Ca}^{\text{perc}}\thinspace  L_{\text{LPIPS}}(Ca) \thinspace +\thinspace  w_I^{\text{perc}}\thinspace  L_{\text{LPIPS}}(I)
$$

当前 config: $w_W^{\text{perc}} = 1.0,\thickspace  w_{Ca}^{\text{perc}} = 1.0,\thickspace  w_I^{\text{perc}} = 5.0$。$w_I^{\text{perc}} = 5$ 用于压 bone-iodine false positive（iodine 模型容易在 bone 形态区域 false positive，per-material perc 加大对 iodine "形似"的惩罚）。

Source: `src/losses.py:252-315, 471-479`

### 9.4 Total

$$
\boxed{\thickspace 
L \thickspace =\thickspace  \underbrace{\lambda_0\thinspace  \bigl[L_1(W) + L_1(Ca) + w_I L_1(I) + \alpha_W L_2(W)\bigr]}_{\lambda_0 L_1^{\text{total}}}
\thinspace +\thinspace 
\underbrace{\lambda_1\thinspace  \bigl[w_W^{\text{perc}} L_{\text{LPIPS}}(W) + w_{Ca}^{\text{perc}} L_{\text{LPIPS}}(Ca) + w_I^{\text{perc}} L_{\text{LPIPS}}(I)\bigr]}_{\lambda_1 L_{\text{perc}}}
\thinspace +\thinspace 
\underbrace{\lambda_2\thinspace  \bigl[\mathrm{TV}_W + \mathrm{TV}_{Ca} + w_I \mathrm{TV}_I + \beta_W L_2^{\nabla}(W)\bigr]}_{\lambda_2 \mathrm{TV}^{\text{total}}}
\thickspace }
$$

Source: `src/losses.py:482-484`

------------------------------------------------------------------------

## 10. 当前 config 参数（`configs/5.3_sweep02_t2t3.yaml`）

| 类别 | 参数 | 值 | 单位 / 说明 |
|---|---|---|---|
| **Data** | `num_energy_bins` | 2 | $m$ |
|  | `num_materials` | 3 | $k$ |
|  | `patch_size` | (11, 128, 128) | (D, H, W) voxel |
|  | `voxel_pitch` | (0.2, 0.625, 0.625) | mm / voxel |
|  | `use_volume_fraction` | False | 训 mass density |
|  | `pure_density` | (1.0, 3.18, 4.93) | g/cm³ |
|  | `patches_per_volume` | 200 | train |
|  | `val_patches_per_volume` | 64 | val |
|  | `augment` | True | 3-axis flip |
| **Model** | `encoder_channels` | (32, 64, 128, 256, 512) | 5 stage |
|  | `decoder_channels` | (256, 128, 64, 32) | 4 stage |
|  | `search_window_xy` | 9 | voxel |
|  | `search_window_z` | 11 | voxel |
|  | **`adaptive_attention`** | **True** | **per-voxel softmax 启用** |
|  | **`num_total_neighbors`** | **30** | $N_{\text{total}}$ |
|  | **`attention_hidden_dim`** | **32** | $h$ |
|  | `num_neighbors` | 20 | legacy，`adaptive_attention=true` 时忽略 |
|  | `alpha_z` | 1.0 | legacy，`adaptive_attention=true` 时忽略 |
|  | `beta_xy` | 1.5 | legacy，`adaptive_attention=true` 时忽略 |
|  | `ecc_hidden_dim` | 64 | MLP_edge 隐层 |
|  | `normalize_dist` | True | $d \to d / \max d$ |
|  | `lnfa_min_stage` | 2 | encoder 0/1 不开 LNFA |
|  | `softplus_beta` | 1.0 | output activation |
| **Loss** | `perc_type` | `lpips_alex` | AlexNet + learned weights |
|  | `per_material_perc` | True | 拆 3 个 LPIPS |
|  | `perc_water_weight` | 1.0 | $w_W^{\text{perc}}$ |
|  | `perc_calcium_weight` | 1.0 | $w_{Ca}^{\text{perc}}$ |
|  | `perc_iodine_weight` | 5.0 | $w_I^{\text{perc}}$ |
|  | `lambda_0` | 1.0 | L1 |
|  | `lambda_1` | 0.054 | perc |
|  | `lambda_2` | 1.16 | TV |
|  | `tv_lambda` | 0.5 | $\lambda$ in blended TV |
|  | `num_sample_slices` | 8 | $n_s$ |
|  | `alpha_water_l2` | 1.0 | $\alpha_W$ |
|  | `beta_water_tv_l2` | **0.0** | $\beta_W$（关）|
|  | `iodine_weight` | 1.0 | $w_I$ |
|  | `per_material_vmax` | (1.2, 0.13, 3e-4) | LPIPS 归一化 |
| **Training** | `batch_size` | 1 | per rank |
|  | `learning_rate` | $1 \times 10^{-4}$ | Adam |
|  | `num_epochs` | 100 | |
|  | `lr_decay_gamma` | 0.99 | ExponentialLR |
|  | `early_stop_patience` | 15 | val rounds |
|  | `amp_dtype` | bf16 | RTX 4090 |
|  | `memory_fraction` | 0.5 | per process GPU cap |

**关键变化（vs 前一版 5.3_sweep02.yaml）：**
- `adaptive_attention: true` 启用，$N$ 从 20 升至 30，候选池强制 isotropic
- `beta_water_tv_l2` 由 1.0 → 0.0
- 移除 `lambda_air` / `air_threshold`（loss 不再有 air-mask water suppression）

------------------------------------------------------------------------

## 11. 数据流图

```
  X ∈ ℝ^(B,2,11,128,128)    [DECT input: μ(E1), μ(E2)]
        │
        ├──> Encoder stage 0   (3 paths k=3/5/7, no LNFA)        C=32
        │        ↓ MaxPool2d(2)                                  (H,W)→(64,64)
        ├──> Encoder stage 1   (no LNFA)                         C=64
        │        ↓ MaxPool2d(2)                                  (32,32)
        ├──> Encoder stage 2   (+ LNFA + Adaptive Attention)     C=128
        │        ↓ MaxPool2d(2)                                  (16,16)
        ├──> Encoder stage 3   (+ LNFA + Adaptive Attention)     C=256
        │        ↓ MaxPool2d(2)                                  (8,8)
        └──> Encoder stage 4   (+ LNFA + Adaptive Attention)     C=512
                                                                 (8,8)
                 │
                 ↓ Decoder (mirrored, bilinear up + skip-concat)
                 │
        ┌──> Decoder stage 3   skip ← E3                         C=256
        ┌──> Decoder stage 2   skip ← E2                         C=128
        ┌──> Decoder stage 1   skip ← E1                         C=64
        └──> Decoder stage 0   skip ← E0                         C=32
                 │
                 ↓ Conv2d(1×1) → 3 channels
                 ↓ Softplus(β=1)
                 ↓
  Ŷ ∈ ℝ^(B,3,11,128,128)    [(ρ_W, ρ_Ca, ρ_I) per voxel]


  LNFA(L≥2) 内部展开（每 stage 共 3 path × 1 LNFA = 3 个 attention head）：

  x (B, C, D, H, W)
      │
      ├──> [Local] Conv2d_k3 → BN → LeakyReLU
      │
      ├──> [Non-local]
      │       ├── AdaptiveAttentionHead (1×1×1 Conv3D × 2 + softmax)
      │       │       └──> A (B, N_total=30, D, H, W),  Σ_i A_{c,i} = 1
      │       ├── candidate pool: top-30 by isotropic d_raw (precomputed)
      │       ├── d̃_i ← d_raw / max d_raw
      │       ├── g_i ← MLP_edge(d̃_i) ∈ ℝ^{C_in}
      │       ├── h_c ← Σ_i A_{c,i} · (g_i ⊙ f_{q_i})              [weighted sum]
      │       ├── y_c ← W_proj · h_c + b
      │       └── BN_3D → LeakyReLU
      │
      └──> Fuse: Conv1×1([Local; Non-local]) → BN → LeakyReLU + residual
```

------------------------------------------------------------------------

## 相关笔记

- [xyz_penalty_formulas](xyz_penalty_formulas.md) —— Adaptive per-voxel attention 的完整推导、候选池设计、z-bias score、训练动力学
- `[workflow] CSA_GECU net_pipeline` —— 完整 code execution map（数据生成 → 训练 → 评估 → MCCV）

> 当前 H/SE 接口说明：本文保留历史实验和内部输出字段名称。使用自能任务时必须设置 `setup.training_target: self_energy`，并使用新图键 `SEon/SEoff`（联合模型为 `SEon_real/SEoff_real`、`SEon_imag/SEoff_imag`）；`Hon/Hoff` 只表示静态哈密顿量。当前可运行入口见 `config_examples/benchmarks/` 与 `docs/REPRODUCIBILITY.md`。历史机器路径不作为复现要求。

# HamGNN 归一化损失 + 频率加权工作流说明（中文详细版）

本文档是 `README_rescale_norm.md` 的继续补充，重点说明在后续 H2O imag 实验中总结出来的一套**更实用的训练配方**，并结合已经完成的实验结果，解释每一项修改的作用、适用范围、局限性，以及为什么后续还需要继续沿着“频率相关结构约束”的方向修改。

本文档对应的核心思路是：

1. 主损失始终放在最终物理量 `hamiltonian` 上
2. 归一化 spherical losses 只作为辅助损失（auxiliary losses）
3. 可选地通过 `freq_index` 对不同频率样本加权
4. 所有开关都从 YAML 控制，便于做干净的 ablation（消融对比）
5. 结合近期结果看，当前方案虽然比最原始版本更稳，但仍然没有完全解决谱函数对 imag 自能低频误差和频率方向不平滑的高敏感性，因此后续还需要继续引入更贴近物理目标的损失项

---

## 1. 为什么旧的 README 还不够

`README_rescale_norm.md` 已经较完整地解释了以下问题：

- 为什么 E3 归一化应该插在 spherical-component 输出之后、矩阵 merge 之前
- 为什么 `L = 0` 通道可以使用 shift + scale，而 `L > 0` 通道原则上只使用 scale
- 为什么 `add_H0: false` 时必须使用自己专门对应的 stats 文件

但是，旧文档还没有把后续实验中真正形成的“实战训练配方”完全说清楚，尤其是以下几点：

- 不要只用纯归一化 spherical loss 单独训练
- `hamiltonian` 必须保留为主监督目标
- 归一化 spherical losses 适合作为辅助项，而不是取代最终物理目标
- 如果确实更关心低频点，可以尝试基于 `freq_index` 做频率加权
- 上述每一项都应该能通过 YAML 独立开关，便于清晰比较不同策略的贡献

因此，本文档的目的，是把这部分“后期实验总结出的训练经验”系统化写下来。

---

## 2. 推荐的目标函数形式

推荐的总损失写成：

```math
\mathcal L
=
\lambda_{\mathrm{main}} \mathcal L_{\mathrm{ham}}
+
\lambda_{\mathrm{on}} \mathcal L_{\mathrm{on,norm}}
+
\lambda_{\mathrm{off}} \mathcal L_{\mathrm{off,norm}}.
```

其中：

```math
\mathcal L_{\mathrm{ham}}
=
\ell\!\left(
H_{\mathrm{pred}},
H_{\mathrm{target}}
\right),
```

```math
\mathcal L_{\mathrm{on,norm}}
=
\ell_{\mathrm{irrep}}\!\left(
c_{\mathrm{on,pred}}^{\mathrm{norm}},
c_{\mathrm{on,target}}^{\mathrm{norm}}
\right),
```

```math
\mathcal L_{\mathrm{off,norm}}
=
\ell_{\mathrm{irrep}}\!\left(
c_{\mathrm{off,pred}}^{\mathrm{norm}},
c_{\mathrm{off,target}}^{\mathrm{norm}}
\right).
```

这里的思想非常关键：

- `hamiltonian` 主损失用于保证模型始终对齐到最终物理矩阵目标
- 归一化 spherical 辅助损失用于改善不同 irrep 通道之间的数值平衡，避免大分量通道完全主导训练
- 归一化辅助项的角色是“帮助优化”“帮助稳定训练”，而不是替代最终物理目标

### 2.1 这一修改的直接效果

在实践上，这种“主损失 + 辅助损失”的组合通常带来三类效果：

1. 训练更稳定
2. 大小量级差异很大的通道更容易同时学到
3. 比起只盯 AO 矩阵平均误差，更不容易出现某些分量完全失控的情况

### 2.2 为什么不能只用 pure normalized spherical loss

如果只优化归一化 spherical components，那么模型学到的是“中间表征层面”的一致性，而不是最终真正关心的 `hamiltonian` 或谱函数。

从实验角度看，归一化 spherical loss 的确能改善某些中间量，但如果它脱离了最终物理目标，模型可能会在：

- AO 矩阵空间看似较好
- spherical 分量空间看似平衡
- 但最终 KS 对角自能、低频点、Pade 延拓后的实频行为仍然不理想

所以，主损失必须留在最终物理矩阵上。

---

## 3. 关于 frequency weighting（频率加权）

如果低频质量比高频质量更重要，则可以定义加权平均损失：

```math
\mathcal L_{\mathrm{weighted}}
=
\frac{
\sum_n w(\omega_n)\,\ell_n
}{
\sum_n w(\omega_n)
}.
```

其中：

- \(n\) 是图样本索引
- \(\omega_n\) 是该样本对应的频率点
- \(w(\omega_n)\) 是给该频率分配的权重

当前数据集中，图本身已经携带了 `freq_index`，因此代码侧只需要通过 YAML 提供一个频率权重表：

```math
w_n = W[\mathrm{freq\_index}_n].
```

对于 batch 中拼接后的张量，HamGNN 内部会把 graph-level 的权重自动扩展成 row-level 权重：

- onsite spherical rows：按 `node_counts` 重复
- offsite spherical rows：按每个 graph 的边数重复
- 合并后的 `hamiltonian` rows：按 `node_counts + edge_counts` 重复

因此用户不需要另外准备一份逐行权重文件。

### 3.1 这一修改的预期效果

理论上，frequency weighting 的作用是：

- 让训练时更关注某些频段
- 如果谱函数主要受低频 Matsubara 点控制，那么可以更偏向低频点
- 适合做“频率重要性”的消融分析

### 3.2 这一修改的局限性

结合后续 H2O imag 实验，需要特别强调：

- frequency weighting 不是天然一定会变好
- 如果低频点本身数值更小、更敏感，那么过强加权可能反而放大相对误差问题
- 当前实验中，单纯把低频权重拉高，并没有自动带来更好的谱函数结果

也就是说，frequency weighting 更适合被看成一个**可选实验工具**，而不是默认总是更优的通用方案。

### 3.3 为什么下一步不能只停留在 frequency weighting

后续实验已经说明，仅仅通过“给低频更大权重”还不够，因为谱函数真正敏感的不只是低频数值大小，还包括：

- KS 对角通道是否准确
- 相邻频点是否一致
- 自能关于频率的曲线是否平滑
- Pade 延拓前是否已经存在锯齿/抖动

因此，frequency weighting 最多是第一步，不能替代后续更物理、更结构化的频率方向损失设计。

---

## 4. 新增 YAML 开关

现在 `losses_metrics.losses` 和 `losses_metrics.metrics` 中的每一项，都支持以下字段：

- `enabled`
- `use_frequency_weights`
- `frequency_weights`

这三项改动的目标，是让所有相关策略都可以在配置文件层面直接切换，从而保证消融实验清晰可复现。

### 4.1 `enabled`

```yaml
enabled: true
```

如果为 `false`，对应的 loss 或 metric 项会在配置解析时直接移除。

这样就可以直接在 YAML 中做以下消融：

- 只保留 Hamiltonian 主损失
- 开启/关闭 onsite auxiliary normalized loss
- 开启/关闭 offsite auxiliary normalized loss
- 开启/关闭相应的验证指标

#### 这一修改的效果

- 不用再改代码来做开关
- 不同训练方案之间更容易保持“除了一个开关外其他都相同”
- 更适合系统化比较结果

#### 为什么这一步必要

如果每次实验都去手动改 Python 代码，很容易引入隐藏差异，导致最后难以判断究竟是哪一项修改真正起作用。把开关放进 YAML 是为了避免这种混乱。

### 4.2 `use_frequency_weights`

```yaml
use_frequency_weights: true
frequency_weights: [4.0, 3.0, 2.0, 1.0]
```

如果为 `true`，配置解析器会自动把 metric 名字转换为加权版本：

```text
mae        -> weighted_mae
mse        -> weighted_mse
irrep_mse  -> weighted_irrep_mse
irrep_rmse -> weighted_irrep_rmse
```

如果为 `false`，则自动回退到普通不加权版本。

这意味着可以在保持 YAML 结构几乎不变的前提下，只改一个布尔量来进行对比。

#### 这一修改的效果

- 加权与不加权配置保持统一风格
- 易于做严格对照实验
- 避免手工写很多重复配置文件

#### 为什么这一步必要

因为如果加权版和非加权版使用完全不同的 loss 名或不同的配置结构，那么比较实验时很容易因为格式不同、配置复制错误而出现不可控差异。

---

## 5. 推荐的 YAML 模板

下面给出目前推荐的一版模板：

```yaml
output_nets:
  output_module: HamGNN_out
  HamGNN_out:
    add_H0: false
    normalize_hamiltonian: true
    hamiltonian_stats_path: /path/to/hamiltonian_e3_stats_imag_addH0_false.pt

losses_metrics:
  losses:
    - enabled: true
      metric: mae
      prediction: hamiltonian
      target: hamiltonian
      loss_weight: 1.0
      use_frequency_weights: true
      frequency_weights: [4.0, 3.0, 2.0, 1.0]

    - enabled: true
      metric: irrep_mse
      prediction: onsite_hamiltonian_spherical_norm
      target: onsite_hamiltonian_spherical_norm_target
      loss_weight: 0.10
      use_frequency_weights: true
      frequency_weights: [4.0, 3.0, 2.0, 1.0]

    - enabled: true
      metric: irrep_mse
      prediction: offsite_hamiltonian_spherical_norm
      target: offsite_hamiltonian_spherical_norm_target
      loss_weight: 0.10
      use_frequency_weights: true
      frequency_weights: [4.0, 3.0, 2.0, 1.0]

  metrics:
    - enabled: true
      metric: mae
      prediction: hamiltonian
      target: hamiltonian
      use_frequency_weights: false

    - enabled: true
      metric: irrep_mse
      prediction: onsite_hamiltonian_spherical_norm
      target: onsite_hamiltonian_spherical_norm_target
      use_frequency_weights: false

    - enabled: true
      metric: irrep_mse
      prediction: offsite_hamiltonian_spherical_norm
      target: offsite_hamiltonian_spherical_norm_target
      use_frequency_weights: false
```

### 5.1 这份模板的作用

这份模板本质上做了三件事：

1. 用 `hamiltonian` 保持最终物理目标约束
2. 用两个 normalized spherical auxiliary losses 改善数值平衡
3. 允许在训练时偏向低频点，同时在验证时仍保留普通不加权指标，避免评价口径被训练权重完全绑死

### 5.2 为什么验证指标建议先保留不加权版本

如果验证指标也完全改成加权版本，那么你在看结果时容易只知道“低频更好了”，却不知道整体是否反而退化。因此保留不加权 metric，可以帮助同时监控：

- 全局是否变差
- 某个局部频段是否变好

---

## 6. 典型消融组合

### 6.1 Pure baseline（纯基线）

```yaml
losses:
  - enabled: true
    metric: mae
    prediction: hamiltonian
    target: hamiltonian
    loss_weight: 1.0
    use_frequency_weights: false
```

#### 含义

这是最干净的基线：只优化最终 AO Hamiltonian 误差。

#### 优点

- 训练目标最直接
- 解释性最清楚
- 适合作为所有后续改动的参考基线

#### 局限性

它不会主动约束不同 irrep 分量之间的平衡，也不会直接约束频率方向结构，因此容易出现：

- 全局平均误差还不错
- 但某些关键通道、关键频点依然不稳定
- 最终谱函数对少数错误非常敏感

### 6.2 Main + auxiliary normalized losses

```yaml
losses:
  - enabled: true
    metric: mae
    prediction: hamiltonian
    target: hamiltonian
    loss_weight: 1.0
    use_frequency_weights: false

  - enabled: true
    metric: irrep_mse
    prediction: onsite_hamiltonian_spherical_norm
    target: onsite_hamiltonian_spherical_norm_target
    loss_weight: 0.10
    use_frequency_weights: false

  - enabled: true
    metric: irrep_mse
    prediction: offsite_hamiltonian_spherical_norm
    target: offsite_hamiltonian_spherical_norm_target
    loss_weight: 0.10
    use_frequency_weights: false
```

#### 含义

这是“主损失 + 通用辅助损失（generic auxiliary losses）”的版本。

这里所谓 generic aux，是指：

- 它们约束的是中间表征层面的 normalized spherical components
- 它们不是直接针对最终谱函数最敏感的物理量设计的
- 它们能帮助训练更规整、更平衡，但不等价于直接优化 KS 对角自能或谱函数

#### 预期效果

- 通常会比纯 baseline 更稳
- 更不容易出现完全失控的分量
- 对某些假尖峰问题有抑制作用

#### 局限性

它仍然不是直接针对“谱函数最敏感误差来源”的损失，所以即便比 pure baseline 稳，仍可能出现：

- KS 对角低频自能误差偏大
- 相邻频点不一致
- Pade 延拓后仍有放大

### 6.3 Main + auxiliary normalized losses + frequency weighting

```yaml
losses:
  - enabled: true
    metric: mae
    prediction: hamiltonian
    target: hamiltonian
    loss_weight: 1.0
    use_frequency_weights: true
    frequency_weights: [4.0, 3.0, 2.0, 1.0]

  - enabled: true
    metric: irrep_mse
    prediction: onsite_hamiltonian_spherical_norm
    target: onsite_hamiltonian_spherical_norm_target
    loss_weight: 0.10
    use_frequency_weights: true
    frequency_weights: [4.0, 3.0, 2.0, 1.0]

  - enabled: true
    metric: irrep_mse
    prediction: offsite_hamiltonian_spherical_norm
    target: offsite_hamiltonian_spherical_norm_target
    loss_weight: 0.10
    use_frequency_weights: true
    frequency_weights: [4.0, 3.0, 2.0, 1.0]
```

#### 含义

这是在上一版基础上再加入频率偏置。

#### 理论目标

- 进一步强调低频区域
- 希望更好地控制谱函数敏感区

#### 现实中要谨慎的原因

H2O imag 结果已经说明：

- 低频加权不是自动正收益
- 如果低频点本身更小、更敏感，过强加权可能让训练去过度追逐低频细小噪声
- 最终可能在频率轴上引入更坏的不一致性

因此，这一版适合做实验，但不应未经验证就默认当作最终推荐配置。

---

## 7. `add_H0: false` 的特别说明

对当前最常见的 `add_H0: false` 情况，normalized auxiliary targets 只有在以下条件都满足时才有意义：

1. `normalize_hamiltonian: true`
2. `hamiltonian_stats_path` 必须来自 `add_H0: false` 对应的数据定义
3. forward 路径中生成 normalized target 的 stats 文件，必须与训练配置中完全一致

不能混用来自不同 target 定义的 stats。

否则：

```math
c^{\mathrm{norm}}
=
\frac{c^{\mathrm{phys}} - \mu}{s}
```

中的 \(\mu\) 与 \(s\) 就会不匹配，辅助损失将把模型拉向一个不一致的目标分布。

### 7.1 这一点为什么尤其重要

`add_H0: false` 改变的不是一个小细节，而是最终 Hamiltonian target 的定义本身。一旦 target 定义变了，统计量文件也必须随之重新生成，否则训练时的“标准化空间”与真实物理目标之间就不再一致。

---

## 8. 代码层面已经做过的修改

### 8.1 `HamGNN_v_2_1/utils/losses.py`

已新增：

- `weighted_mae`
- `weighted_mse`
- `weighted_irrep_mse`
- `weighted_irrep_rmse`

并支持：

- `enabled: false`
- 从 YAML 自动切换加权/不加权 metric

#### 这一修改的效果

- loss/metric 组合更灵活
- 同一套代码可以服务多种实验配置
- 便于直接做消融比较

### 8.2 `HamGNN_v_2_1/models/Model.py`

已修改为：

- 从 batch 中读取 `freq_index`
- 把 graph-level 权重映射到 row-level 权重
- 对 loss 与 validation metrics 使用一致的加权逻辑

#### 这一修改的效果

- 不需要用户手工准备逐行频率权重
- 各种输出（onsite/offsite/hamiltonian）都能自动对齐权重
- 降低用户配置成本

### 8.3 `HamGNN_v_2_1/config/config_parsing.py`

已修改为：

- 在默认 loss/metric 模板中暴露新字段
- 保持与普通非加权配置的向后兼容

#### 这一修改的效果

- 老配置仍可继续使用
- 新功能可逐步启用，不破坏已有流程

---

## 9. 结合当前实验的进一步认识

在实际的 H2O imag 训练对比中，目前已经看到一个很重要的事实：

- “全局 Hamiltonian MAE 看起来没有差太多”
- 并不等于“最终谱函数会接近”

原因在于谱函数最敏感的并不是 AO 矩阵空间上的平均误差，而是：

- KS 对角自能误差
- 低频 Matsubara 点误差
- 相邻频点之间是否平滑一致
- Pade 延拓前是否存在局部抖动

也就是说，当前这份 `README_loss_combo_freq_weight.md` 所描述的方案，已经比“最原始单一主损失训练”更进一步，但仍然主要停留在：

- 最终矩阵目标约束
- 中间层 generic aux 约束
- 频率重要性加权

它还没有直接约束“自能关于频率的曲线形状”。

---

## 10. 为什么下一步还要继续修改

根据最近的结果，下一步继续修改的原因主要有三条：

### 10.1 当前损失仍然没有直接对准谱函数最敏感的物理量

现在的主损失还是 AO 矩阵级别，辅助损失还是 normalized spherical components。它们虽然有帮助，但并没有直接限制：

- KS 对角通道
- 低频区域
- 频率方向不平滑带来的 Pade 风险

### 10.2 frequency weighting 解决不了“跨频率一致性”

frequency weighting 只是改变不同频点的重要性，并不会自动保证：

- 相邻频点的变化趋势正确
- 曲率正确
- 整条自能曲线形状合理

如果某些频点虽然 individually 误差不大，但彼此之间关系错了，那么 Pade 延拓时仍然可能被明显放大。

### 10.3 已有结果表明，更好的方案应该引入 frequency-structure loss

更进一步的方向，应考虑在后续版本中加入基于频率有限差分的损失，例如：

一阶差分约束：

```math
L_{\Delta \omega}
=
\frac{1}{N-1}
\sum_{k=1}^{N-1}
\left|
\big(\hat\Sigma_{k+1}-\hat\Sigma_k\big)
-
\big(\Sigma_{k+1}-\Sigma_k\big)
\right|
```

二阶差分约束：

```math
L_{\Delta^2 \omega}
=
\frac{1}{N-2}
\sum_{k=2}^{N-1}
\left|
\Delta^2 \hat\Sigma_k - \Delta^2 \Sigma_k
\right|
```

它们的意义不是单纯“让曲线更平”，而是让预测曲线在频率方向上的变化规律更接近真实目标曲线。

这正是当前 generic aux 和 frequency weighting 都还没有直接做到的部分。

---

## 11. 建议的后续实验顺序

为了让问题诊断更清晰，建议按下面顺序继续做实验：

1. 只用 Hamiltonian 主损失
2. 加入 normalized auxiliary losses
3. 只对 imag 试 frequency weighting
4. 调整 `loss_weight` 与 `frequency_weights`
5. 在此基础上，进一步尝试加入频率方向的一阶差分损失
6. 如果一阶差分有效，再尝试二阶差分/曲率损失
7. 最后再评估是否需要更进一步走向联合频率张量训练方案

这样做的好处是：

- 能够清楚分辨是哪一项改动真正有用
- 不会一次加入太多机制导致结果难解释
- 每一步都能和上一版形成严格可比的消融实验

---

## 12. 总结

到目前为止，这一版工作流的定位可以概括为：

- 用 `hamiltonian` 主损失维持最终物理目标
- 用 normalized spherical auxiliary losses 改善优化稳定性与通道平衡
- 用 `freq_index` 提供频率加权能力
- 用 YAML 开关保证所有实验都可干净比较

它已经比更早期的版本更系统、更实用，但从最近的 H2O imag 结果看，这还不是终点。

下一步继续修改的核心原因是：

- 谱函数真正敏感的是 KS 对角低频自能与频率方向结构
- generic aux 只能提供中间层帮助，不能完全替代更物理的约束
- frequency weighting 只能改变重要性，不能自动修正频率曲线形状

因此，后续更自然的方向是：

- 保留现有“主损失 + generic aux + YAML 开关”框架
- 在此基础上加入更贴近物理目标的 frequency-structure loss
- 最终让训练目标逐步更接近谱函数真正敏感的误差来源

---

## 13. 所有频率点的 onsite 对角元约束

本次修改把“只约束低频点对角元”的思路改成“对 batch 中出现的所有频率点都约束 onsite AO 矩阵对角元”。当前训练图数据没有把 KS 本征矢作为 batch 字段提供给模型，因此这里实现的是 AO/onsite block 的 diagonal loss，而不是严格的 KS-basis diagonal loss。

对当前常用的 `add_H0: false` imag 自能训练，推荐先在最优 baseline 上额外加入：

```yaml
losses_metrics:
  losses:
    - enabled: true
      metric: mae
      prediction: hamiltonian
      target: hamiltonian
      loss_weight: 27.211

    - enabled: true
      metric: matrix_diagonal_mae
      prediction: onsite_hamiltonian
      target: Hon
      matrix_size: 14
      loss_weight: 1.0
      use_frequency_weights: false
```

这里 `matrix_diagonal_mae` 会把形如 `[N, nao_max * nao_max]` 的 onsite block reshape 成 `[N, nao_max, nao_max]`，再取：

```math
L_{\mathrm{diag,all}}
=
\frac{1}{N_{\mathrm{sample}}}
\sum_{s,\omega}
\frac{1}{N_{\mathrm{diag}}}
\sum_i
\left|
\hat H^{(s)}_{ii}(\omega)
-
H^{(s)}_{ii}(\omega)
\right|.
```

其中：

- \(s\) 是结构编号
- \(\omega\) 是频率点编号
- \(i\) 是 onsite AO block 的对角元编号
- `use_frequency_weights: false` 表示不再只偏向低频，而是所有频率点按相同权重参与

如果以后确实把 KS eigenvectors 放进 graph batch，才可以进一步把 AO 矩阵先投影到 KS basis：

```math
\Sigma^{\mathrm{KS}}(\omega)
=
C^\dagger S \Sigma^{\mathrm{AO}}(\omega) S C,
```

再对 \(\operatorname{diag} \Sigma^{\mathrm{KS}}(\omega)\) 做同样的 all-frequency loss。

---

## 14. 新数据集加入 `ks_eigenvectors` 后的严格 KS-basis 对角元约束

现在新的 `graph_data.npz`、`graph_data_se_w_real.npz`、`graph_data_se_w_imag.npz` 已经把每个 graph 对应的 `ks_eigenvectors` 保存进 batch，因此可以把上一节的 AO onsite block diagonal 约束升级为真正的 KS-basis diagonal 约束。

这次程序中新增了两个 YAML 可选 metric：

- `ks_diagonal_mae`：不使用频率权重。
- `weighted_ks_diagonal_mae`：当 `use_frequency_weights: true` 时自动启用。

推荐在当前 FHI-aims 数据生成流程中使用默认投影：

```yaml
losses_metrics:
  losses:
    - enabled: true
      metric: mae
      prediction: hamiltonian
      target: hamiltonian
      loss_weight: 27.211

    - enabled: true
      metric: ks_diagonal_mae
      prediction: hamiltonian
      target: hamiltonian
      projection: aims_inverse
      kpoint_index: 0
      loss_weight: 1.0
      use_frequency_weights: false
```

这里 `ks_diagonal_mae` 做的事情是：

1. 对 batch 中每个 graph，把 `prediction: hamiltonian` 和 `target: hamiltonian` 从 HamGNN 的 onsite/offsite AO block 表示还原成完整 AO 矩阵。
2. 读取同一个 graph 中的 `ks_eigenvectors`。
3. 把 AO 矩阵投影到 KS basis。
4. 只取 KS basis 下的 diagonal 元素做 MAE。

当前 `test_se_w.py` 生成 AO 自能时使用的是：

```math
\Sigma^{\mathrm{AO}}
=
S C \Sigma^{\mathrm{KS}} C^\dagger S,
\qquad
C^\dagger S C = I.
```

因此严格反投影应为：

```math
\Sigma^{\mathrm{KS}}
=
C^\dagger \Sigma^{\mathrm{AO}} C.
```

最终新增 loss 为：

```math
L_{\mathrm{KSdiag}}
=
\frac{1}{N_{\mathrm{graph}}}
\sum_{g}
\frac{1}{N_{\mathrm{KS}}^{(g)}}
\sum_{n}
\left|
\left[
C_g^\dagger \hat{\Sigma}^{\mathrm{AO}}_g C_g
\right]_{nn}
-
\left[
C_g^\dagger \Sigma^{\mathrm{AO}}_g C_g
\right]_{nn}
\right|.
```

其中 \(g\) 表示当前 batch 中的 graph，也就是某个结构 \(s\) 的某个频率点 \(\omega\)；\(C_g\) 是 graph 中保存的 `ks_eigenvectors`；\(n\) 是 KS orbital/band 编号。

如果后续确实想测试另一种约定，也可以显式设为：

```yaml
projection: overlap_sandwich
```

这会使用：

```math
\Sigma^{\mathrm{KS}}
=
C^\dagger S \Sigma^{\mathrm{AO}} S C.
```

但对当前 `test_se_w.py` 生成的数据，`aims_inverse` 才和数据生成过程严格互逆。`matrix_diagonal_mae` 仍然保留，含义不变：它只约束 AO block 自身的对角元，适合做消融对照，不再建议作为最终的 KS diagonal 物理约束。

---

## 15. KS 对角元的一阶频率差分约束

### 15.1 为什么要加入这一项

前面加入的 `ks_diagonal_mae` 约束的是每一个频率点上的 KS-basis 对角元点值：

```math
L_{\mathrm{KSdiag}}
=
\frac{1}{N_{\mathrm{graph}}}
\sum_{s,k}
\frac{1}{N_{\mathrm{KS}}}
\sum_n
\left|
\hat{\Sigma}^{\mathrm{KS}}_{s,n}(i\omega_k)
-
\Sigma^{\mathrm{KS}}_{s,n}(i\omega_k)
\right|.
```

但是谱函数和准粒子能级不是直接使用虚频轴上的这些离散点，而是先经过 Pade 等解析延拓方法得到实频轴上的自能。解析延拓对虚频曲线的局部抖动非常敏感，因此只约束点值仍然不够，还需要约束相邻频率点之间的变化趋势。

本次新增的 loss 是：

```math
L_{\mathrm{KSdiag,diff}}
=
\frac{1}{N_{\mathrm{pair}}}
\sum_{s,k}
\frac{1}{N_{\mathrm{KS}}}
\sum_n
\left|
\left[
\hat{\Sigma}^{\mathrm{KS}}_{s,n}(i\omega_{k+1})
-
\hat{\Sigma}^{\mathrm{KS}}_{s,n}(i\omega_k)
\right]
-
\left[
\Sigma^{\mathrm{KS}}_{s,n}(i\omega_{k+1})
-
\Sigma^{\mathrm{KS}}_{s,n}(i\omega_k)
\right]
\right|.
```

其中：

- \(s\) 是结构编号。
- \(k\) 是频率点编号。
- \(n\) 是 KS orbital/band 编号。
- \(N_{\mathrm{pair}}\) 是同一结构内被成功配对的相邻频率点数量。

这一项的作用不是简单地把曲线压平，而是让预测曲线在频率方向上的一阶变化量接近 target 曲线，从而减少 Pade 延拓前的锯齿、跳变和非物理局部抖动。

### 15.2 新增 YAML metric

程序中新增了两个 YAML 可选 metric：

- `ks_diagonal_frequency_diff_mae`：不使用频率权重。
- `weighted_ks_diagonal_frequency_diff_mae`：当 `use_frequency_weights: true` 时自动启用。

推荐先在当前表现最好的 `lambda_KS=1` 方案上加入：

```yaml
dataset_params:
  group_by_structure: true
  structure_batch_size: 16
  shuffle_structure_batches: true

losses_metrics:
  losses:
    - enabled: true
      metric: mae
      prediction: hamiltonian
      target: hamiltonian
      loss_weight: 27.211

    - enabled: true
      metric: ks_diagonal_mae
      prediction: hamiltonian
      target: hamiltonian
      projection: aims_inverse
      kpoint_index: 0
      loss_weight: 1.0
      use_frequency_weights: false

    - enabled: true
      metric: ks_diagonal_frequency_diff_mae
      prediction: hamiltonian
      target: hamiltonian
      projection: aims_inverse
      kpoint_index: 0
      require_consecutive: true
      loss_weight: 0.3
      use_frequency_weights: false

  metrics:
    - enabled: true
      metric: mae
      prediction: hamiltonian
      target: hamiltonian

    - enabled: true
      metric: ks_diagonal_mae
      prediction: hamiltonian
      target: hamiltonian
      projection: aims_inverse
      kpoint_index: 0
      use_frequency_weights: false

    - enabled: true
      metric: ks_diagonal_frequency_diff_mae
      prediction: hamiltonian
      target: hamiltonian
      projection: aims_inverse
      kpoint_index: 0
      require_consecutive: true
      use_frequency_weights: false
```

### 15.3 为什么必须配合 `group_by_structure`

`ks_diagonal_frequency_diff_mae` 需要在同一个 batch 中同时看到同一个结构 \(s\) 的多个频率点 \(i\omega_k\)。如果普通随机 batch 把不同频率点打散到不同 batch，那么这一项无法构造相邻频率差分，loss 会退化为 0 或只覆盖极少数频率对。

因此，训练时建议开启：

```yaml
dataset_params:
  group_by_structure: true
  structure_batch_size: 16
```

`StructureGroupedBatchSampler` 会把同一个 `structure_id` 下的图按 `frequency_id` 排序后放进 batch。这样一阶差分项会只在同一结构内部、相邻频率编号之间计算，不会错误地把不同结构或不相邻频率点连在一起。

### 15.4 `require_consecutive`

默认设置：

```yaml
require_consecutive: true
```

含义是只使用满足：

```math
\mathrm{frequency\_id}_{k+1}
-
\mathrm{frequency\_id}_k
=
1
```

的频率点对。这样可以避免随机划分数据集之后，把 `freq=0` 和 `freq=5` 这种中间缺失的点错误当成相邻频率来约束。

如果后续使用固定 split，并且确认每个 structure batch 中频率点完整连续，可以继续保持 `true`。如果将来想把它改成更宽松的趋势约束，可以设为：

```yaml
require_consecutive: false
```

但这时它就不再是严格的一阶相邻差分，而是“按 batch 中已有频率点排序后的邻近差分”。

### 15.5 推荐初始正则化参数

建议第一轮不要把差分项设得太大。当前主损失仍然是：

```math
27.211\,L_{\mathrm{ham}}
```

KS 对角点值约束建议保留：

```math
1.0\,L_{\mathrm{KSdiag}}
```

一阶频率差分项建议先试：

```math
0.3\,L_{\mathrm{KSdiag,diff}}
```

也就是：

```yaml
loss_weight: 0.3
```

如果 1 个 epoch 后发现 `ks_diagonal_frequency_diff_mae_hamiltonian` 数值远大于主 loss，并且 total loss 被它主导，可以降到 `0.1`。如果它很小、对训练几乎不起作用，再尝试 `1.0`。推荐后续完整对比三组：

- `loss_weight: 0.1`
- `loss_weight: 0.3`
- `loss_weight: 1.0`

### 15.6 当前实现的边界

当前实现使用的是按 `frequency_id` 排序后的有限差分：

```math
\Delta_k \Sigma =
\Sigma(i\omega_{k+1})-\Sigma(i\omega_k).
```

它还没有除以真实的 \(\omega_{k+1}-\omega_k\)，因此严格说它是“一阶差分约束”，不是已经归一化到真实频率间隔的一阶导数约束。这样做的原因是当前图数据和训练代码中最稳定、最通用的字段是 `frequency_id`。如果后续确认每个 graph 中都稳定保存单点 `omega_imag` 或真实频率值，可以进一步升级为：

```math
\frac{
\Sigma(i\omega_{k+1})-\Sigma(i\omega_k)
}{
\omega_{k+1}-\omega_k
}.
```

这会更接近真正的导数约束，但需要额外确保所有数据生成脚本、batch collate 和测试流程中的频率值完全一致。
## 16. 频率谱核基函数参数化：用解析导数替代慢速 autograd 导数损失

### 16.1 修改动机

前面尝试的 `ks_diagonal_autograd_derivative_mae` 会对网络输出关于频率 `w` 求导。这个做法物理含义直接，但训练很慢，因为损失中出现了对输出的频率导数，反向传播时需要构造更高阶的 autograd 图。

新的方案是把频率依赖显式写进模型结构中：网络不再对每个频率点完全独立输出自能矩阵，而是输出一组只依赖结构的频率基函数系数，然后用固定解析基函数还原每个虚频点上的自能和导数。

对当前 imag 自能，目标是

\[
Y(iu_k)=\operatorname{Im}\Sigma(iu_k).
\]

采用谱表示启发的基函数

\[
\phi_a(u)=-\frac{u}{\epsilon_a^2+u^2},
\]

网络输出每个 AO block 的 spherical-component 系数

\[
C_{a,Lm}^{(\mathrm{on/off})}(\mathcal G),
\]

其中 \(\mathcal G\) 是结构图，\(a=1,\dots,N_b\) 是频率基函数编号，\((L,m)\) 是 spherical tensor component。模型在频率点 \(u_k\) 上的 spherical component 为

\[
\widehat{T}_{Lm}^{(\mathrm{on/off})}(u_k)
=
\sum_{a=1}^{N_b}
C_{a,Lm}^{(\mathrm{on/off})}(\mathcal G)\phi_a(u_k).
\]

随后沿用原来的

```python
merge_tensor_components
```

把 spherical components 合并回 AO block 矩阵。

该表达式的解析导数为

\[
\frac{d\widehat{T}_{Lm}^{(\mathrm{on/off})}(u_k)}{du}
=
\sum_{a=1}^{N_b}
C_{a,Lm}^{(\mathrm{on/off})}(\mathcal G)\phi_a'(u_k),
\]

其中

\[
\phi_a'(u)
=
-\frac{\epsilon_a^2-u^2}{(\epsilon_a^2+u^2)^2}.
\]

因此模型可以直接输出

\[
\widehat{\Sigma}(iu_k)
\]

和

\[
\frac{d\widehat{\Sigma}(iu_k)}{du},
\]

训练时导数损失可以直接比较 `prediction: hamiltonian_deriv` 和 `target: hamiltonian_deriv`，不再需要 autograd 计算 \(\partial\widehat{\Sigma}/\partial u\)。

### 16.2 真实导数标签的含义

AIMS 解析延拓输出的是复变量导数

\[
\Sigma'(z)=\frac{d\Sigma(z)}{dz}.
\]

在虚频轴上

\[
z=iu,
\]

链式法则给出

\[
\frac{d\Sigma(iu)}{du}
=
i\Sigma'(iu).
\]

若

\[
\Sigma'(iu)=P(u)+iQ(u),
\]

则

\[
i\Sigma'(iu)
=
i[P(u)+iQ(u)]
=
-Q(u)+iP(u).
\]

所以

\[
\frac{d}{du}\operatorname{Im}\Sigma(iu)
=
P(u)
=
\operatorname{Re}\Sigma'(iu).
\]

当前 `gen_data_deriv/test_se_w.py` 中已经保存

```python
self_energy_deriv_u = 1j * sigcderivmats
```

即

\[
\Sigma'_u(iu)=i\Sigma'(iu).
\]

随后 `change_graph_w.py` 的 imag 分支写入

```python
new_data.hamiltonian_deriv = original_data.self_energy_deriv_u[w_num].imag.clone()
```

由于

\[
\operatorname{Im}[i\Sigma'(iu)]
=
\operatorname{Re}\Sigma'(iu),
\]

所以 `graph_data_se_w_imag.npz` 中的 `hamiltonian_deriv` 对应的正是

\[
\frac{d}{du}\operatorname{Im}\Sigma(iu).
\]

### 16.3 为什么必须关闭 omega embedding

频率基函数方案要求系数只依赖结构：

\[
C_{a,Lm}=C_{a,Lm}(\mathcal G).
\]

如果 representation 网络仍然把频率 `w` 编入节点特征，那么系数会变成

\[
C_{a,Lm}=C_{a,Lm}(\mathcal G,u).
\]

此时完整导数应为

\[
\frac{d}{du}
\sum_a C_{a,Lm}(\mathcal G,u)\phi_a(u)
=
\sum_a
\frac{\partial C_{a,Lm}(\mathcal G,u)}{\partial u}\phi_a(u)
+
\sum_a
C_{a,Lm}(\mathcal G,u)\phi_a'(u).
\]

而解析 basis 输出只计算第二项：

\[
\sum_a C_{a,Lm}\phi_a'(u).
\]

因此开启本方案时必须关闭直接频率输入：

```yaml
representation_nets:
  HamGNN_pre:
    use_omega_embedding: false
```

否则导数损失将漏掉

\[
\sum_a
\frac{\partial C_{a,Lm}}{\partial u}\phi_a(u).
\]

### 16.4 等变性说明

每个 spherical component 在旋转 \(R\) 下按不可约表示变换：

\[
T_{Lm}
\rightarrow
\sum_{m'=-L}^{L}
D^{(L)}_{mm'}(R)T_{Lm'}.
\]

频率基函数 \(\phi_a(u)\) 是旋转标量，因此

\[
\widehat{T}_{Lm}(u)
=
\sum_a C_{a,Lm}\phi_a(u)
\]

旋转后为

\[
\widehat{T}_{Lm}(u)
\rightarrow
\sum_a
\left[
\sum_{m'=-L}^{L}
D^{(L)}_{mm'}(R)C_{a,Lm'}
\right]\phi_a(u).
\]

因为 \(\phi_a(u)\) 与 \(m\) 和空间旋转无关，可以交换求和：

\[
\widehat{T}_{Lm}(u)
\rightarrow
\sum_{m'=-L}^{L}
D^{(L)}_{mm'}(R)
\left[
\sum_a C_{a,Lm'}\phi_a(u)
\right].
\]

即

\[
\widehat{T}_{Lm}(u)
\rightarrow
\sum_{m'=-L}^{L}
D^{(L)}_{mm'}(R)\widehat{T}_{Lm'}(u).
\]

所以该操作保持每个 \(L\) irrep 的等变性。导数同理，因为 \(\phi_a'(u)\) 仍然是旋转标量：

\[
\frac{d\widehat{T}_{Lm}(u)}{du}
\rightarrow
\sum_{m'=-L}^{L}
D^{(L)}_{mm'}(R)
\frac{d\widehat{T}_{Lm'}(u)}{du}.
\]

### 16.5 代码修改位置

本方案对应以下代码修改。

1. `HamGNN_v_2_1/models/hamgnn_output.py`

新增 YAML 参数：

```yaml
freq_basis_enabled: true
freq_basis_type: spectral_imag_kernel
freq_basis_num: 24
freq_basis_eps_min: 1.0e-2
freq_basis_eps_max: 50.0
freq_basis_spacing: log
freq_basis_output_derivative: true
```

在 `freq_basis_enabled: true` 时，`onsite_hamiltonian_network` 和 `offsite_hamiltonian_network` 输出 \(N_b\) 组 spherical-component 系数，而不是单组 spherical components。程序先计算

\[
\widehat{T}_{Lm}(u_k)
=
\sum_a C_{a,Lm}\phi_a(u_k),
\]

再调用原来的 `merge_tensor_components` 生成 `hamiltonian`。

若 `freq_basis_output_derivative: true`，还会计算

\[
\frac{d\widehat{T}_{Lm}(u_k)}{du}
=
\sum_a C_{a,Lm}\phi_a'(u_k),
\]

并生成

```python
result["hamiltonian_deriv"]
```

其 block 顺序与 `result["hamiltonian"]` 完全一致。

2. `HamGNN_v_2_1/models/hamgnn_conv.py`

新增 `use_omega_embedding` 开关。开启频率 basis 参数化时应设置为 `false`。

3. `HamGNN_v_2_1/nn/rescale.py`

新增 `scale_only`。普通 value 反归一化可以写成

\[
T_{\mathrm{phys}}=sT_{\mathrm{norm}}+\mu,
\]

但导数应为

\[
\frac{dT_{\mathrm{phys}}}{du}
=
s\frac{dT_{\mathrm{norm}}}{du},
\]

不能再加 scalar shift \(\mu\)。

4. `HamGNN_v_2_1/main.py` 和 `HamGNN_v_2_1/config/config_parsing.py`

负责把上述 YAML 参数传入模型。

### 16.6 当前第一版限制

第一版只支持当前 H2O imag 自能训练最常用设置：

```yaml
add_H0: false
soc_switch: false
spin_constrained: false
zero_point_shift: false
```

如果 `add_H0: true`，需要重新定义网络输出的是 full self-energy 还是 residual；如果开启 `zero_point_shift`，导数通道会额外受到频率相关平移影响。因此第一版直接禁止这些组合，避免训练目标含义不清。

### 16.7 推荐第一组参数

前面对 H2O structure 0 的无训练拟合验证表明：

\[
N_b=24,
\qquad
\epsilon_a\in[10^{-2},50]\ \mathrm{Ha}
\]

log-spaced basis 对 target value 和 true derivative 都有足够表达能力。验证中真实导数 RMS 为

\[
\mathrm{RMS}_{\mathrm{true\ deriv}}
\approx
6.27\times 10^{-3}.
\]

推荐参数下联合拟合导数权重为 10 时导数 RMSE 约为

\[
\mathrm{RMSE}_{\mathrm{deriv}}
\approx
2.09\times 10^{-6}.
\]

相对误差为

\[
\frac{2.09\times 10^{-6}}{6.27\times 10^{-3}}
\approx
3.3\times 10^{-4}.
\]

因此第一组训练建议：

```yaml
representation_nets:
  HamGNN_pre:
    use_omega_embedding: false

output_nets:
  HamGNN_out:
    add_H0: false
    zero_point_shift: false
    freq_basis_enabled: true
    freq_basis_type: spectral_imag_kernel
    freq_basis_num: 24
    freq_basis_eps_min: 1.0e-2
    freq_basis_eps_max: 50.0
    freq_basis_spacing: log
    freq_basis_output_derivative: true
```

损失函数建议：

```yaml
losses_metrics:
  losses:
    - enabled: true
      metric: weighted_irrep_mse
      prediction: hamiltonian
      target: hamiltonian
      loss_weight: 27.211
      use_frequency_weights: true
      frequency_weights: [...]

    - enabled: true
      metric: ks_diagonal_mae
      prediction: hamiltonian
      target: hamiltonian
      loss_weight: 1.0
      projection: aims_inverse
      kpoint_index: 0

    - enabled: true
      metric: ks_diagonal_mae
      prediction: hamiltonian_deriv
      target: hamiltonian_deriv
      loss_weight: 1.0
      projection: aims_inverse
      kpoint_index: 0
```

最后一项不是 `ks_diagonal_autograd_derivative_mae`，而是普通 `ks_diagonal_mae`。原因是新模型已经直接输出 `hamiltonian_deriv`，不需要 autograd 计算频率导数。

### 16.8 2026-06-09 smoke 测试中的 e3nn 兼容性修正

在 `hamgnn_norm_loss` 环境当前安装的 e3nn 版本中，不能直接写

```python
coeff_irreps += (freq_basis_num, irrep)
```

因为 `Irreps.__add__` 会把右侧 tuple 当作一个可迭代 Irreps 描述解析，导致 `TypeError: object of type 'int' has no len()`。实际代码中应写为

```python
coeff_irreps += o3.Irreps([(freq_basis_num, irrep)])
```

这只是 e3nn API 兼容性修正，不改变数学形式。网络输出的仍然是每个原始 spherical irrep 对应的 \(N_b\) 组系数 \(C_{a,Lm}\)，随后按

\[
\widehat{T}_{Lm}(u_k)=\sum_{a=1}^{N_b} C_{a,Lm}\phi_a(u_k)
\]

合成原始 `merge_tensor_components` 需要的 spherical components。

## 17. HamGNN_basis：real/imag 使用不同频率基函数

### 17.1 修改目的

旧版本在 `freq_basis_enabled: true` 时，无论训练的是实部还是虚部，都使用
`spectral_imag_kernel`。这会把适用于虚部的奇函数频率依赖强行用于实部，导致实部的
频率表达能力、渐近行为和优化条件数都不匹配。本版本保留原有网络、等变张量流程和
损失函数，仅增加一个可由 YAML 选择的实部 kernel。

### 17.2 两个 kernel 的具体形式

在虚频轴 (z=i\\omega) 上，单个谱极点满足

\\[
\\frac{1}{i\\omega-\\epsilon_k}
= -\\frac{\\epsilon_k}{\\epsilon_k^2+\\omega^2}
  -i\\frac{\\omega}{\\epsilon_k^2+\\omega^2}.
\\]

因此，虚部使用奇函数动态基：

\\[
\\phi_I(k,\\omega)=-\\frac{\\omega}{\\epsilon_k^2+\\omega^2},
\\qquad
\\phi_I'(k,\\omega)=
-\\frac{\\epsilon_k^2-\\omega^2}
       {(\\epsilon_k^2+\\omega^2)^2}.
\\]

实部使用偶函数动态基。系数的整体符号由网络学习，因此采用正号约定：

\\[
\\phi_R(k,\\omega)=\\frac{\\epsilon_k}{\\epsilon_k^2+\\omega^2},
\\qquad
\\phi_R'(k,\\omega)=
-\\frac{2\\epsilon_k\\omega}
       {(\\epsilon_k^2+\\omega^2)^2}.
\\]

对每个原始 spherical irrep 的每个 (L,m)，网络输出系数 (C_{a,Lm})，然后在当前
频率点线性组合：

\\[
\\widehat T_{Lm}(\\omega)=
\\sum_{a=1}^{N_b} C_{a,Lm}\\phi_{R/I}(a,\\omega),
\\qquad
\\partial_\\omega\\widehat T_{Lm}(\\omega)=
\\sum_{a=1}^{N_b} C_{a,Lm}\\phi'_{R/I}(a,\\omega).
\\]

这里的线性组合发生在 spherical components 输出之后、`merge_tensor_components` 之前；
因此 frequency basis 只混合频率方向，不混合 (L,m)，不会改变 E3 等变变换规律。

### 17.3 静态项开关

`freq_basis_include_static` 默认是 `false`。开启后，仅对实部在动态 basis 前增加

\\[
\\phi_0(\\omega)=1,\\qquad \\phi_0'(\\omega)=0,
\\]

固定顺序为 `[static, dynamic_1, ..., dynamic_Nb]`，所以网络输出系数数目由
`freq_basis_num` 变成 `freq_basis_num + 1`。静态项只允许
`spectral_real_kernel`，虚部仍保持无常数项的奇函数结构。`add_H0: false` 并不自动
意味着实部的高频常数必须为零，是否打开该项应先检查 target 的高频平台。

### 17.4 代码修改位置

本版本涉及三个入口：

1. `HamGNN_v_2_1/models/hamgnn_output.py`：增加 `freq_basis_include_static`，允许
   `spectral_real_kernel`，实现两个 kernel 及解析导数，并用
   `freq_basis_total_num` 同步 irreps、切片和 reshape。
2. `HamGNN_v_2_1/main.py`：增加默认值并将 YAML 参数传递到 `HamGNN_out`。
3. `HamGNN_v_2_1/config/config_parsing.py`：将开关加入默认配置，使旧配置不写该字段时
   仍保持兼容。

没有修改 `merge_tensor_components`、spherical component 顺序、Hamiltonian 主损失、KS
对角约束、导数损失、频率权重、graph 格式或 `add_H0: false` 的 target 定义。

### 17.5 推荐配置

实部训练：

```yaml
output_nets:
  HamGNN_out:
    freq_basis_enabled: true
    freq_basis_type: spectral_real_kernel
    freq_basis_num: 48
    freq_basis_eps_min: 0.01
    freq_basis_eps_max: 50.0
    freq_basis_spacing: log
    freq_basis_include_static: false
    freq_basis_output_derivative: false
```

虚部训练：

```yaml
output_nets:
  HamGNN_out:
    freq_basis_enabled: true
    freq_basis_type: spectral_imag_kernel
    freq_basis_num: 48
    freq_basis_eps_min: 0.01
    freq_basis_eps_max: 50.0
    freq_basis_spacing: log
    freq_basis_include_static: false
    freq_basis_output_derivative: false
```

如果损失函数使用真实导数 target，则将两个配置中的
`freq_basis_output_derivative` 改为 `true`；程序会直接使用对应 kernel 的解析导数，
不通过 autograd 对每个频率重新反向传播。

### 17.6 验证要求

安装前后应检查：

- real 能初始化 `spectral_real_kernel`，imag 能初始化 `spectral_imag_kernel`；
- `freq_basis_num=48` 且静态项关闭时，动态系数数目为 48；
- 静态项开启时系数数目为 49，最终 Hamiltonian 矩阵形状不变；
- 对两个 kernel 用中心有限差分检查解析导数；
- real/imag 各运行 1 epoch smoke，loss、prediction 和 derivative 均为有限值；
- 新环境导入路径指向 `HamGNN_basis`，不能误用 `HamGNN_w_norm_loss` 或
  `HamGNN_radial`。
